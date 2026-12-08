import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_from_euler_xyz, quat_mul

DRIVERS = [
    "right_thumb_1_joint",
    "right_thumb_2_joint",
    "right_index_1_joint",
    "right_middle_1_joint",
    "right_ring_1_joint",
    "right_little_1_joint",
]

FOLLOWERS = {
    "right_thumb_3_joint": ("right_thumb_2_joint", 0.0, 1.1425),
    "right_index_2_joint": ("right_index_1_joint", -0.15, 1.1169),
    "right_middle_2_joint": ("right_middle_1_joint", -0.15, 1.1169),
    "right_ring_2_joint": ("right_ring_1_joint", -0.15, 1.1169),
    "right_little_2_joint": ("right_little_1_joint", -0.15, 1.1169),
}


class HandActionTerm(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._hand = env.scene[cfg.asset_name]
        names = list(self._hand.joint_names)
        self._n_joints = len(names)
        self._drv = [names.index(n) for n in DRIVERS]
        self._fol = [(names.index(k), names.index(v[0]), v[1], v[2]) for k, v in FOLLOWERS.items()]
        self._t3 = names.index("right_thumb_3_joint")
        self._t4 = names.index("right_thumb_4_joint")
        limits = self._hand.data.joint_pos_limits.torch[0]
        self._lo = limits[self._drv, 0]
        self._hi = limits[self._drv, 1]
        default_pose = self._hand.data.default_root_pose.torch
        self._pos0 = default_pose[:, :3].clone()
        self._quat0 = default_pose[:, 3:7].clone()
        self._pos_t = self._pos0.clone()
        self._eul_t = torch.zeros(self.num_envs, 3, device=self.device)
        self._raw = torch.zeros(self.num_envs, 12, device=self.device)
        self._proc = torch.zeros(self.num_envs, 12, device=self.device)
        # Root link (base) of the hand, driven as a floating body by a Cartesian
        # impedance controller instead of being teleported each step.
        self._root_body = 0
        self._body_ids = torch.tensor([self._root_body], device=self.device, dtype=torch.long)
        # Total hand weight, used as a z feedforward so the spring-damper wrench does not sag.
        try:
            self._weight = float(self._hand.data.body_mass.torch.sum()) / self.num_envs * 9.81
        except Exception as e:
            print("[HandActionTerm] could not read body mass, gravity comp off:", e)
            self._weight = 0.0
        import os

        # PhysX honours the asset's ``disable_gravity`` flag, so the floating hand is
        # weightless there and this feedforward would push the wrist above its target
        # by ``weight / kp_pos``. Newton applies gravity regardless, so the feedforward
        # is required. Gate it to the backends that actually apply gravity.
        physics = getattr(getattr(self._env.cfg, "sim", None), "physics", None)
        module = type(physics).__module__.lower() if physics is not None else ""
        if module and "newton" not in module:
            self._weight = 0.0
        self._weight *= float(os.environ.get("HAND_GC", "1"))
        print("[HandActionTerm] gravity comp weight (N):", self._weight)

    @property
    def action_dim(self):
        return 12

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self._proc

    def process_actions(self, actions):
        a = torch.clamp(actions, -1.0, 1.0)
        self._raw = a
        c = self.cfg
        self._pos_t = torch.clamp(
            self._pos_t + a[:, :3] * c.pos_step, self._pos0 - c.pos_limit, self._pos0 + c.pos_limit
        )
        self._eul_t = torch.clamp(self._eul_t + a[:, 3:6] * c.rot_step, -c.rot_limit, c.rot_limit)
        self._proc = a

    def apply_actions(self):
        a = self._proc
        quat = quat_mul(quat_from_euler_xyz(self._eul_t[:, 0], self._eul_t[:, 1], self._eul_t[:, 2]), self._quat0)

        # --- Floating-base Cartesian impedance controller -------------------
        # Instead of writing the root pose directly (which teleports the hand),
        # apply a spring-damper wrench at the root. The hand therefore accelerates
        # and settles like a wrist held by an arm, and contacts are physical.
        pose = self._hand.data.root_pose_w.torch
        cur_pos = pose[:, :3]
        cur_quat = pose[:, 3:7]
        cur_vel = self._hand.data.root_vel_w.torch
        cur_lin_vel = cur_vel[:, :3]
        cur_ang_vel = cur_vel[:, 3:6]

        pos_target = self._pos_t + self._env.scene.env_origins
        force = self.cfg.kp_pos * (pos_target - cur_pos) - self.cfg.kd_pos * cur_lin_vel
        force[:, 2] += self._weight
        force = torch.clamp(force, -self.cfg.max_force, self.cfg.max_force)

        quat_err = quat_mul(quat, quat_conjugate(cur_quat))
        rot_err = axis_angle_from_quat(quat_err)
        torque = self.cfg.kp_rot * rot_err - self.cfg.kd_rot * cur_ang_vel
        torque = torch.clamp(torque, -self.cfg.max_torque, self.cfg.max_torque)

        self._hand.instantaneous_wrench_composer.set_forces_and_torques_index(
            forces=force.unsqueeze(1),
            torques=torque.unsqueeze(1),
            body_ids=self._body_ids,
            is_global=True,
        )

        q = torch.zeros(self.num_envs, self._n_joints, device=self.device)
        q[:, self._drv] = self._lo + 0.5 * (a[:, 6:12] + 1.0) * (self._hi - self._lo)
        for child, parent, c0, c1 in self._fol:
            q[:, child] = c0 + c1 * q[:, parent]
        q[:, self._t4] = 0.1 + 0.7508 * q[:, self._t3]
        lim = self._hand.data.joint_pos_limits.torch[0]
        q = torch.max(torch.min(q, lim[:, 1]), lim[:, 0])
        self._hand.set_joint_position_target_index(target=q)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._pos_t[env_ids] = self._pos0[env_ids]
        self._eul_t[env_ids] = 0.0
        self._raw[env_ids] = 0.0
        self._proc[env_ids] = 0.0


@configclass
class HandActionCfg(ActionTermCfg):
    class_type: type = HandActionTerm
    asset_name: str = "hand"
    pos_step: float = 0.02
    rot_step: float = 0.1
    pos_limit: float = 0.9
    rot_limit: float = 1.0
    # Cartesian impedance gains for the floating wrist (world frame).
    # The wrist must be stiff in rotation: with the original kp_rot=0.2 the hand
    # sagged 15-18 deg under finger reaction torques, which moved the pinch point
    # by centimetres and made contact grasps impossible. kp_rot=5.0 holds the
    # orientation to ~0.5 deg without destabilising the 120 Hz integration.
    kp_pos: float = 200.0
    kd_pos: float = 20.0
    kp_rot: float = 5.0
    kd_rot: float = 0.05
    max_force: float = 25.0
    max_torque: float = 10.0


def hand_pos_local(env, hand_name="hand"):
    return env.scene[hand_name].data.root_pos_w.torch - env.scene.env_origins


def cube_pos_rel_hand(env, hand_name="hand", cube_name="cube"):
    return env.scene[cube_name].data.root_pos_w.torch - env.scene[hand_name].data.root_pos_w.torch


def cube_to_hand_distance(env, hand_name="hand", cube_name="cube"):
    return torch.norm(cube_pos_rel_hand(env, hand_name, cube_name), dim=1)


def cube_to_hand_distance_exp(env, sigma=0.1, hand_name="hand", cube_name="cube"):
    """Smooth reach shaping: 1 when the cube is at the hand, 0 when far away."""
    distance = cube_to_hand_distance(env, hand_name, cube_name)
    return torch.exp(-distance / sigma)


def cube_height(env, rest_z, cap, cube_name="cube"):
    z = env.scene[cube_name].data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return torch.clamp(z - rest_z, 0.0, cap)


def cube_lifted(env, rest_z, threshold, cube_name="cube"):
    return (cube_height(env, rest_z, 1.0, cube_name) > threshold).float()


def hand_fingertips_to_cube_distance(env, hand_name="hand", cube_name="cube"):
    """Distance from the closest fingertip (index/thumb/middle) to the cube."""
    hand = env.scene[hand_name]
    cube = env.scene[cube_name]
    fingertip_names = ("right_index_tip", "right_thumb_tip", "right_middle_tip")
    body_names = list(hand.body_names)
    fingertip_ids = [body_names.index(n) for n in fingertip_names]
    positions = hand.data.body_pos_w
    cube_pos = cube.data.root_pos_w
    per_env = []
    for e in range(int(positions.shape[0])):
        dists = [torch.norm(positions[e, i] - cube_pos[e], dim=-1) for i in fingertip_ids]
        per_env.append(torch.stack(dists).min(dim=0).values)
    return torch.stack(per_env)


def grasp_reward(env, hand_name="hand", cube_name="cube", sigma=0.03):
    """Reward reaching the point where the fingers wrap the grasped object."""
    distance = hand_fingertips_to_cube_distance(env, hand_name, cube_name)
    return torch.exp(-distance / sigma)


def grasp_and_lift_reward(
    env,
    hand_name="hand",
    cube_name="cube",
    rest_z=0.7785,
    threshold=0.04,
    sigma=0.03,
):
    """Reward the full task: fingers wrapping the object *and* the object lifted."""
    grasp = grasp_reward(env, hand_name, cube_name, sigma)
    lifted = cube_lifted(env, rest_z, threshold, cube_name)
    return grasp * lifted


def grasp_success_reward(env, hand_name="hand", cube_name="cube", threshold=0.05):
    """Binary success indicator for a completed grasp: fingertips within ``threshold`` of the cube.

    A crisp success flag (1.0 when the fingers have wrapped the object, 0.0 otherwise) that can be
    combined with the lift term to form a clean ``grasp_success_and_lift`` success signal.
    """
    distance = hand_fingertips_to_cube_distance(env, hand_name, cube_name)
    return (distance < threshold).to(torch.float)
