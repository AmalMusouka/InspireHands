import isaaclab.envs.mdp as mdp
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

from . import relocate_mdp as rmdp
from .table_scene_cfg import TableSceneCfg

CUBE_REST_Z = 0.775


@configclass
class RelocatePhysicsCfg(PresetCfg):
    """Physics backend presets for the relocate environment.

    Select one from the command line with ``physics=<name>`` (for example
    ``physics=newton_mjwarp`` or ``physics=isaacsim_physx``). The Newton MuJoCo Warp
    preset pins the ``euler`` integrator because the hand diverges with ``implicitfast``.
    """

    isaacsim_physx: PhysxCfg = PhysxCfg()
    ovphysx: OvPhysxCfg = OvPhysxCfg()
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=512,
            nconmax=512,
            integrator="euler",
        )
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class ActionsCfg:
    hand = rmdp.HandActionCfg(asset_name="hand")


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        hand_pos = ObsTerm(func=rmdp.hand_pos_local)
        hand_lin_vel = ObsTerm(func=mdp.base_lin_vel, params={"asset_cfg": SceneEntityCfg("hand")})
        hand_ang_vel = ObsTerm(func=mdp.base_ang_vel, params={"asset_cfg": SceneEntityCfg("hand")})
        finger_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("hand", joint_names=rmdp.DRIVERS)},
        )
        cube_rel = ObsTerm(func=rmdp.cube_pos_rel_hand)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_cube = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("cube"),
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.2, 0.2)},
            "velocity_range": {},
        },
    )


@configclass
class RewardsCfg:
    approach = RewTerm(func=rmdp.cube_to_hand_distance, weight=-0.5)
    reach_fine = RewTerm(func=rmdp.cube_to_hand_distance_exp, weight=1.0, params={"sigma": 0.1})
    grasp = RewTerm(func=rmdp.grasp_reward, weight=2.0, params={"sigma": 0.05})
    grasp_success = RewTerm(func=rmdp.grasp_success_reward, weight=5.0, params={"threshold": 0.05})
    grasp_lift = RewTerm(
        func=rmdp.grasp_and_lift_reward,
        weight=2.0,
        params={
            "rest_z": CUBE_REST_Z,
            "threshold": 0.04,
            "sigma": 0.05,
        },
    )
    lifted = RewTerm(func=rmdp.cube_lifted, weight=1.0, params={"rest_z": CUBE_REST_Z, "threshold": 0.04})
    height = RewTerm(func=rmdp.cube_height, weight=5.0, params={"rest_z": CUBE_REST_Z, "cap": 0.2})
    # Encourage smooth, natural wrist motion rather than jerky commands.
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1.0e-3,
        params={"asset_cfg": SceneEntityCfg("hand")},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    cube_fell = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.3, "asset_cfg": SceneEntityCfg("cube")},
    )


@configclass
class RelocateEnvCfg(ManagerBasedRLEnvCfg):
    scene: TableSceneCfg = TableSceneCfg(num_envs=64, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=4, physics=RelocatePhysicsCfg())

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 8.0
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        # Frame the hand and cube when a viewport is opened (``--viz kit``).
        self.sim.default_visualizer_cfg = VisualizerCfg(
            eye=(1.75, -1.15, 1.5),
            lookat=(0.82, -0.2, 0.95),
        )
