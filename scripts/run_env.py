"""Scripted grasp-and-lift demo for the Inspire Hand relocate scene.

The hand starts at its home pose across the desk and is driven by the Cartesian
impedance controller along a minimum-jerk (bell-shaped speed) trajectory to a
hover point above the cube, then descends smoothly, closes on the cube through
contact, and carries it up along a target ramp. Run with a viewport so you can
watch it:

    python scripts/run_env.py --viz kit --physics newton_mjwarp
    python scripts/run_env.py --viz kit --physics isaacsim_physx

The script prints the cube height during the lift and finishes each episode with
``LIFTED`` once the cube has been raised at least ``--success-rise`` metres.
"""

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--physics", type=str, default="newton_mjwarp")
parser.add_argument("--trials", type=int, default=1, help="Number of grasp episodes to run.")
parser.add_argument("--loop", action="store_true", help="Repeat grasp episodes until interrupted.")
parser.add_argument("--lift-height", type=float, default=0.26, help="Wrist target rise (m).")
parser.add_argument("--success-rise", type=float, default=0.20, help="Cube rise counted as success (m).")
parser.add_argument("--lift-step", type=float, default=0.002, help="Wrist target rise per step (m).")
parser.add_argument("--hold-steps", type=int, default=240, help="Steps to hold the cube aloft.")
parser.add_argument("--preshaper", type=float, default=-0.2, help="Finger action while preshaping.")
parser.add_argument(
    "--approach",
    type=float,
    nargs=3,
    default=(0.03, -0.13, 0.04),
    metavar=("DX", "DY", "DZ"),
    help="Hand-root offset from the cube at the grasp pose.",
)
parser.add_argument("--hover", type=float, default=0.06, help="Hover height above the grasp pose.")
parser.add_argument("--reach-steps", type=int, default=24, help="Steps for the force-driven reach to the hover point.")
parser.add_argument("--reach-arc", type=float, default=0.14, help="Lateral bulge of the reach path (m).")
parser.add_argument("--reach-lift", type=float, default=0.12, help="Upward bulge of the reach path (m).")
parser.add_argument("--reach-roll", type=float, default=0.20, help="Peak wrist yaw during the reach (rad).")
parser.add_argument("--reach-pitch", type=float, default=0.12, help="Peak wrist pitch during the reach (rad).")
parser.add_argument(
    "--handoff-speed", type=float, default=0.05, help="Downward speed at the reach/descent handoff (m/s)."
)
parser.add_argument("--descend-steps", type=int, default=16, help="Steps for the smooth descent onto the grasp pose.")
parser.add_argument(
    "--descend-mode",
    type=str,
    default="pose",
    choices=("target", "pose"),
    help="Drive the descent with the impedance target or a scripted pose blend.",
)
parser.add_argument("--settle-steps", type=int, default=6, help="Steps to settle at the hover and grasp poses.")
parser.add_argument("--trace", action="store_true", help="Print the hand path during reach and descent.")
parser.add_argument("--close-steps", type=int, default=40, help="Steps to close the fingers on the cube.")
parser.add_argument(
    "--descend-thumb",
    type=float,
    default=None,
    help="Thumb action while descending. Defaults to -1 on PhysX (clear of the cube) and 0 on Newton.",
)
add_launcher_args(parser)
args_cli = parser.parse_args()


def minjerk(u):
    """Minimum-jerk easing for smooth, human-like acceleration and deceleration."""
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def hermite01(u, m0, m1):
    """Cubic Hermite from 0 to 1 with endpoint slopes ``m0`` and ``m1``."""
    return (3.0 * u**2 - 2.0 * u**3) + (u**3 - 2.0 * u**2 + u) * m0 + (u**3 - u**2) * m1


def main():
    import torch

    from isaaclab_tasks.utils import resolve_task_config

    import InspireHandsManipulation.tasks  # noqa: F401

    # PhysX honours the hand's ``disable_gravity`` flag while Newton applies gravity,
    # and PhysX is also much more sensitive to the thumb brushing the cube during the
    # descent. Pick the thumb action that keeps the descent clear on each backend.
    physics_name = (args_cli.physics or "").lower()
    descend_thumb = -1.0 if "physx" in physics_name else 0.0
    if args_cli.descend_thumb is not None:
        descend_thumb = args_cli.descend_thumb

    cfg, _ = resolve_task_config("Inspire-Relocate-v0", "", overrides=[f"physics={args_cli.physics}"])
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    # The scripted grasp takes ~10 s of simulated time; keep the episode alive so
    # the automatic timeout does not reset the scene in the middle of the lift.
    cfg.episode_length_s = 600.0
    # The task override above already selected the backend preset (with its solver
    # settings). Clear the launcher key so ``launch_simulation`` does not replace it.
    args_cli.physics = None

    with launch_simulation(cfg, args_cli):
        from isaaclab.envs import ManagerBasedRLEnv

        env = ManagerBasedRLEnv(cfg=cfg)
        hand = env.scene["hand"]
        cube = env.scene["cube"]
        term = env.action_manager.get_term("hand")
        origins = env.scene.env_origins
        device = env.device
        n = env.num_envs
        actions = torch.zeros(n, 12, device=device)
        zero_vel = torch.zeros(n, 6, device=device)
        joint0 = torch.zeros(n, hand.num_joints, device=device)
        base_offset = torch.tensor(args_cli.approach, device=device)

        trace_t = [0]

        def step(fingers, nsteps, target=None, thumb=0.0, roll=None, pitch=None):
            for _ in range(nsteps):
                actions.zero_()
                actions[:, 6] = thumb
                actions[:, 7] = thumb
                actions[:, 8:12] = fingers
                if target is not None:
                    term._pos_t[:] = target
                if pitch is not None:
                    term._eul_t[:, 0] = pitch
                if roll is not None:
                    term._eul_t[:, 2] = roll
                env.step(actions)
                if args_cli.trace:
                    p = hand_local()[0].tolist()
                    print(
                        f"TRACE {trace_t[0]:4d} hand=({p[0]:.4f},{p[1]:.4f},{p[2]:.4f}) "
                        f"tgt=({float(term._pos_t[0, 0]):.4f},{float(term._pos_t[0, 1]):.4f},"
                        f"{float(term._pos_t[0, 2]):.4f})",
                        flush=True,
                    )
                    trace_t[0] += 1

        def teleport(local_pos):
            """Place the floating wrist at a scripted pose with zero velocity."""
            pose = torch.cat([local_pos + origins, term._quat0], dim=1)
            hand.write_root_pose_to_sim_index(root_pose=pose)
            hand.write_root_velocity_to_sim_index(root_velocity=zero_vel)
            term._pos_t[:] = local_pos
            term._eul_t[:] = 0.0
            term._raw.zero_()
            term._proc.zero_()

        def cube_local():
            return cube.data.root_pos_w.torch[:, :3] - origins

        def hand_local():
            return hand.data.root_pos_w.torch[:, :3] - origins

        ok_count = 0
        trials = 10**9 if args_cli.loop else args_cli.trials
        for trial in range(trials):
            env.reset()
            hand.write_joint_state_to_sim(joint0, torch.zeros_like(joint0))
            cube0 = cube_local()
            base = cube0 + base_offset
            hover = base + torch.tensor([0.0, 0.0, args_cli.hover], device=device)
            z_rest = float(cube0[0, 2])
            home = hand_local().clone()
            print(
                f"trial {trial}: reaching from home to hover above cube ({cube0[0, 0]:.3f},{cube0[0, 1]:.3f})",
                flush=True,
            )

            # Force-driven reach with a cubic Bezier: the hand rises above the
            # desk, sweeps out sideways, then comes down into the hover. Both
            # control points sit above the higher endpoint, so the curve really
            # arcs up instead of hugging the straight line (which read as flat).
            control_hz = 30.0
            span = hover - home
            perp = torch.stack([-span[:, 1], span[:, 0], torch.zeros_like(span[:, 0])], dim=1)
            perp = perp / torch.clamp(torch.linalg.norm(perp, dim=1, keepdim=True), min=1e-6)
            control = 0.5 * (home + hover) + args_cli.reach_arc * perp
            N = max(1, args_cli.reach_steps)
            T = N / control_hz
            handoff_speed = max(args_cli.handoff_speed, 0.0)
            # The planar sweep settles at the hover, while the vertical profile
            # keeps a small downward speed so the descent carries on from the
            # travel instead of braking to a full stop above the cube.
            dz = abs(float(hover[0, 2] - home[0, 2]))
            z_slope = min(max(handoff_speed * T / max(dz, 1e-3), 0.0), 0.9)
            lift = args_cli.reach_lift
            hist = []
            for i in range(N):
                u = (i + 1) / N
                blend = min(max((u - 0.55) / 0.35, 0.0), 1.0)
                blend = blend * blend * (3.0 - 2.0 * blend)
                fingers = -1.0 + (args_cli.preshaper + 1.0) * blend
                sh = hermite01(u, 0.0, 0.0)
                target = (1.0 - sh) ** 2 * home + 2.0 * (1.0 - sh) * sh * control + sh**2 * hover
                sz = hermite01(u, 0.0, z_slope)
                bump = math.sin(math.pi * u) ** 2
                target[:, 2] = home[:, 2] + (hover[:, 2] - home[:, 2]) * sz + lift * bump
                swing = math.sin(math.pi * u)
                step(
                    fingers,
                    1,
                    target=target,
                    roll=args_cli.reach_roll * swing,
                    pitch=args_cli.reach_pitch * swing,
                )
                hist.append(hand_local().clone())
            # Hand off from the hand's *actual* pose and *actual* speed: the soft
            # wrist gains leave it a little behind the scripted hover, so starting
            # the descent where the wrist really is (moving at the speed it really
            # has) removes both the position snap and the sudden brake.
            N = max(1, args_cli.descend_steps)
            arrive = hist[-1]
            k = min(3, len(hist) - 1)
            vec = base - arrive
            dist = max(float(torch.linalg.norm(vec[0])), 1e-3)
            vvec = (hist[-1] - hist[-1 - k])[0] / (k / control_hz)
            v_along = float((vvec * (vec[0] / dist)).sum())
            # Cubic Hermite slopes above 3 would make the path non-monotone.
            descend_slope = min(max(v_along * (N / control_hz) / dist, 0.0), 2.6)
            for i in range(N):
                u = (i + 1) / N
                s = hermite01(u, descend_slope, 0.0)
                tgt = arrive + (base - arrive) * s
                if args_cli.descend_mode == "pose":
                    teleport(tgt)
                step(args_cli.preshaper, 1, target=tgt, thumb=descend_thumb)
            step(args_cli.preshaper, args_cli.settle_steps, target=base, thumb=descend_thumb)
            # Close the fingers and let the contacts settle.
            step(1.0, args_cli.close_steps, target=base, thumb=1.0)
            hold = hand_local().clone()
            step(1.0, 20, target=hold, thumb=1.0)

            z0 = float(cube_local()[0, 2])
            zmax = z0
            n_lift = max(1, int(args_cli.lift_height / args_cli.lift_step))
            for i in range(n_lift):
                target = hold + torch.tensor([0.0, 0.0, args_cli.lift_step * (i + 1)], device=device)
                step(1.0, 1, target=target, thumb=1.0)
                z = float(cube_local()[0, 2])
                zmax = max(zmax, z)
                if (i + 1) % 20 == 0 or i == 0:
                    print(
                        f"trial {trial} lift {i + 1:3d}/{n_lift}: "
                        f"cube_z={z:.3f} hand_z={float(hand_local()[0, 2]):.3f}",
                        flush=True,
                    )
            top = hold + torch.tensor([0.0, 0.0, args_cli.lift_step * n_lift], device=device)
            step(1.0, args_cli.hold_steps, target=top, thumb=1.0)

            rise = zmax - z_rest
            held = float(cube_local()[0, 2]) - z_rest
            lifted = rise >= args_cli.success_rise
            ok_count += int(lifted)
            print(
                f"TRIAL {trial}: cube0=({cube0[0, 0]:.3f},{cube0[0, 1]:.3f}) rest_z={z_rest:.3f} "
                f"peak_z={zmax:.3f} rise={rise:+.3f} held={held:+.3f} "
                f"-> {'LIFTED' if lifted else 'NOT_LIFTED'}",
                flush=True,
            )
        print(f"RESULT: {ok_count}/{args_cli.trials} trials lifted the cube.")


if __name__ == "__main__":
    main()
