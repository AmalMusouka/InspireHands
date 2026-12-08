"""Scripted demo of the Inspire Hand relocate task.

The hand starts across the desk from the cube, reaches towards it with a smooth
force-driven wrist motion, closes its fingers to grasp, lifts, and retracts. Run
with a viewport:

    python scripts/run_env.py --viz kit --physics newton_mjwarp
    python scripts/run_env.py --viz kit --physics isaacsim_physx
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--physics", type=str, default="newton_mjwarp")
parser.add_argument("--approach", type=float, default=0.15, help="Horizontal stand-off from the cube.")
parser.add_argument("--hover", type=float, default=0.05, help="Vertical offset above the cube centre.")
parser.add_argument("--max-steps", type=int, default=0)
add_launcher_args(parser)
args_cli = parser.parse_args()


def main():
    from isaaclab_tasks.utils import resolve_task_config

    import InspireHandsManipulation.tasks  # noqa: F401

    cfg, _ = resolve_task_config("Inspire-Relocate-v0", "", overrides=[f"physics={args_cli.physics}"])
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    # The task override above already picked the preset instance (with its solver
    # settings). Clear the launcher's ``physics`` key so ``launch_simulation`` does
    # not replace it with a fresh default backend config.
    args_cli.physics = None

    with launch_simulation(cfg, args_cli):
        import torch

        from isaaclab.envs import ManagerBasedRLEnv

        env = ManagerBasedRLEnv(cfg=cfg)
        env.reset()
        hand = env.scene["hand"]
        cube = env.scene["cube"]
        term = env.action_manager.get_term("hand")
        origins = env.scene.env_origins
        actions = torch.zeros(env.num_envs, 12, device=env.device)
        home = term._pos_t.clone()

        step = 0
        while True:
            phase = step % 240
            # Phases (in steps): reach (0-50) -> grasp close (50-140) -> lift (140-220) -> retract (220-240).
            actions.zero_()
            actions[:, 6:] = -1.0  # fingers open
            goal = cube.data.root_pos_w.torch.clone()
            goal[:, 1] -= args_cli.approach
            goal[:, 2] += args_cli.hover
            if phase < 50:
                # Reach towards the cube with the fingers open.
                pass
            elif phase < 140:
                # Close the fingers to grasp the cube.
                actions[:, 6:] = 0.9
            elif phase < 230:
                # Keep the grip closed and lift the base above the cube.
                actions[:, 6:] = 1.0
                goal[:, 2] += 0.2
            else:
                goal = home + origins
            target = term._pos_t + origins
            actions[:, :3] = torch.clamp((goal - target) / term.cfg.pos_step, -1.0, 1.0)

            env.step(actions)
            step += 1
            if args_cli.max_steps > 0 and step >= args_cli.max_steps:
                break
            if step % 30 == 0:
                hand_pos = hand.data.root_pos_w.torch[0]
                cube_pos = cube.data.root_pos_w.torch[0]
                distance = torch.linalg.norm(hand_pos - cube_pos)
                print(
                    phase,
                    "hand",
                    [round(v, 3) for v in hand_pos.tolist()],
                    "cube_z",
                    round(float(cube_pos[2]), 3),
                    "dist",
                    round(float(distance), 3),
                )


if __name__ == "__main__":
    main()
