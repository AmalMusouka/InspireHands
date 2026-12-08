"""Gentle top-down grasp demo: align high, descend slowly, close with a ramp, lift."""
import argparse
from dataclasses import replace

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--physics", type=str, default="newton_mjwarp")
parser.add_argument("--approach", type=float, default=0.09, help="Cube distance ahead of the wrist (+y).")
parser.add_argument("--hover", type=float, default=0.07, help="Wrist height above cube centre when grasping.")
parser.add_argument("--clear", type=float, default=0.22, help="Wrist height above cube centre while aligning.")
parser.add_argument("--speed", type=float, default=0.4, help="Travel speed, fraction of max (0.6 m/s).")
parser.add_argument("--descend", type=float, default=0.2, help="Descent/lift speed, fraction of max.")
parser.add_argument("--flip", action="store_true", help="Roll the hand 180 deg about +y.")
add_launcher_args(parser)
args_cli = parser.parse_args()


def main():
    from isaaclab_tasks.utils import resolve_task_config

    import InspireHandsManipulation.tasks  # noqa: F401

    cfg, _ = resolve_task_config("Inspire-Relocate-v0", "", overrides=[f"physics={args_cli.physics}"])
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.episode_length_s = 120.0
    args_cli.physics = None

    with launch_simulation(cfg, args_cli):
        import torch

        from isaaclab.envs import ManagerBasedRLEnv

        if args_cli.flip:
            cfg.scene.hand.init_state = replace(cfg.scene.hand.init_state, rot=(-0.5, 0.5, -0.5, -0.5))
        env = ManagerBasedRLEnv(cfg=cfg)
        env.reset()
        hand = env.scene["hand"]
        cube = env.scene["cube"]
        term = env.action_manager.get_term("hand")
        origins = env.scene.env_origins
        dev = env.device
        names = list(hand.body_names)
        tips = [i for i, n in enumerate(names) if n.endswith("_tip")]
        actions = torch.zeros(1, 12, device=dev)

        def act(goal, speed, fingers):
            actions.zero_()
            actions[:, 6:] = fingers
            err = goal - (term._pos_t + origins)
            actions[:, :3] = torch.clamp(err / term.cfg.pos_step, -speed, speed)
            env.step(actions)

        for _ in range(20):
            act(term._pos_t + origins, 0.0, -1.0)
        c0 = cube.data.root_pos_w.torch.clone()
        up = lambda z: torch.tensor([0.0, -args_cli.approach, z], device=dev)
        goal_hi = c0 + up(args_cli.clear)
        goal_lo = c0 + up(args_cli.hover)
        goal_up = goal_lo + torch.tensor([0.0, 0.0, 0.2], device=dev)

        def report(tag):
            h = hand.data.root_pos_w.torch[0]
            c = cube.data.root_pos_w.torch[0]
            moved = (c[:2] - c0[0, :2]).norm().item()
            print(tag, "hand", [round(v, 3) for v in h.tolist()], "cube", [round(v, 3) for v in c.tolist()],
                  "cube_xy_moved", round(moved, 3))

        def tips_rel_root(tag):
            bp = hand.data.body_pos_w.torch[0]
            root = hand.data.root_pos_w.torch[0]
            print("TIPS", tag, " ".join("%s(%.3f,%.3f,%.3f)" % (
                names[i].replace("right_", "").replace("_tip", ""), *(bp[i] - root).tolist()) for i in tips))

        def move(name, goal, speed, fingers, max_steps, tol):
            for n in range(max_steps):
                act(goal, speed, fingers)
                if (goal - hand.data.root_pos_w.torch)[0].norm().item() < tol:
                    break
            report("%s steps=%d" % (name, n + 1))

        move("align", goal_hi, args_cli.speed, -1.0, 200, 0.015)
        move("descend", goal_lo, args_cli.descend, -1.0, 200, 0.01)
        for _ in range(10):
            act(goal_lo, 0.0, -1.0)
        report("settled")
        tips_rel_root("open")
        for i in range(45):
            act(goal_lo, 0.0, -1.0 + 2.0 * min(1.0, (i + 1) / 30.0))
        report("closed")
        tips_rel_root("closed")
        move("lift", goal_up, args_cli.descend, 1.0, 200, 0.01)
        for _ in range(60):
            act(goal_up, 0.0, 1.0)
        report("hold")
        held = cube.data.root_pos_w.torch[0, 2].item() > c0[0, 2].item() + 0.05
        print("RESULT", "HELD" if held else "dropped")


if __name__ == "__main__":
    main()
