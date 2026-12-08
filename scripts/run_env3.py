"""Smooth top-down grasp with an optional sweep over approach/hover."""
import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--physics", type=str, default="newton_mjwarp")
parser.add_argument("--approach", type=float, default=0.125, help="Cube distance ahead of the wrist (+y).")
parser.add_argument("--hover", type=float, default=0.057, help="Wrist height above cube centre when grasping.")
parser.add_argument("--clear", type=float, default=0.22, help="Wrist height above cube centre while aligning.")
parser.add_argument("--reach-speed", type=float, default=0.004, help="Average metres per control step.")
parser.add_argument("--close-steps", type=int, default=60)
parser.add_argument("--sweep", action="store_true")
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

        env = ManagerBasedRLEnv(cfg=cfg)
        env.reset()
        hand = env.scene["hand"]
        cube = env.scene["cube"]
        term = env.action_manager.get_term("hand")
        origins = env.scene.env_origins
        dev = env.device
        actions = torch.zeros(1, 12, device=dev)
        # closing delay per driver: thumb_1, thumb_2, index, middle, ring, little
        delay = torch.tensor([0.0, 0.25, 0.0, 0.06, 0.12, 0.18], device=dev)

        def mj(t):
            return t**3 * (10 - 15 * t + 6 * t * t)

        def finger_cmd(c):
            u = torch.clamp((c - delay) / (1.0 - delay.max()), 0.0, 1.0)
            return -1.0 + 2.0 * (u * u * (3 - 2 * u))

        def cur():
            return (term._pos_t + origins).clone()

        def step(goal, fingers):
            actions.zero_()
            actions[:, 6:] = fingers
            err = goal - (term._pos_t + origins)
            actions[:, :3] = torch.clamp(err / term.cfg.pos_step, -1.0, 1.0)
            env.step(actions)

        def glide(p0, p1, fingers, speed):
            n = max(15, int((p1 - p0).norm().item() / speed))
            for k in range(1, n + 1):
                step(p0 + (p1 - p0) * mj(k / n), fingers)

        def trial(approach, hover):
            env.reset()
            for _ in range(20):
                step(cur(), -1.0)
            c0 = cube.data.root_pos_w.torch.clone()
            off = lambda z: torch.tensor([[0.0, -approach, z]], device=dev)
            hi, lo = c0 + off(args_cli.clear), c0 + off(hover)
            glide(cur(), hi, -1.0, args_cli.reach_speed)
            glide(cur(), lo, -1.0, args_cli.reach_speed * 0.6)
            for _ in range(8):
                step(lo, -1.0)
            pre = (cube.data.root_pos_w.torch[0, :2] - c0[0, :2]).norm().item()
            n = args_cli.close_steps
            for k in range(1, n + 1):
                step(lo, finger_cmd(k / n))
            for _ in range(10):
                step(lo, 1.0)
            glide(cur(), lo + torch.tensor([[0.0, 0.0, 0.15]], device=dev), 1.0, args_cli.reach_speed * 0.6)
            for _ in range(30):
                step(cur(), 1.0)
            h = hand.data.root_pos_w.torch[0]
            c = cube.data.root_pos_w.torch[0]
            held = bool(c[2] > c0[0, 2] + 0.05) and bool((c - h).norm() < 0.15)
            return held, pre, (c - h).tolist()

        if args_cli.sweep:
            for a in (0.10, 0.115, 0.13, 0.145):
                for hv in (0.045, 0.057, 0.07):
                    held, pre, rel = trial(a, hv)
                    print("SWEEP approach", a, "hover", hv, "pre_move", round(pre, 3),
                          "rel", [round(v, 3) for v in rel], "HELD" if held else "dropped", flush=True)
        else:
            held, pre, rel = trial(args_cli.approach, args_cli.hover)
            print("RESULT pre_move", round(pre, 3), "rel", [round(v, 3) for v in rel],
                  "HELD" if held else "dropped", flush=True)


if __name__ == "__main__":
    main()
