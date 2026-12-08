"""Natural-looking top-down grasp: curved reach, pre-shaped hand, overlapped close, arc lift.

Watch one run:  python scripts/run_env4.py --viz kit --approach 0.10 --hover 0.07
Sweep params:   python scripts/run_env4.py --sweep
"""
import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--physics", type=str, default="newton_mjwarp")
parser.add_argument("--approach", type=float, default=0.10, help="Cube distance ahead of the wrist (+y).")
parser.add_argument("--hover", type=float, default=0.07, help="Wrist height above cube centre at grasp.")
parser.add_argument("--preshape", type=float, default=-0.5, help="Finger command while reaching (-1 open .. 1 closed).")
parser.add_argument("--reach-time", type=float, default=2.0)
parser.add_argument("--swoop", type=float, default=0.10, help="Horizontal distance over which the hand drops onto the cube.")
parser.add_argument("--close-time", type=float, default=1.6)
parser.add_argument("--overlap", type=int, default=5, help="Steps the close starts before the reach ends.")
parser.add_argument("--lift-time", type=float, default=1.4)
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
        dt = float(getattr(env, "step_dt", 1.0 / 30.0))
        actions = torch.zeros(1, 12, device=dev)
        low = [9.0]
        # closing delay per driver: thumb_1, thumb_2, index, middle, ring, little
        delay = torch.tensor([0.0, 0.25, 0.0, 0.06, 0.12, 0.18], device=dev)

        def mj(t):
            t = min(max(t, 0.0), 1.0)
            return t**3 * (10 - 15 * t + 6 * t * t)

        def smooth(u):
            u = min(max(u, 0.0), 1.0)
            return u * u * (3 - 2 * u)

        def fingers_at(c, base):
            u = torch.clamp((c - delay) / (1.0 - delay.max()), 0.0, 1.0)
            u = u * u * (3 - 2 * u)
            return base + (1.0 - base) * u

        def step(goal, fingers):
            actions.zero_()
            actions[:, 6:] = fingers
            err = goal - (term._pos_t + origins)
            actions[:, :3] = torch.clamp(err / term.cfg.pos_step, -1.0, 1.0)
            env.step(actions)
            low[0] = min(low[0], hand.data.body_pos_w.torch[0, :, 2].min().item())

        def at(x, y, z):
            return torch.tensor([[x, y, z]], device=dev)

        def trial(approach, hover, pre):
            env.reset()
            low[0] = 9.0
            hold = term._pos_t + origins
            for _ in range(15):
                step(hold, pre)
            c0 = cube.data.root_pos_w.torch[0].clone()
            p0 = (term._pos_t + origins)[0].tolist()
            G = [c0[0].item(), c0[1].item() - approach, c0[2].item() + hover]
            n_reach = int(args_cli.reach_time / dt)
            n_close = int(args_cli.close_time / dt)
            n_lift = int(args_cli.lift_time / dt)
            close_start = n_reach - args_cli.overlap
            pre_move = 0.0
            for k in range(1, close_start + n_close + 1):
                y = p0[1] + mj(k / n_reach) * (G[1] - p0[1])
                x = p0[0] + mj(k / (0.7 * n_reach)) * (G[0] - p0[0])
                u = (y - (G[1] - args_cli.swoop)) / args_cli.swoop
                z = G[2] + (p0[2] - G[2]) * (1.0 - smooth(u))
                c = max(0.0, (k - close_start) / n_close)
                if k == close_start:
                    pre_move = (cube.data.root_pos_w.torch[0, :2] - c0[:2]).norm().item()
                step(at(x, y, z), fingers_at(c, pre))
            for _ in range(8):
                step(at(*G), 1.0)
            close_move = (cube.data.root_pos_w.torch[0, :2] - c0[:2]).norm().item()
            q = hand.data.joint_pos.torch[0, term._drv]
            frac = ((q - term._lo) / (term._hi - term._lo)).tolist()
            goal = at(*G)
            for k in range(1, n_lift + 1):
                t = k / n_lift
                goal = at(G[0], G[1] - 0.06 * mj((t - 0.2) / 0.8), G[2] + 0.20 * mj(t))
                step(goal, 1.0)
            for _ in range(30):
                step(goal, 1.0)
            h = hand.data.root_pos_w.torch[0]
            c = cube.data.root_pos_w.torch[0]
            held = bool(c[2] > c0[2] + 0.05) and bool((c - h).norm() < 0.2)
            tag = "SWEEP" if args_cli.sweep else "RESULT"
            print(tag, "approach", approach, "hover", hover, "pre", pre,
                  "pre_move", round(pre_move, 3), "close_move", round(close_move, 3),
                  "min_z", round(low[0], 3), "closure", [round(v, 2) for v in frac],
                  "rel", [round(v, 3) for v in (c - h).tolist()], "HELD" if held else "dropped", flush=True)

        if args_cli.sweep:
            for pre in (-1.0, -0.5):
                for a in (0.07, 0.09, 0.11):
                    for hv in (0.06, 0.07, 0.08):
                        trial(a, hv, pre)
        else:
            trial(args_cli.approach, args_cli.hover, args_cli.preshape)


if __name__ == "__main__":
    main()
