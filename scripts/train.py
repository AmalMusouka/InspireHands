"""PPO training entry point for the Inspire Hand Relocate task.

Runs RLAlg's PPO on top of the Isaac Lab manager-based RL environment
(Inspire-Relocate-v0) with the Newton (MuJoCo Warp) physics backend.

Currently the objective is intentionally minimal: learn to pick the cube up
(grasp + lift). No training loop is fully tuned yet; this script is the
plumbing for the first PPO rollout/update.
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--backend", default="newton")
parser.add_argument("--num-envs", type=int, default=4)
parser.add_argument("--horizon", type=int, default=64)  # rollout steps H
parser.add_argument("--gae-gamma", type=float, default=0.99)
parser.add_argument("--gae-lambda", type=float, default=0.95)
add_launcher_args(parser)
args_cli = parser.parse_args()


def main():
    import torch
    from RLAlg.alg.ppo import PPO
    from RLAlg.buffer import compute_gae
    from RLAlg.nn.layers import CriticHead, GaussianHead

    from isaaclab_tasks.utils import resolve_task_config

    import InspireHandsManipulation.tasks  # noqa: F401

    overrides = [f"physics={'newton_mjwarp' if args_cli.backend == 'newton' else 'isaacsim_physx'}"]
    cfg, _ = resolve_task_config("Inspire-Relocate-v0", "", overrides=overrides)
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.episode_length_s = 8.0
    args_cli.physics = None

    with launch_simulation(cfg, args_cli):
        from isaaclab.envs import ManagerBasedRLEnv

        env = ManagerBasedRLEnv(cfg=cfg)
        env.reset()

        num_envs = env.num_envs
        device = torch.device(env.device)

        # --- models -------------------------------------------------------------
        policy = GaussianHead(
            feature_dim=18,
            action_dim=12,
            max_action=1.0,
            state_dependent_std=False,
        )
        critic = CriticHead(
            feature_dim=18,
            value_dim=1,
        )
        policy = policy.to(device)
        critic = critic.to(device)
        optimizer = torch.optim.Adam(
            list(policy.parameters()) + list(critic.parameters()),
            lr=3e-4,
        )

        # --- rollout ------------------------------------------------------------
        H = args_cli.horizon
        observations = []
        actions = []
        log_probs = []
        entropies = []
        rewards = []
        values = []
        next_values = []
        terminated = []
        truncated = []

        obs_out, _ = env.reset()
        obs = obs_out["policy"].detach().reshape(num_envs, -1).to(device)  # [N, 18]
        for _t in range(H):
            observations.append(obs.clone())
            step = policy(obs)
            action = step.action.detach().reshape(num_envs, -1)  # env step must not carry grad
            log_probs.append(step.log_prob.reshape(num_envs))
            entropies.append(step.entropy.reshape(num_envs))
            actions.append(action)
            obs_out, reward, terminated_t, truncated_t, _ = env.step(action)
            obs_next = obs_out["policy"].detach().reshape(num_envs, -1).to(device)  # [N, 18]
            reward = reward.detach().reshape(-1).to(device)
            values.append(critic(obs).value.detach().reshape(-1))
            rewards.append(reward)
            terminated.append(terminated_t.detach().reshape(-1).to(device=device, dtype=torch.bool))
            truncated.append(truncated_t.detach().reshape(-1).to(device=device, dtype=torch.bool))
            next_values.append(critic(obs_next).value.detach().reshape(-1))
            obs = obs_next

        observations_t = torch.stack(observations, dim=0)  # [H, N, obs_dim]
        actions_t = torch.stack(actions, dim=0)  # [H, N, action_dim]
        log_probs_t = torch.stack(log_probs, dim=0)  # [H, N]
        torch.stack(entropies, dim=0)  # [H, N]
        rewards_t = torch.stack(rewards, dim=0)  # [H, N]
        values_t = torch.stack(values, dim=0)  # [H, N]
        next_values_t = torch.stack(next_values, dim=0)  # [H, N]
        terminated_t = torch.stack(terminated, dim=0)  # [H, N]
        truncated_t = torch.stack(truncated, dim=0)  # [H, N]

        returns, advantages = compute_gae(
            rewards=rewards_t,
            values=values_t,
            terminated=terminated_t,
            last_values=next_values_t[-1],
            gamma=args_cli.gae_gamma,
            lambda_=args_cli.gae_lambda,
            truncated=truncated_t,
        )

        # --- update -------------------------------------------------------------
        policy_result = PPO.compute_policy_loss(
            policy,
            log_probs_hat=log_probs_t[-1],
            observations=observations_t[-1],
            actions=actions_t[-1],
            advantages=advantages[-1],
            clip_ratio=0.2,
            entropy_coef=0.01,
        )
        value_result = PPO.compute_value_loss(
            critic,
            observations=observations_t[-1],
            returns=returns[-1],
        )
        loss = policy_result["loss"] + 0.5 * value_result["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        print(
            "PPO_UPDATE",
            float(loss),
            float(policy_result["loss"]),
            float(value_result["loss"]),
        )


if __name__ == "__main__":
    main()
