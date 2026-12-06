# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task registrations for the project."""

import gymnasium as gym

from isaaclab_tasks.utils import import_packages

import_packages(__name__, ["utils", ".mdp"])

##
# Register Gym environments.
##

gym.register(
    id="Inspire-Relocate-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "InspireHandsManipulation.tasks.relocate_env_cfg:RelocateEnvCfg",
    },
)
