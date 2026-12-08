import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from InspireHandsManipulation.assets import INSPIREHANDSMANIPULATION_ASSETS_DIR

INSPIRE_HAND_USD_PATH = INSPIREHANDSMANIPULATION_ASSETS_DIR / "inspire_hand" / "inspire_hand_sim.usda"

DRIVEN = [
    "right_thumb_1_joint",
    "right_thumb_2_joint",
    "right_index_1_joint",
    "right_middle_1_joint",
    "right_ring_1_joint",
    "right_little_1_joint",
]

FOLLOWERS = [
    "right_thumb_3_joint",
    "right_thumb_4_joint",
    "right_index_2_joint",
    "right_middle_2_joint",
    "right_ring_2_joint",
    "right_little_2_joint",
]

INSPIRE_HAND_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(INSPIRE_HAND_USD_PATH),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=False),
    ),
    # Start floating across the desk, palm down, fingers pointing towards the
    # cube, well above the table surface (human-ish hand height, ~0.98 m).
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.9, -0.50, 0.98), rot=(-0.5, 0.5, 0.5, 0.5)),
    actuators={
        "driven": ImplicitActuatorCfg(
            joint_names_expr=DRIVEN,
            stiffness=200.0,
            damping=20.0,
            armature=0.01,
        ),
        "followers": ImplicitActuatorCfg(
            joint_names_expr=FOLLOWERS,
            stiffness=15.0,
            damping=1.5,
            effort_limit_sim=20.0,
            velocity_limit_sim=20.0,
            armature=0.01,
        ),
    },
)
