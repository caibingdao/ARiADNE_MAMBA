# saving path
USE_MAMBA = True
FOLDER_NAME = 'ariadne1'
RUN_FOLDER_NAME = (
    f'{FOLDER_NAME}_mamba_3.4' if USE_MAMBA else FOLDER_NAME
)
model_path = f'model/{RUN_FOLDER_NAME}'
train_path = f'train/{RUN_FOLDER_NAME}'
gifs_path = f'gifs/{RUN_FOLDER_NAME}'

# save training data
SUMMARY_WINDOW = 32  # how many training steps before writing data to tensorboard
LOAD_MODEL = True  # do you want to load the model trained before
SAVE_IMG_GAP = 100  # how many episodes before saving a gif
# map and planning resolution
CELL_SIZE = 0.4  # meter, your map resolution
NODE_RESOLUTION = 4.0  # meter, your node resolution
FRONTIER_CELL_SIZE = 2 * CELL_SIZE  # do you want to downsample the frontiers

# map representation
FREE = 255  # value of free cells in the map
OCCUPIED = 1  # value of obstacle cells in the map
UNKNOWN = 127  # value of unknown cells in the map

# sensor and utility range
SENSOR_RANGE = 16  # meter
UTILITY_RANGE = 0.8 * SENSOR_RANGE  # consider frontiers within this range as observable
MIN_UTILITY = 2  # ignore the utility if observable frontiers are less than this value

# updating map range w.r.t the robot
UPDATING_MAP_SIZE = 4 * SENSOR_RANGE + 4 * NODE_RESOLUTION  # nodes outside this range will not be affected by current measurements

# training parameters
MAX_EPISODE_STEP = 128
REPLAY_SIZE = 3000
MINIMUM_BUFFER_SIZE = 2000
BATCH_SIZE = 32
LEARNER_UPDATES_PER_TRAIN = 8
LR = 1e-5
GAMMA = 1
NUM_META_AGENT = 15  # five rollout workers on each of three GPUs
RUNNER_GPU_FRACTION = 0.20
RAY_ROLLOUT_GPUS = 3  # GPUs 0-2 collect; GPU 3 is learner-only
LEARNER_GPU_INDEX = 3
RAY_OBJECT_STORE_MEMORY = 3 * 1024 ** 3

# temporal sequence data collection
COLLECT_TRAJECTORY = True
TEMPORAL_SEQUENCE_LENGTH = 16
TEMPORAL_TOKEN_DIM = 128
ACTION_EMBEDDING_DIM = 16

# reversible phase-two history optimizations
USE_ROLLOUT_HISTORY_CACHE = True
USE_LEARNER_HISTORY_DEDUP = False

# network parameters
NODE_INPUT_DIM = 4
EMBEDDING_DIM = 128

# Mamba temporal branch and concat-MLP fusion
MAMBA_SEQ_LEN = TEMPORAL_SEQUENCE_LENGTH
MAMBA_D_MODEL = TEMPORAL_TOKEN_DIM
MAMBA_D_STATE = 16
MAMBA_D_CONV = 4
MAMBA_EXPAND = 2
FUSION_HIDDEN_DIM = EMBEDDING_DIM

# Graph parameters
K_SIZE = 25  # the number of neighboring nodes, fixed
NODE_PADDING_SIZE = 360  # the number of nodes will be padded to this value, need it for batch training

# GPU usage
USE_GPU = True  # do you want to collect training data using GPUs (better not)
USE_GPU_GLOBAL = True  # do you want to train the network using GPUs
ENABLE_MULTI_GPU_DATA_PARALLEL = False
ENABLE_DISTRIBUTED_LEARNER = False
DISTRIBUTED_BACKEND = 'nccl'

# learner performance experiments (all disabled by default)
ENABLE_TRAIN_PROFILING = True
PROFILE_WARMUP_UPDATES = 10
PROFILE_ACTIVE_UPDATES = 50
PROFILE_LOG_INTERVAL = 10

USE_BF16 = True
CHECK_TRAIN_FINITE = False
USE_HISTORY_CHECKPOINT = False
HISTORY_GRAPH_BATCH_SIZE = 32
SKIP_PADDED_HISTORY_GRAPHS = True
TRIM_HISTORY_GRAPH_NODES = True
REUSE_CURRENT_Q_FORWARD = False
USE_NON_BLOCKING_TRANSFER = False
USE_UNION_HISTORY_COLLATE = True

# Loop Recovery V4.0: regional revisit plus point-repeat detection.
# Set this to False to preserve the original policy behavior exactly.
USE_LOCAL_REVISIT_RECOVERY = True
LOCAL_REVISIT_HISTORY_LENGTH = 10
LOCAL_REVISIT_GRAPH_RADIUS = 2 * NODE_RESOLUTION
LOCAL_REVISIT_MIN_COUNT = 7
LOCAL_REVISIT_SCORE_THRESHOLD = (
    LOCAL_REVISIT_MIN_COUNT / LOCAL_REVISIT_HISTORY_LENGTH
)
# Compatibility/diagnostic value only; Recovery V2.1 does not exit on score.
LOCAL_REVISIT_EXIT_THRESHOLD = 0.5
LOCAL_REVISIT_PROGRESS_WINDOW = 8
LOCAL_REVISIT_COVERAGE_THRESHOLD = 0.001
LOCAL_REVISIT_TRIGGER_STEPS = 3

# Point-repeat evidence is counted only inside the mapped 10-step history.
# It owns a separate streak counter so regional and point evidence cannot
# alternate across steps and accidentally satisfy one shared trigger gate.
USE_POINT_REPEAT_DETECTION = True
POINT_REPEAT_MAX_COUNT = 3
POINT_REPEAT_TOP_K = 3
POINT_REPEAT_TOP_K_COUNT = 8
POINT_REPEAT_TRIGGER_STEPS = 3
LOCAL_REVISIT_DEBUG_VISUALIZATION = False
RECOVERY_GOAL_TOLERANCE = 0.5 * NODE_RESOLUTION
RECOVERY_MAX_STEPS = 32
RECOVERY_PATH_FAILURE_LIMIT = 3

# Frontier-driven target selection is retained from V3.0. Disable this switch
# to recover the V2.1 nearest-node target selection for ablation experiments.
USE_FRONTIER_ESCAPE = True
ESCAPE_MIN_DISTANCE = 12.0
ESCAPE_MIN_LOOP_DISTANCE = 8.0
ESCAPE_DISTANCE_EPS = 1.0

# Recovery diagnostics. These do not affect triggering or action selection.
ENABLE_RECOVERY_VIS = True
SAVE_RECOVERY_EVENT_LOG = True
RECOVERY_EVENT_LOG_PATH = f'{gifs_path}/recovery_events'
SAVE_TRIGGERED_RECOVERY_ARTIFACTS = True
TRIGGERED_RECOVERY_ARTIFACT_PATH = (
    f'{gifs_path}/loop_recovery_v4_triggered'
)
TRIGGERED_RECOVERY_GIF_DURATION = 0.5
RECOVERY_TRIGGER_COLOR = 'red'
RECOVERY_TRIGGER_MARKER = 'x'
RECOVERY_TRIGGER_MARKER_SIZE = 80
RECOVERY_TRIGGER_LINE_WIDTH = 2
RECOVERY_TRIGGER_LABEL_FONT_SIZE = 9
RECOVERY_TRIGGER_LABEL_OFFSET_CELLS = (2.0, -2.0)
RECOVERY_PATH_COLOR = 'gold'
RECOVERY_PATH_LINE_WIDTH = 3
RECOVERY_TARGET_COLOR = 'lime'
RECOVERY_TARGET_MARKER = '*'
RECOVERY_TARGET_MARKER_SIZE = 110
