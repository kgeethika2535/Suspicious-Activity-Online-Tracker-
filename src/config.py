from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
LABELS_DIR = DATA_DIR / "Labels"
PLOTS_DIR = BASE_DIR / "plots"
MODELS_DIR = BASE_DIR / "models"
FEATURES_DIR = BASE_DIR / "features"

PLOTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
FEATURES_DIR.mkdir(exist_ok=True)

ACTIVITY_CLASSES = [
    "Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion",
    "Fighting", "Robbery", "Shooting", "Shoplifting", "Stealing",
    "Vandalism", "RoadAccidents"
]

POSE_MODEL = "yolo11n-pose.pt"
TEMPORAL_WINDOW = 30
STRIDE = 5
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 200
MAX_DEPTH = 10
LEARNING_RATE = 0.01
SUBSAMPLE = 0.85
COLSAMPLE_BYTREE = 0.85
MIN_CHILD_WEIGHT = 5
GAMMA = 0.2
REG_ALPHA = 0.5
REG_LAMBDA = 10.0
SCALE_POS_WEIGHT = 1.35
EARLY_STOPPING_ROUNDS = 50
N_JOBS = -1
CV_FOLDS = 5
USE_HYPERPARAMETER_TUNING = False
HYPERPARAMETER_TUNING_ITERATIONS = 20

DEVICE = None
BATCH_SIZE = 16
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
FRAME_BATCH_SIZE = 16
NUM_WORKERS = 4
MAX_FRAMES_PER_VIDEO = 50
USE_BALANCED_SUBSET = True
MAX_SAMPLES_PER_CLASS = 50
MAX_SAMPLES_PER_ACTIVITY = 25
MIN_KEYPOINTS_PER_VIDEO = 3
MAX_NO_PERSON_FRAMES = 150
TARGET_KEYPOINTS_PER_VIDEO = 15

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

KEYPOINT_PAIRS = [
    (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
    (11, 12), (11, 13), (12, 14), (13, 15), (14, 16)
]

