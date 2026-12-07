
from pathlib import Path

# ==========================================
# 1. MAIN PROJECT DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent


# ==========================================
# 2. DATASET DIRECTORIES
# ==========================================

DATASET_DIR = BASE_DIR / "dataset"

RAW_DATA_DIR = DATASET_DIR / "raw"

PROCESSED_DATA_DIR = DATASET_DIR / "processed"


# ==========================================
# 3. MODEL AND OUTPUT DIRECTORIES
# ==========================================

MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = BASE_DIR / "outputs"

GRAPH_DIR = OUTPUT_DIR / "graphs"

REPORT_DIR = OUTPUT_DIR / "reports"


# ==========================================
# 4. IMAGE SETTINGS
# ==========================================

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 16


# ==========================================
# 5. TRAINING SETTINGS
# ==========================================

RANDOM_STATE = 42

TEST_SIZE = 0.2


# ==========================================
# 6. SUPPORTED IMAGE FORMATS
# ==========================================

IMAGE_EXTENSIONS = [
    "*.png",
    "*.jpg",
    "*.jpeg"
]


# ==========================================
# 7. CREATE REQUIRED FOLDERS
# ==========================================

REQUIRED_FOLDERS = [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    OUTPUT_DIR / "features",
    GRAPH_DIR,
    REPORT_DIR
]

for folder in REQUIRED_FOLDERS:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# 8. CONFIGURATION CHECK
# ==========================================

print("Project configuration loaded successfully.")
