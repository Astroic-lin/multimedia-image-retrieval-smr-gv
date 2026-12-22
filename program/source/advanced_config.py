"""Settings for the advanced pipeline. The core config.py is left unchanged."""

import os

import config

# Folder that stores all persistent structures built from the Basic cache.
INDEX_DIR = os.path.join(config.BINARY_DIR, "index")
IVF_INDEX_PATH = os.path.join(INDEX_DIR, "ivf_index.npz")
DB_SIM_PATH = os.path.join(INDEX_DIR, "db_similarity.npz")
SIFT_VALUES_PATH = os.path.join(INDEX_DIR, "sift_values.npz")
SIFT_OFFSETS_PATH = os.path.join(INDEX_DIR, "sift_offsets.npy")

# High-dimensional indexing: 1000-D DNN probabilities + 64-D BoVW histogram.
IVF_CELLS = 32
IVF_NPROBE = 16
VECTOR_DIM = 1000 + config.BOVW_WORDS

# SCORING POINT A1: k-reciprocal re-ranking parameters.
# k controls the neighbourhood size; lambda weights the neighbours of neighbours.
RERANK_K = 20
RERANK_LAMBDA = 0.30
J_WEIGHT = 0.20

# SCORING POINT A2: geometric verification parameters.
GEO_TOP_N = 50
GEO_WEIGHT = 0.05
LOWE_RATIO = 0.75
RANSAC_THRESHOLD = 5.0
MIN_HOMOGRAPHY_INLIERS = 8

# Threshold chosen by advanced_evaluation.py after calibration.
DEFAULT_THRESHOLD = 0.90

# Report destinations (kept inside binary/results so the project stays self-contained).
RESULTS_DIR = config.RESULTS_DIR
BASIC_BASELINE_PATH = os.path.join(RESULTS_DIR, "basic_baseline.md")
ADVANCED_METRICS_PATH = os.path.join(RESULTS_DIR, "advanced_metrics.md")
EVALUATION_PATH = os.path.join(RESULTS_DIR, "evaluation.md")

# UI palette and typography (English labels are defined in advanced_ui.py).
UI_BG = "#F4F6FA"
UI_HEADER = "#1F2A44"
UI_CARD = "#FFFFFF"
UI_ACCENT = "#1E9E8A"
UI_TEXT = "#1B2430"
UI_MUTED = "#6B7A90"
UI_FONT = "Segoe UI"
