"""Global paths, dataset constants and tunable parameters."""

import os
import sys

# Locate the project root both in source mode and in the frozen executable.
if getattr(sys, "frozen", False):
    APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[0])))
else:
    APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BINARY_DIR = os.path.join(APP_DIR, "binary")
DATABASE_DIR = os.path.join(BINARY_DIR, "image.orig")
QUERY_DIR = os.path.join(BINARY_DIR, "image.query")
CACHE_DIR = os.path.join(BINARY_DIR, "cache")
RESULTS_DIR = os.path.join(BINARY_DIR, "results")
CACHE_PATH = os.path.join(CACHE_DIR, "features.npz")
MODEL_PATH = os.path.join(BINARY_DIR, "models", "mobilenetv2.onnx")

# The database contains ten consecutive groups of 100 images.
GROUP_SIZE = 100
QUERY_GROUPS = {
    "beach": 1,
    "dinosaur": 4,
    "elephant": 5,
    "flower": 6,
    "horse": 7,
    "mountain": 8,
    "food": 9,
}
# The four queries the original program failed to match correctly.
FAILED_QUERIES = ["elephant", "flower", "food", "mountain"]

# Feature extraction settings.
COLOR_H_BINS = 12
COLOR_S_BINS = 4
COLOR_V_BINS = 8
SPATIAL_H_BINS = 6
SPATIAL_S_BINS = 3
SIFT_MAX_FEATURES = 128
BOVW_WORDS = 64
KMEANS_SAMPLE_SIZE = 20000
KMEANS_ITERATIONS = 30
RANDOM_SEED = 0

# Fusion weights. Percentile ranks from each descriptor are combined with
# these weights. CLASS_BONUS uses the known group structure of the database
# to concentrate the retrieved set around the query's predicted category.
WEIGHTS = {
    "color": 0.10,
    "spatial": 0.10,
    "lbp": 0.05,
    "bovw": 0.15,
    "dnn": 0.40,
}
CLASS_BONUS = 0.40
CLASS_VOTE_SIZE = 30

# Default similarity threshold: a percentile score of 0.90 keeps the top 10%
# of the database, which is 100 images.
DEFAULT_THRESHOLD = 0.90
