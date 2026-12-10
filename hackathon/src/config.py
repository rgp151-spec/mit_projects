"""Project-wide settings. Edit these on day 1 once the real data is in.

Every script also takes command-line flags (--data, --target, --id, --metric) that
override these, so you can switch between the real and synthetic data without editing.
"""

# Folder (relative to the project root) holding train.csv and test.csv.
#   "data"            -> real competition data
#   "data/synthetic"  -> fake practice data from src/make_synthetic.py
DATA_DIR = "data"

# Target column (real data: integers 1-7, see the participant guide).
# If this column isn't in train.csv (e.g. the synthetic data), the target is inferred as
# the only column in train.csv that isn't in test.csv.
TARGET = "target"

# ID column used in the submission file.
ID_COL = "row_id"

# Name of the prediction column in the submission file. The guide requires exactly
# "row_id,target" with integers 1-7 and 20,000 rows.
SUBMISSION_COL = "target"

# The class labels in order, if there is one. None = sort the labels.
# Real data: 1 Under Maintenance, 2 Not Ready, 3 Degraded, 4 Caution, 5 Standard,
# 6 High Performance, 7 Peak Condition. Sorting gives exactly 1..7, so None is correct.
# Note: 2..7 is a health scale, but 1 (Under Maintenance) is NOT on it (recently
# serviced, low uptime, otherwise average health). --mode ordinal will handle it poorly.
# Labels not in a list given here make load() fall back to sorting (so synthetic still works).
CLASS_ORDER = None

# Columns removed before any model sees them (features.build drops them if present).
#   shift_reliability_index: near-perfect target leak in train (Spearman 0.956), pure
#       uniform noise in test (correlation with its train-learned prediction: -0.008).
#   motion_elegance_score: no relation to the target (class means 67.4-67.8, MI = 0).
EXCLUDE = ["shift_reliability_index", "motion_elegance_score"]

# Metric that tuning steps (ordinal thresholds, class weights) optimize.
# "acc" = accuracy, "f1" = macro F1. The leaderboard reports accuracy (confirmed from the
# first upload, Nov 29, 2026: cat_multiclass_domain_s3 scored 0.85995 vs OOF 0.8549).
METRIC = "acc"

N_FOLDS = 5
FOLD_SEED = 42
