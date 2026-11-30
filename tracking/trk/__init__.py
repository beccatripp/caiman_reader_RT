"""Cross-session ROI tracking for OLL CaImAn planes (see tracking/README.md).

Reuses the classifier package (classifier/cmclf) for plane loading, label files,
registration transforms and SLURM helpers, so classifier/ is put on sys.path."""
import os
import sys

TRACKING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(TRACKING_DIR)
CLASSIFIER_DIR = os.path.join(REPO_DIR, "classifier")
if CLASSIFIER_DIR not in sys.path:
    sys.path.insert(0, CLASSIFIER_DIR)
