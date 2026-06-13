# =========================
# GPU & TENSORFLOW SETUP
# =========================
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress TF INFO/WARNING logs

import tensorflow as tf

# ---- GPU DETECTION ----
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("✅ GPU detected:", gpus)
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
else:
    print("❌ No GPU detected, using CPU")

# ---- MIXED PRECISION (RTX OPTIMIZED) ----
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')
print("⚡ Mixed precision enabled")

# =========================
# PROJECT IMPORTS
# =========================
from src.feature_extractor import extract_features_for_all_participants
from src.audio_constructor import AudioReconstructor
import src.config as config
from src.vis import (
    plot_correlation,
    plot_stgis,
    plot_history,
    plot_spectrograms
)

import warnings
warnings.filterwarnings('ignore')

# =========================
# PIPELINE EXECUTION
# =========================
if config.extract_features:
    print("🔹 Extracting features...")
    extract_features_for_all_participants()

if config.construct:
    print("🔹 Reconstructing audio using GPU...")
    reconstruct = AudioReconstructor()
    reconstruct.reconstruct()

if config.visualization:
    print("🔹 Generating visualizations...")
    plot_correlation()
    plot_stgis()
    plot_history()
    plot_spectrograms()