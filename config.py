"""
Configuration - 5 FDD uplink->downlink channel-prediction datasets (DeepMIMO v4).

    Task      : 10 UL history frames -> k future DL frames (k = 1..5)
    Samples   : 30 000 locations per dataset
    Antennas  : 1x16 ULA (16 BS antennas), single-antenna user
    Subcarriers: 64 per link (UL band + DL band of one 1 MHz OFDM grid)
    Speeds    : mixed 100..360 km/h, step 20 (14 values, balanced)
    SNR       : 15 dB AWGN on BOTH UL history and DL targets
    Frames    : 0.25 ms apart (keeps 3.5 GHz Doppler learnable)
    Bandwidth : 1 MHz total (SCS 7.8125 kHz) - UL/DL bands ~0.5 MHz apart,
                inside the channel coherence bandwidth -> learnable mapping.
"""
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- scenario
SCENARIO_NAME = "asu_campus_3p5"   # DeepMIMO v4 scenario (3.5 GHz, 131k users)

# ----------------------------------------------------------------- samples
NUM_SAMPLES = 30000                # locations per dataset
MIN_PATHS = 1                      # keep only users with >= this many paths
SEED = 42
SNR_DB = 15.0                      # 15 dB AWGN on BOTH UL history and DL
                                   # targets (per sample). None = no noise.

# ------------------------------------------------------------------ frames
N_UL_FRAMES = 10                   # historical uplink frames (input)
N_DL_FRAMES_MAX = 5                # max future downlink frames
DL_HORIZONS = [1, 2, 3, 4, 5]      # the 5 datasets
N_TOTAL_FRAMES = N_UL_FRAMES + N_DL_FRAMES_MAX          # 15 time instants
FRAME_DURATION_S = 2.5e-4          # 0.25 ms between consecutive frames
TIMES_S = np.arange(N_TOTAL_FRAMES) * FRAME_DURATION_S

# ------------------------------------------------------------------ speeds
SPEED_MIN_KMH = 100
SPEED_MAX_KMH = 360
SPEED_STEP_KMH = 20
SPEEDS_KMH = np.arange(SPEED_MIN_KMH, SPEED_MAX_KMH + SPEED_STEP_KMH, SPEED_STEP_KMH)
KMH_TO_MS = 1.0 / 3.6

# ------------------------------------------------------- antennas and OFDM
BS_ANT_SHAPE = [16, 1]             # 1x16 ULA -> 16 BS antennas
UE_ANT_SHAPE = [1, 1]              # single-antenna user
ANT_SPACING = 0.5                  # wavelengths (lambda/2)
N_ANT = int(np.prod(BS_ANT_SHAPE))
N_SUBCARRIERS = 64                 # per link
BANDWIDTH_HZ = 1e6                 # total OFDM bandwidth (SCS 7.8125 kHz)
TOTAL_SC = 2 * N_SUBCARRIERS       # 64 UL + 64 DL generated together
UL_SC_IDX = np.arange(0, N_SUBCARRIERS)
DL_SC_IDX = np.arange(N_SUBCARRIERS, TOTAL_SC)

# ----------------------------------------------------------------- storage
ROOT_DIR = Path("./datasets_fdd")
UL_FILE = ROOT_DIR / "ul_history.npy"      # (30000,10,16,64) shared by all 5
DL_FILE_NAME = "dl_future.npy"


def dl_file(k: int) -> Path:
    return ROOT_DIR / f"dataset_{k}" / DL_FILE_NAME


LABELS_DIR = ROOT_DIR / "labels"
SPEED_FILE = LABELS_DIR / "speeds_kmh.npy"          # (30000,)
VELOCITY_FILE = LABELS_DIR / "velocities_mps.npy"   # (30000, 3)
USER_IDX_FILE = LABELS_DIR / "user_indices.npy"     # (30000,)
TIMES_FILE = LABELS_DIR / "timestamps_s.npy"        # (15,)
META_FILE = ROOT_DIR / "metadata.json"
MANIFEST_FILE = ROOT_DIR / "manifest.json"          # per-batch CRC32
REPORT_FILE = ROOT_DIR / "validation_report.json"
LOG_FILE = ROOT_DIR / "generation_log.txt"

DTYPE = np.complex64
BATCH_SIZE = 500                   # users per DeepMIMO channel-computation call

# ---------------------------------------------------- validation / repair
POWER_OUTLIER_DB = 60.0            # flag samples +/-60 dB from median power
FROZEN_CORR_TH = 0.999999          # frames more correlated -> Doppler missing
N_SPOT_CHECK = 1000                # samples for identity/slice spot checks
MAX_REPAIR_ROUNDS = 8              # regenerate bad samples until all pass
DISK_MARGIN = 1.05
CRC_CHECK = True
