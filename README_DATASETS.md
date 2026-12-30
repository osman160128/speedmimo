# 5 FDD UL→DL Channel-Prediction Datasets (DeepMIMO v4)

## Specs

| Item | Value |
|---|---|
| Task | 10 UL history frames → k future DL frames (k = 1..5 → 5 datasets) |
| Locations | 30 000 per dataset (shared input, per-sample speed labels) |
| Antennas | **1×16 ULA** (16 BS antennas), single-antenna user, λ/2 spacing |
| Subcarriers | 64 per link (UL band = lower 64, DL band = upper 64) |
| Bandwidth | 1 MHz total, SCS 7.8125 kHz (UL/DL centers 0.5 MHz apart) |
| Speeds | mixed **100 → 360 km/h, step 20** (14 values, balanced ~2143 each) |
| SNR | **15 dB** AWGN on **both** UL history and DL targets (set `SNR_DB` in `config.py`; `None` = clean) |
| Frames | 0.25 ms apart (t = 0…3.5 ms; UL 0–2.25 ms, DL 2.5–3.5 ms) |
| Carrier | 3.5 GHz (DeepMIMO `asu_campus_3p5`) |
| Dims | input `(30000, 10, 16, 64)`, target `(30000, k, 16, 64)`, complex64 |

## Run (PyCharm)

```bash
pip install -r requirements.txt      # once (interpreter: miniconda)
python generate_datasets.py          # ~5-8 min + auto-validation/repair
python validation.py                 # re-check saved datasets anytime
```

First run auto-downloads the DeepMIMO scenario (~30 MB) into
`deepmimo_scenarios/`.

## Output (`datasets_fdd/`, ~6 GB)

```
ul_history.npy            (30000, 10, 16, 64)  shared input (15 dB SNR)
dataset_1/dl_future.npy   (30000, 1, 16, 64)   clean
dataset_2/dl_future.npy   (30000, 2, 16, 64)
dataset_3/dl_future.npy   (30000, 3, 16, 64)
dataset_4/dl_future.npy   (30000, 4, 16, 64)
dataset_5/dl_future.npy   (30000, 5, 16, 64)
labels/                   speeds_kmh, velocities_mps, user_indices, timestamps_s
metadata.json / manifest.json / validation_report.json / generation_log.txt
```

## Per-speed TEST datasets (`generate_speed_testsets.py`)

14 standalone test datasets, ONE fixed speed each (random heading only):

```bash
python generate_speed_testsets.py           # 14 x 6000 samples, k=5 only
python generate_speed_testsets.py --smoke   # tiny sanity run (200/speed)
```

Output (`datasets_speed_test/`, ~10 GB):

```
speed_100/ ... speed_360/     (14 folders, step 20 km/h)
    ul_history.npy            (6000, 10, 16, 64)  @15 dB SNR
    dataset_5/dl_future.npy   (6000, 5, 16, 64)  k = 5 only
    labels/                   speeds_kmh, velocities_mps, user_indices
    manifest.json / metadata.json
summary.json / labels/timestamps_s.npy
```

- Users are disjoint across all 14 datasets (fresh test locations).
- Each dataset is auto-validated (finite/dead/outlier/frozen/CRC) and bad
  samples are regenerated from a reserve pool, same as the main generator.

## Automatic validation (auto-repairs broken samples until all pass)

1. **structure** – exact shapes/dtypes
2. **labels** – 14 speeds balanced, unique users, monotonic timestamps
3. **numeric** – no NaN/Inf, no dead frames, no ±60 dB power outliers
4. **temporal** – frames not frozen (Doppler applied), same-band temporal
   correlation decreases with speed
5. **ul_vs_dl** – UL and DL bands not identical
6. **integrity** – per-batch CRC32; dataset_1..4 exact slices of dataset_5
