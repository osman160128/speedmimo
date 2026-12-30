"""
Generate the 5 FDD uplink->downlink channel-prediction datasets (DeepMIMO v4).

    dataset_k :  input  = ul_history.npy           (30000, 10, 16, 64)  [shared]
                 target = dataset_k/dl_future.npy  (30000,  k, 16, 64)
    Speeds    : mixed 100..360 km/h, step 20 (14 values, balanced)
    SNR       : 15 dB AWGN on BOTH UL history and DL targets
                (set SNR_DB in config.py; None = clean)
    Antennas  : 1x16 ULA (16) | Subcarriers: 64/link | Frames 0.25 ms apart

Pipeline
--------
1. Pre-flight (deepmimo installed, API supports times=, disk space).
2. Load scenario (auto-download on first run), keep users with >= 1 path.
3. Draw 30 000 users + balanced random speeds (14 values) + random headings
   -> per-user velocity vector (m/s) -> per-path Doppler.
4. Per batch: trim, set rx_vel, compute_channels(times = 0..3.5 ms) with
   Doppler -> split 128 subcarriers into UL band (0..63) / DL band (64..127):
       UL frames t0..t9  + AWGN 15 dB  -> ul_history.npy   (shared)
       DL frames t10..t14 (clean)      -> dataset_5/dl_future.npy
5. dataset_1..4 = exact row slices dl5[:, :k] (derived on disk).
6. Full validation; broken samples regenerated with fresh users and
   re-validated, looping until everything passes.

Run:   python generate_datasets.py
"""
import json
import shutil
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np

import config as C
import validation


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    C.ROOT_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- preflight
def preflight():
    try:
        import deepmimo as dm  # noqa: F401
    except ImportError:
        sys.exit("deepmimo not installed. Run:  pip install -r requirements.txt")
    import inspect
    import deepmimo as dm
    if "times" not in inspect.signature(dm.Dataset.compute_channels).parameters:
        sys.exit("deepmimo too old: needs compute_channels(times=...). "
                 "Upgrade:  pip install -U deepmimo")
    need = (C.NUM_SAMPLES * (C.N_UL_FRAMES + sum(C.DL_HORIZONS))
            * C.N_ANT * 64 * np.dtype(C.DTYPE).itemsize)
    free = shutil.disk_usage(".").free
    if free < need * C.DISK_MARGIN:
        sys.exit(f"not enough disk: need ~{need/1e9:.1f} GB, have {free/1e9:.1f} GB")
    log(f"Pre-flight OK (disk {free/1e9:.1f} GB free, need ~{need/1e9:.1f} GB)")


# ------------------------------------------------------------------ DeepMIMO
def load_scenario():
    import deepmimo as dm
    try:
        ds = dm.load(C.SCENARIO_NAME)
        log(f"Scenario loaded: {ds.n_ue} user positions")
        return ds
    except Exception as e:
        log(f"Scenario not loadable ({type(e).__name__}); downloading fresh...")
    base = Path("deepmimo_scenarios")
    for p in (base / C.SCENARIO_NAME,
              base / f"{C.SCENARIO_NAME}_downloaded",
              base / f"{C.SCENARIO_NAME}_downloaded.zip"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink(missing_ok=True)
    dm.download(C.SCENARIO_NAME)
    ds = dm.load(C.SCENARIO_NAME)
    log(f"Scenario loaded: {ds.n_ue} user positions")
    return ds


def make_ch_params():
    import deepmimo as dm
    p = dm.ChannelParameters()
    p.bs_antenna.shape = C.BS_ANT_SHAPE          # 1x16 ULA
    p.bs_antenna.spacing = C.ANT_SPACING
    p.ue_antenna.shape = C.UE_ANT_SHAPE
    p.ue_antenna.spacing = C.ANT_SPACING
    p.ofdm.subcarriers = C.TOTAL_SC              # 64 UL + 64 DL
    p.ofdm.selected_subcarriers = np.arange(C.TOTAL_SC)
    p.ofdm.bandwidth = C.BANDWIDTH_HZ            # 1 MHz
    p.freq_domain = True
    p.doppler = True
    return p


def select_users(ds, rng):
    active = np.asarray(ds.get_idxs("active"))
    n_paths = np.asarray(ds.num_paths)
    active = active[n_paths[active] >= C.MIN_PATHS]
    if len(active) < C.NUM_SAMPLES:
        sys.exit(f"only {len(active)} active users, need {C.NUM_SAMPLES}")
    rng.shuffle(active)
    log(f"Active users: {len(active)} (using {C.NUM_SAMPLES}, "
        f"reserve {len(active) - C.NUM_SAMPLES})")
    return active


def assign_speeds(rng):
    """Balanced mixed speeds from the 14 values + random heading."""
    speeds = np.tile(C.SPEEDS_KMH, C.NUM_SAMPLES // len(C.SPEEDS_KMH) + 1)
    speeds = speeds[:C.NUM_SAMPLES]
    rng.shuffle(speeds)
    heading = rng.uniform(0, 2 * np.pi, C.NUM_SAMPLES)
    v = speeds * C.KMH_TO_MS
    vel = np.stack([v * np.cos(heading), v * np.sin(heading),
                    np.zeros_like(v)], axis=1)
    return speeds.astype(np.int32), vel


# ------------------------------------------------------------ channel batch
_NOISE_RNG = np.random.default_rng(C.SEED * 7 + 1)


def add_awgn(h, snr_db=C.SNR_DB, rng=_NOISE_RNG):
    """Per-sample complex AWGN at exactly snr_db.
    snr_db=None -> no noise, data kept clean."""
    if snr_db is None:
        return h.astype(C.DTYPE)
    p_sig = (np.abs(h) ** 2).mean(axis=(1, 2, 3), keepdims=True)
    sigma = np.sqrt(p_sig / (10 ** (snr_db / 10)) / 2)
    noise = sigma * (rng.standard_normal(h.shape)
                     + 1j * rng.standard_normal(h.shape))
    return (h + noise).astype(C.DTYPE)


def compute_frames(ds, ch_params, user_ids, vel):
    """-> (ul (B,10,A,64) noisy@15dB, dl (B,5,A,64) clean) complex64."""
    sub = ds.trim(idxs=np.asarray(user_ids))
    sub.rx_vel = vel                              # per-path Doppler
    chs = sub.compute_channels(ch_params, times=C.TIMES_S)
    h = np.asarray(chs)[:, 0]                     # (B, A, 128 sc, 15 t)
    h = np.moveaxis(h, -1, 1)                     # (B, 15 t, A, 128 sc)
    ul = h[:, :C.N_UL_FRAMES][:, :, :, C.UL_SC_IDX]
    dl = h[:, C.N_UL_FRAMES:][:, :, :, C.DL_SC_IDX]
    return add_awgn(ul), add_awgn(dl)      # 15 dB noise on BOTH UL and DL


def _crc(arr):
    return zlib.crc32(np.ascontiguousarray(arr).tobytes())


# --------------------------------------------------------------- generation
def generate(ds, ch_params, users, vel):
    C.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    C.dl_file(5).parent.mkdir(parents=True, exist_ok=True)
    n, bs, A = C.NUM_SAMPLES, C.BATCH_SIZE, C.N_ANT
    ul_mm = np.lib.format.open_memmap(C.UL_FILE, "w+", C.DTYPE,
                                      (n, C.N_UL_FRAMES, A, 64))
    dl5_mm = np.lib.format.open_memmap(C.dl_file(5), "w+", C.DTYPE,
                                       (n, C.N_DL_FRAMES_MAX, A, 64))
    manifest = {"batch_size": bs, "crc32": {"ul": {}, "dl5": {}}}
    t0 = time.time()
    for b, i in enumerate(range(0, n, bs)):
        j = min(i + bs, n)
        ul, dl = compute_frames(ds, ch_params, users[i:j], vel[i:j])
        ul_mm[i:j] = ul
        dl5_mm[i:j] = dl
        manifest["crc32"]["ul"][str(b)] = _crc(ul)
        manifest["crc32"]["dl5"][str(b)] = _crc(dl)
        if b % 10 == 0 or j == n:
            eta = (time.time() - t0) / j * (n - j)
            log(f"  batch {b + 1}/{(n + bs - 1) // bs} ({j}/{n}, "
                f"ETA {eta/60:.1f} min)")
    ul_mm.flush(); dl5_mm.flush()
    return manifest


def _contiguous(idxs):
    idxs = np.sort(np.asarray(idxs))
    splits = np.where(np.diff(idxs) > 1)[0] + 1
    for grp in np.split(idxs, splits):
        yield int(grp[0]), int(grp[-1]) + 1


def derive_dl_slices(idxs=None):
    """Create/refresh dataset_1..4 as exact row slices of dataset_5."""
    dl5 = np.load(C.dl_file(5), mmap_mode="r")
    A = C.N_ANT
    # NOTE: list() essential - generator would be exhausted after k=1
    rows = [(0, C.NUM_SAMPLES)] if idxs is None else list(_contiguous(idxs))
    for k in C.DL_HORIZONS[:-1]:
        path = C.dl_file(k)
        path.parent.mkdir(parents=True, exist_ok=True)
        if idxs is None:
            out = np.lib.format.open_memmap(path, "w+", C.DTYPE,
                                            (C.NUM_SAMPLES, k, A, 64))
        else:
            out = np.lib.format.open_memmap(path, "r+")
        for i, j in rows:
            for a in range(i, j, 2000):
                b = min(a + 2000, j)
                out[a:b] = np.asarray(dl5[a:b, :k])
        out.flush()
    log("dataset_1..4 derived from dataset_5")


# ------------------------------------------------------------------- repair
def repair(ds, ch_params, bad, active, round_id):
    rng = np.random.default_rng(C.SEED * 1000 + round_id)
    users = np.load(C.USER_IDX_FILE)
    vel = np.load(C.VELOCITY_FILE)
    used = set(users.tolist())
    pool = np.array([u for u in active if u not in used])
    if len(pool) < len(bad):
        sys.exit(f"not enough reserve users to repair {len(bad)} samples")
    new_users = rng.choice(pool, size=len(bad), replace=False)
    log(f"Repair round {round_id}: regenerating {len(bad)} samples...")
    ul_mm = np.lib.format.open_memmap(C.UL_FILE, "r+")
    dl5_mm = np.lib.format.open_memmap(C.dl_file(5), "r+")
    for a in range(0, len(bad), C.BATCH_SIZE):
        rows = np.array(bad[a:a + C.BATCH_SIZE])
        ul, dl = compute_frames(ds, ch_params, new_users[a:a + C.BATCH_SIZE],
                                vel[rows])
        ul_mm[rows] = ul
        dl5_mm[rows] = dl
        users[rows] = new_users[a:a + C.BATCH_SIZE]
    ul_mm.flush(); dl5_mm.flush()
    np.save(C.USER_IDX_FILE, users)
    derive_dl_slices(np.array(bad))
    _refresh_manifest(ul_mm, dl5_mm)


def _refresh_manifest(ul_mm, dl5_mm):
    man = json.loads(C.MANIFEST_FILE.read_text())
    bs = man["batch_size"]
    for b, i in enumerate(range(0, C.NUM_SAMPLES, bs)):
        j = min(i + bs, C.NUM_SAMPLES)
        man["crc32"]["ul"][str(b)] = _crc(np.asarray(ul_mm[i:j]))
        man["crc32"]["dl5"][str(b)] = _crc(np.asarray(dl5_mm[i:j]))
    C.MANIFEST_FILE.write_text(json.dumps(man))


# --------------------------------------------------------------------- main
def main():
    preflight()
    rng = np.random.default_rng(C.SEED)
    ds = load_scenario()
    ch_params = make_ch_params()
    active = select_users(ds, rng)
    users = active[:C.NUM_SAMPLES]
    speeds, vel = assign_speeds(rng)

    snr_txt = ("clean (no noise)" if C.SNR_DB is None
               else f"SNR {C.SNR_DB} dB on UL and DL")
    log(f"Generating {C.NUM_SAMPLES} samples (10 UL + 5 DL frames, "
        f"{C.N_ANT} ant x 64 sc, {len(C.SPEEDS_KMH)} speeds, {snr_txt})...")
    manifest = generate(ds, ch_params, users, vel)

    C.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(C.SPEED_FILE, speeds)
    np.save(C.VELOCITY_FILE, vel.astype(np.float32))
    np.save(C.USER_IDX_FILE, users.astype(np.int64))
    np.save(C.TIMES_FILE, C.TIMES_S)
    C.MANIFEST_FILE.write_text(json.dumps(manifest))
    _write_metadata()
    derive_dl_slices()

    for round_id in range(C.MAX_REPAIR_ROUNDS + 1):
        log(f"Validation (round {round_id})...")
        report, bad = validation.run_all_checks(skip_crc=not C.CRC_CHECK)
        if report["passed"]:
            log(f"SUCCESS - all 5 datasets are perfect. Report: {C.REPORT_FILE}")
            return
        if not bad:
            sys.exit(f"Validation failed with structural errors. "
                     f"See {C.REPORT_FILE}")
        if round_id == C.MAX_REPAIR_ROUNDS:
            break
        repair(ds, ch_params, report["bad_samples"], active, round_id + 1)
    sys.exit(f"Still failing after {C.MAX_REPAIR_ROUNDS} repair rounds. "
             f"See {C.REPORT_FILE}")


def _write_metadata():
    try:
        import importlib.metadata as im
        dm_ver = im.version("deepmimo")
    except Exception:
        dm_ver = "unknown"
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "scenario": C.SCENARIO_NAME,
        "deepmimo_version": dm_ver,
        "num_samples": C.NUM_SAMPLES,
        "frames": {"ul": C.N_UL_FRAMES, "dl_max": C.N_DL_FRAMES_MAX,
                   "dl_horizons": C.DL_HORIZONS,
                   "frame_duration_s": C.FRAME_DURATION_S,
                   "timestamps_s": C.TIMES_S.tolist()},
        "frame_shape": {"bs_antennas": C.N_ANT, "subcarriers": C.N_SUBCARRIERS},
        "antennas": {"bs_shape": C.BS_ANT_SHAPE, "ue_shape": C.UE_ANT_SHAPE,
                     "spacing_wavelengths": C.ANT_SPACING},
        "ofdm": {"bandwidth_hz": C.BANDWIDTH_HZ, "total_subcarriers": C.TOTAL_SC,
                 "ul_sc": [0, C.N_SUBCARRIERS - 1],
                 "dl_sc": [C.N_SUBCARRIERS, C.TOTAL_SC - 1]},
        "snr_db": C.SNR_DB,
        "noise_applied_to": "ul_and_dl",
        "speeds_kmh": C.SPEEDS_KMH.tolist(),
        "seed": C.SEED,
        "dtype": str(np.dtype(C.DTYPE)),
        "datasets": {f"dataset_{k}": {
            "input": f"ul_history.npy ({C.NUM_SAMPLES}, 10, {C.N_ANT}, 64)",
            "target": f"dataset_{k}/dl_future.npy ({C.NUM_SAMPLES}, {k}, "
                      f"{C.N_ANT}, 64)"}
            for k in C.DL_HORIZONS},
    }
    C.META_FILE.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
