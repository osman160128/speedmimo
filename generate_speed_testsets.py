"""
Generate per-speed TEST datasets (DeepMIMO v4).

    speed_100, speed_120, ..., speed_360   (14 datasets, ONE fixed speed each)
    Each dataset:
        ul_history.npy            (N, 10, 16, 64)  @SNR_DB (shared style)
        dataset_5/dl_future.npy   (N, 5, 16, 64)   k = 5 DL frames only
        labels/  speeds_kmh, velocities_mps, user_indices (+ shared timestamps)
        manifest.json / metadata.json

    All samples in a dataset move at the SAME speed (random heading only).
    Users are disjoint across all 14 datasets and against nothing else.
    Purpose: TESTING the trained models per speed (no training here).

Run:    python generate_speed_testsets.py
Smoke:  python generate_speed_testsets.py --smoke   (200 samples/speed, temp dir)
"""
import argparse
import json
import shutil
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np

import config as C
import generate_datasets as G

# ------------------------------------------------------------------ settings
OUT_ROOT = Path("./datasets_speed_test")
N_PER_SPEED = 6000                 # samples per speed dataset (test-only)
K = 5                              # DL frames only
REPAIR_ROUNDS = 8

A = C.N_ANT


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROOT / "generation_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sdir(s):
    return OUT_ROOT / f"speed_{s}"


def _crc(arr):
    return zlib.crc32(np.ascontiguousarray(arr).tobytes())


def _chunks(n, step):
    for i in range(0, n, step):
        yield i, min(i + step, n)


# --------------------------------------------------------------- generation
def fixed_speed_vel(rng, speed_kmh, n):
    """Same speed for all n samples, random headings."""
    heading = rng.uniform(0, 2 * np.pi, n)
    v = np.full(n, speed_kmh * C.KMH_TO_MS)
    return np.stack([v * np.cos(heading), v * np.sin(heading),
                     np.zeros_like(v)], axis=1)


def generate_one(ds, ch_params, s, users, vel):
    """Write one speed dataset (ul + dl5 + labels + manifest)."""
    d = sdir(s)
    lab = d / "labels"
    lab.mkdir(parents=True, exist_ok=True)
    (d / f"dataset_{K}").mkdir(parents=True, exist_ok=True)
    n = len(users)
    ul_mm = np.lib.format.open_memmap(d / "ul_history.npy", "w+", C.DTYPE,
                                      (n, C.N_UL_FRAMES, A, 64))
    dl_mm = np.lib.format.open_memmap(d / f"dataset_{K}" / "dl_future.npy",
                                      "w+", C.DTYPE, (n, K, A, 64))
    manifest = {"speed_kmh": int(s), "batch_size": C.BATCH_SIZE,
                "crc32": {"ul": {}, f"dl{K}": {}}}
    t0 = time.time()
    for b, (i, j) in enumerate(_chunks(n, C.BATCH_SIZE)):
        ul, dl = G.compute_frames(ds, ch_params, users[i:j], vel[i:j])
        ul_mm[i:j] = ul
        dl_mm[i:j] = dl
        manifest["crc32"]["ul"][str(b)] = _crc(ul)
        manifest["crc32"][f"dl{K}"][str(b)] = _crc(dl)
        if b % 10 == 0 or j == n:
            eta = (time.time() - t0) / j * (n - j)
            log(f"  speed_{s}: batch {b + 1} ({j}/{n}, ETA {eta/60:.1f} min)")
    ul_mm.flush(); dl_mm.flush()
    np.save(lab / "speeds_kmh.npy", np.full(n, s, dtype=np.int32))
    np.save(lab / "velocities_mps.npy", vel.astype(np.float32))
    np.save(lab / "user_indices.npy", users.astype(np.int64))
    (d / "manifest.json").write_text(json.dumps(manifest))
    return ul_mm, dl_mm


# ---------------------------------------------------------------- validation
def G_val_corr(a, b):
    av = a.reshape(a.shape[0], -1).astype(np.complex128)
    bv = b.reshape(b.shape[0], -1).astype(np.complex128)
    num = np.abs(np.einsum("ij,ij->i", av, np.conj(bv)))
    den = np.linalg.norm(av, axis=1) * np.linalg.norm(bv, axis=1) + 1e-12
    return num / den


def validate_one(s, n):
    """Lightweight checks per speed dataset -> set of bad row indices."""
    d = sdir(s)
    bad = set()
    ul = np.load(d / "ul_history.npy", mmap_mode="r")
    dl = np.load(d / f"dataset_{K}" / "dl_future.npy", mmap_mode="r")
    power = np.zeros(n)
    for i, j in _chunks(n, C.BATCH_SIZE):
        u = np.asarray(ul[i:j]); dlj = np.asarray(dl[i:j])
        if not (np.isfinite(u).all() and np.isfinite(dlj).all()):
            ru = ~np.isfinite(u).reshape(j - i, -1).all(axis=1)
            rd = ~np.isfinite(dlj).reshape(j - i, -1).all(axis=1)
            bad.update(np.arange(i, j)[ru | rd].tolist())
        power[i:j] = (np.abs(u) ** 2).mean(axis=(1, 2, 3))
        fpu = (np.abs(u) ** 2).mean(axis=(2, 3))
        fpd = (np.abs(dlj) ** 2).mean(axis=(2, 3))
        rows = np.where((fpu <= 0).any(1) | (fpd <= 0).any(1))[0]
        bad.update((i + rows).tolist())
    med = float(np.median(power[power > 0])) if (power > 0).any() else 0.0
    lo = med * 10 ** (-C.POWER_OUTLIER_DB / 10)
    hi = med * 10 ** (C.POWER_OUTLIER_DB / 10)
    bad.update(np.where((power < lo) | (power > hi))[0].tolist())
    # frozen frames (Doppler missing)?
    for i, j in _chunks(n, 2000):
        cu = G_val_corr(np.asarray(ul[i:j, -1]), np.asarray(dl[i:j, 0]))
        cd = G_val_corr(np.asarray(dl[i:j, 0]), np.asarray(dl[i:j, -1]))
        frozen = np.where((cu > C.FROZEN_CORR_TH) | (cd > C.FROZEN_CORR_TH))[0]
        bad.update((i + frozen).tolist())
    # UL band must differ from DL band (spot check)
    rng = np.random.default_rng(0)
    idx = rng.choice(n, min(C.N_SPOT_CHECK, n), replace=False)
    identical = [int(i) for i in idx
                 if np.array_equal(np.asarray(ul[i, -1]), np.asarray(dl[i, 0]))]
    bad.update(identical)
    # CRC vs manifest
    man = json.loads((d / "manifest.json").read_text())
    bs = man["batch_size"]
    for name, arr in (("ul", ul), (f"dl{K}", dl)):
        for b, (i, j) in enumerate(_chunks(n, bs)):
            if _crc(np.asarray(arr[i:j])) != man["crc32"][name].get(str(b)):
                bad.update(range(i, j))
    log(f"  speed_{s} validation: {len(bad)} bad samples "
        f"(median power {med:.3e})")
    return bad


def repair_one(ds, ch_params, s, bad, pool, round_id):
    """Regenerate bad rows with fresh reserve users (same speeds/headings).
    Returns the remaining reserve pool."""
    d = sdir(s)
    lab = d / "labels"
    users = np.load(lab / "user_indices.npy")
    vel = np.load(lab / "velocities_mps.npy")
    new_users = pool[:len(bad)]
    pool = pool[len(bad):]
    ul_mm = np.lib.format.open_memmap(d / "ul_history.npy", "r+")
    dl_mm = np.lib.format.open_memmap(d / f"dataset_{K}" / "dl_future.npy", "r+")
    rows = np.array(sorted(bad))
    for a in range(0, len(rows), C.BATCH_SIZE):
        r = rows[a:a + C.BATCH_SIZE]
        ul, dl = G.compute_frames(ds, ch_params, new_users[a:a + C.BATCH_SIZE],
                                  vel[r])
        ul_mm[r] = ul
        dl_mm[r] = dl
        users[r] = new_users[a:a + C.BATCH_SIZE]
    ul_mm.flush(); dl_mm.flush()
    np.save(lab / "user_indices.npy", users)
    # refresh manifest CRC for this dataset
    man = json.loads((d / "manifest.json").read_text())
    bs = man["batch_size"]
    for b, (i, j) in enumerate(_chunks(len(users), bs)):
        man["crc32"]["ul"][str(b)] = _crc(np.asarray(ul_mm[i:j]))
        man["crc32"][f"dl{K}"][str(b)] = _crc(np.asarray(dl_mm[i:j]))
    (d / "manifest.json").write_text(json.dumps(man))
    log(f"  speed_{s}: repaired {len(bad)} samples (round {round_id})")
    return pool


# -------------------------------------------------------------------- extras
def write_metadata(s, n):
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "scenario": C.SCENARIO_NAME,
        "purpose": "per-speed TEST dataset (fixed speed, random heading)",
        "speed_kmh": int(s),
        "num_samples": n,
        "frames": {"ul": C.N_UL_FRAMES, "dl": K,
                   "frame_duration_s": C.FRAME_DURATION_S,
                   "timestamps_s": C.TIMES_S.tolist()},
        "frame_shape": {"bs_antennas": A, "subcarriers": C.N_SUBCARRIERS},
        "snr_db": C.SNR_DB,
        "noise_applied_to": "ul_and_dl",
        "seed": C.SEED,
        "dtype": str(np.dtype(C.DTYPE)),
        "input": f"ul_history.npy ({n}, {C.N_UL_FRAMES}, {A}, 64)",
        "target": f"dataset_{K}/dl_future.npy ({n}, {K}, {A}, 64)",
    }
    (sdir(s) / "metadata.json").write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------------- main
def main():
    global OUT_ROOT, N_PER_SPEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run: 200 samples/speed into datasets_speed_test_smoke")
    args = ap.parse_args()
    if args.smoke:
        OUT_ROOT = Path("./datasets_speed_test_smoke")
        N_PER_SPEED = 200
        if OUT_ROOT.exists():
            shutil.rmtree(OUT_ROOT)

    speeds = C.SPEEDS_KMH                    # 100..360 step 20 (14 values)
    n_total = len(speeds) * N_PER_SPEED
    log(f"Per-speed TEST sets: {len(speeds)} speeds x {N_PER_SPEED} samples, "
        f"k={K} DL frames, SNR {C.SNR_DB} dB")
    leftovers = [p for p in OUT_ROOT.iterdir() if p.name != "generation_log.txt"] \
        if OUT_ROOT.exists() else []
    if leftovers and not args.smoke:
        sys.exit(f"{OUT_ROOT} already exists - delete it first to regenerate")

    ds = G.load_scenario()
    ch_params = G.make_ch_params()
    active = np.asarray(ds.get_idxs("active"))
    active = active[np.asarray(ds.num_paths)[active] >= C.MIN_PATHS]
    if len(active) < n_total + 1000:
        sys.exit(f"only {len(active)} active users, need {n_total}")
    rng = np.random.default_rng(C.SEED + 360)
    rng.shuffle(active)
    pool = active[n_total:].copy()           # reserve for repairs
    log(f"Active users: {len(active)} (using {n_total}, reserve {len(pool)})")

    for si, s in enumerate(speeds):
        i0, i1 = si * N_PER_SPEED, (si + 1) * N_PER_SPEED
        users = active[i0:i1]
        vel = fixed_speed_vel(rng, int(s), N_PER_SPEED)
        log(f"=== [{si + 1}/{len(speeds)}] generating speed_{s} "
            f"({N_PER_SPEED} samples) ===")
        generate_one(ds, ch_params, int(s), users, vel)
        for round_id in range(REPAIR_ROUNDS + 1):
            bad = validate_one(int(s), N_PER_SPEED)
            if not bad:
                break
            if round_id == REPAIR_ROUNDS:
                sys.exit(f"speed_{s}: still bad after {REPAIR_ROUNDS} rounds")
            pool = repair_one(ds, ch_params, int(s), bad, pool,
                                round_id + 1)
        write_metadata(int(s), N_PER_SPEED)
        log(f"speed_{s}: DONE")

    (OUT_ROOT / "labels").mkdir(exist_ok=True)
    np.save(OUT_ROOT / "labels" / "timestamps_s.npy", C.TIMES_S)
    summary = {"root": str(OUT_ROOT), "samples_per_speed": N_PER_SPEED,
               "k": K, "snr_db": C.SNR_DB,
               "speeds_kmh": [int(s) for s in speeds], "seed": C.SEED}
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"SUCCESS - {len(speeds)} per-speed test datasets in {OUT_ROOT}")


if __name__ == "__main__":
    main()
