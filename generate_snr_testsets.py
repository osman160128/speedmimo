"""
Generate per-SNR TEST datasets (DeepMIMO v4).

    snr_0, snr_5, snr_20, snr_25, snr_30, snr_35, snr_40   (7 datasets)
    (SNR = 15 dB already exists as the main datasets_fdd/)

    Each dataset:
        ul_history.npy            (N, 10, 16, 64)  AWGN at THAT snr
        dataset_5/dl_future.npy   (N, 5, 16, 64)   k = 5 DL frames only
        labels/  speeds_kmh, velocities_mps, user_indices (+ shared timestamps)
        manifest.json / metadata.json

    Mixed balanced speeds 100..360 km/h (same distribution as training),
    ONLY the noise level differs -> tests model robustness vs SNR.
    Users are disjoint across all 7 datasets. Purpose: TESTING only.

Run:    python generate_snr_testsets.py
Smoke:  python generate_snr_testsets.py --smoke   (200 samples/snr, temp dir)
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
from generate_speed_testsets import _chunks, _crc, G_val_corr

# ------------------------------------------------------------------ settings
OUT_ROOT = Path("./datasets_snr_test")
N_PER_SNR = 6000                   # 20% test-size samples per SNR dataset
K = 5                              # DL frames only
REPAIR_ROUNDS = 8
SNRS_DB = [0, 5, 20, 25, 30, 35, 40]        # 15 dB = datasets_fdd (skip)

A = C.N_ANT


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROOT / "generation_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def ddir(snr):
    return OUT_ROOT / f"snr_{snr}db"


# --------------------------------------------------------------- generation
def mixed_speeds_vel(rng, n):
    """Balanced mixed speeds 100..360 (like training) + random headings."""
    speeds = np.tile(C.SPEEDS_KMH, n // len(C.SPEEDS_KMH) + 1)[:n]
    rng.shuffle(speeds)
    heading = rng.uniform(0, 2 * np.pi, n)
    v = speeds * C.KMH_TO_MS
    vel = np.stack([v * np.cos(heading), v * np.sin(heading),
                    np.zeros_like(v)], axis=1)
    return speeds.astype(np.int32), vel


def compute_frames_snr(ds, ch_params, user_ids, vel, snr_db):
    """Same as G.compute_frames but with an explicit SNR (both UL and DL)."""
    sub = ds.trim(idxs=np.asarray(user_ids))
    sub.rx_vel = vel
    chs = sub.compute_channels(ch_params, times=C.TIMES_S)
    h = np.asarray(chs)[:, 0]                     # (B, A, 128 sc, 15 t)
    h = np.moveaxis(h, -1, 1)                     # (B, 15 t, A, 128 sc)
    ul = h[:, :C.N_UL_FRAMES][:, :, :, C.UL_SC_IDX]
    dl = h[:, C.N_UL_FRAMES:][:, :, :, C.DL_SC_IDX]
    return G.add_awgn(ul, snr_db), G.add_awgn(dl, snr_db)


def generate_one(ds, ch_params, snr, users, vel):
    d = ddir(snr)
    lab = d / "labels"
    lab.mkdir(parents=True, exist_ok=True)
    (d / f"dataset_{K}").mkdir(parents=True, exist_ok=True)
    n = len(users)
    ul_mm = np.lib.format.open_memmap(d / "ul_history.npy", "w+", C.DTYPE,
                                      (n, C.N_UL_FRAMES, A, 64))
    dl_mm = np.lib.format.open_memmap(d / f"dataset_{K}" / "dl_future.npy",
                                      "w+", C.DTYPE, (n, K, A, 64))
    manifest = {"snr_db": int(snr), "batch_size": C.BATCH_SIZE,
                "crc32": {"ul": {}, f"dl{K}": {}}}
    t0 = time.time()
    for b, (i, j) in enumerate(_chunks(n, C.BATCH_SIZE)):
        ul, dl = compute_frames_snr(ds, ch_params, users[i:j], vel[i:j], snr)
        ul_mm[i:j] = ul
        dl_mm[i:j] = dl
        manifest["crc32"]["ul"][str(b)] = _crc(ul)
        manifest["crc32"][f"dl{K}"][str(b)] = _crc(dl)
        if b % 10 == 0 or j == n:
            eta = (time.time() - t0) / j * (n - j)
            log(f"  snr_{snr}db: batch {b + 1} ({j}/{n}, ETA {eta/60:.1f} min)")
    ul_mm.flush(); dl_mm.flush()
    (d / "manifest.json").write_text(json.dumps(manifest))
    return ul_mm, dl_mm


# ---------------------------------------------------------------- validation
def validate_one(snr, n):
    """Same checks as the speed testsets, on ddir(snr)."""
    d = ddir(snr)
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
    for i, j in _chunks(n, 2000):
        cu = G_val_corr(np.asarray(ul[i:j, -1]), np.asarray(dl[i:j, 0]))
        cd = G_val_corr(np.asarray(dl[i:j, 0]), np.asarray(dl[i:j, -1]))
        frozen = np.where((cu > C.FROZEN_CORR_TH) | (cd > C.FROZEN_CORR_TH))[0]
        bad.update((i + frozen).tolist())
    rng = np.random.default_rng(0)
    idx = rng.choice(n, min(C.N_SPOT_CHECK, n), replace=False)
    identical = [int(i) for i in idx
                 if np.array_equal(np.asarray(ul[i, -1]), np.asarray(dl[i, 0]))]
    bad.update(identical)
    man = json.loads((d / "manifest.json").read_text())
    bs = man["batch_size"]
    for name, arr in (("ul", ul), (f"dl{K}", dl)):
        for b, (i, j) in enumerate(_chunks(n, bs)):
            if _crc(np.asarray(arr[i:j])) != man["crc32"][name].get(str(b)):
                bad.update(range(i, j))
    log(f"  snr_{snr}db validation: {len(bad)} bad samples "
        f"(median power {med:.3e})")
    return bad


def repair_one(ds, ch_params, snr, bad, pool, round_id):
    """Regenerate bad rows with fresh reserve users (same speeds/headings)."""
    d = ddir(snr)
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
        ul, dl = compute_frames_snr(ds, ch_params,
                                    new_users[a:a + C.BATCH_SIZE],
                                    vel[r], snr)
        ul_mm[r] = ul
        dl_mm[r] = dl
        users[r] = new_users[a:a + C.BATCH_SIZE]
    ul_mm.flush(); dl_mm.flush()
    np.save(lab / "user_indices.npy", users)
    man = json.loads((d / "manifest.json").read_text())
    bs = man["batch_size"]
    for b, (i, j) in enumerate(_chunks(len(users), bs)):
        man["crc32"]["ul"][str(b)] = _crc(np.asarray(ul_mm[i:j]))
        man["crc32"][f"dl{K}"][str(b)] = _crc(np.asarray(dl_mm[i:j]))
    (d / "manifest.json").write_text(json.dumps(man))
    log(f"  snr_{snr}db: repaired {len(bad)} samples (round {round_id})")
    return pool


# -------------------------------------------------------------------- extras
def write_metadata(snr, n, speeds):
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "scenario": C.SCENARIO_NAME,
        "purpose": "per-SNR TEST dataset (fixed SNR, mixed balanced speeds)",
        "snr_db": int(snr),
        "num_samples": n,
        "frames": {"ul": C.N_UL_FRAMES, "dl": K,
                   "frame_duration_s": C.FRAME_DURATION_S,
                   "timestamps_s": C.TIMES_S.tolist()},
        "frame_shape": {"bs_antennas": A, "subcarriers": C.N_SUBCARRIERS},
        "snr_db_applied": int(snr),
        "noise_applied_to": "ul_and_dl",
        "speeds_kmh": C.SPEEDS_KMH.tolist(),
        "speed_counts": {int(s): int((speeds == s).sum())
                         for s in C.SPEEDS_KMH},
        "seed": C.SEED,
        "dtype": str(np.dtype(C.DTYPE)),
        "input": f"ul_history.npy ({n}, {C.N_UL_FRAMES}, {A}, 64)",
        "target": f"dataset_{K}/dl_future.npy ({n}, {K}, {A}, 64)",
    }
    (ddir(snr) / "metadata.json").write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------------- main
def main():
    global OUT_ROOT, N_PER_SNR
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run: 200 samples/snr into datasets_snr_test_smoke")
    args = ap.parse_args()
    if args.smoke:
        OUT_ROOT = Path("./datasets_snr_test_smoke")
        N_PER_SNR = 200
        if OUT_ROOT.exists():
            shutil.rmtree(OUT_ROOT)

    n_total = len(SNRS_DB) * N_PER_SNR
    log(f"Per-SNR TEST sets: {len(SNRS_DB)} SNRs {SNRS_DB} x {N_PER_SNR} "
        f"samples, k={K} DL frames, mixed speeds")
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
    rng = np.random.default_rng(C.SEED + 515)
    rng.shuffle(active)
    pool = active[n_total:].copy()           # reserve for repairs
    log(f"Active users: {len(active)} (using {n_total}, reserve {len(pool)})")

    for si, snr in enumerate(SNRS_DB):
        i0, i1 = si * N_PER_SNR, (si + 1) * N_PER_SNR
        users = active[i0:i1]
        speeds, vel = mixed_speeds_vel(rng, N_PER_SNR)
        lab = ddir(snr) / "labels"
        lab.mkdir(parents=True, exist_ok=True)
        np.save(lab / "speeds_kmh.npy", speeds)
        np.save(lab / "velocities_mps.npy", vel.astype(np.float32))
        np.save(lab / "user_indices.npy", users.astype(np.int64))
        log(f"=== [{si + 1}/{len(SNRS_DB)}] generating snr_{snr}db "
            f"({N_PER_SNR} samples) ===")
        generate_one(ds, ch_params, snr, users, vel)
        for round_id in range(REPAIR_ROUNDS + 1):
            bad = validate_one(snr, N_PER_SNR)
            if not bad:
                break
            if round_id == REPAIR_ROUNDS:
                sys.exit(f"snr_{snr}db: still bad after {REPAIR_ROUNDS} rounds")
            pool = repair_one(ds, ch_params, snr, bad, pool, round_id + 1)
        write_metadata(snr, N_PER_SNR, speeds)
        log(f"snr_{snr}db: DONE")

    (OUT_ROOT / "labels").mkdir(exist_ok=True)
    np.save(OUT_ROOT / "labels" / "timestamps_s.npy", C.TIMES_S)
    summary = {"root": str(OUT_ROOT), "samples_per_snr": N_PER_SNR,
               "k": K, "snrs_db": SNRS_DB, "note": "SNR 15 dB = datasets_fdd/",
               "speeds_kmh": C.SPEEDS_KMH.tolist(), "seed": C.SEED}
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"SUCCESS - {len(SNRS_DB)} per-SNR test datasets in {OUT_ROOT}")


if __name__ == "__main__":
    main()
