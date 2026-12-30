"""
Generate per-speed TRAIN/VAL/TEST datasets (DeepMIMO v4).

    speed_100, speed_120, ..., speed_360   (14 datasets, ONE fixed speed each)
    Each dataset has its OWN 70/10/20 split (splits.npz) so every speed can
    be trained/validated/tested INDIVIDUALLY and CROSS-tested:
        train speed i model on speed_i train split,
        test it on speed_j (own splits, or the fresh datasets_speed_test/).

    Layout mirrors datasets_fdd but per speed:
        datasets_speed_train/speed_XXX/
            ul_history.npy            (N, 10, 16, 64)  @15 dB SNR
            dataset_5/dl_future.npy   (N, 5, 16, 64)
            labels/  speeds_kmh, velocities_mps, user_indices
            splits.npz                train/val/test row indices (own 70/10/20)
            manifest.json / metadata.json

    Users repeat ACROSS speed datasets (the scenario has only ~85k active
    users; 14 x 30000 = 420k samples requires reuse). Within each dataset
    users are unique. The same location at different speeds is physically
    meaningful (same place, different velocity -> different Doppler), but
    note for cross-speed testing: a test location of speed j may appear in
    speed i's train split. For zero-leakage cross-speed TESTING use the
    fresh datasets_speed_test/ sets (disjoint users). Mixed-speed training
    data already exists = datasets_fdd/.

Run:    python generate_speed_trainsets.py
Smoke:  python generate_speed_trainsets.py --smoke   (200 samples/speed, temp)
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
from generate_speed_testsets import (_chunks, _crc, G_val_corr,
                                     fixed_speed_vel)

# ------------------------------------------------------------------ settings
OUT_ROOT = Path("./datasets_speed_train")
N_PER_SPEED = 30000                # same size as the mixed datasets_fdd
K = 5                              # DL frames only
REPAIR_ROUNDS = 8
RATIOS = (0.70, 0.10, 0.20)

A = C.N_ANT


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROOT / "generation_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sdir(s):
    return OUT_ROOT / f"speed_{s}"


# --------------------------------------------------------------- generation
def generate_one(ds, ch_params, s, users, vel):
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
    (d / "manifest.json").write_text(json.dumps(manifest))


def make_splits(n, s):
    """Own 70/10/20 split for this speed dataset (seeded per speed)."""
    rng = np.random.default_rng(C.SEED * 31 + int(s))
    perm = rng.permutation(n)
    a = int(RATIOS[0] * n)
    b = a + int(RATIOS[1] * n)
    return {"train": perm[:a], "val": perm[a:b], "test": perm[b:]}


# ---------------------------------------------------------------- validation
def validate_one(s, n):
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
    log(f"  speed_{s} validation: {len(bad)} bad samples "
        f"(median power {med:.3e})")
    return bad


def repair_one(ds, ch_params, s, bad, active, rng, round_id):
    d = sdir(s)
    lab = d / "labels"
    users = np.load(lab / "user_indices.npy")
    vel = np.load(lab / "velocities_mps.npy")
    new_users = rng.choice(active, size=len(bad), replace=False)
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
    man = json.loads((d / "manifest.json").read_text())
    bs = man["batch_size"]
    for b, (i, j) in enumerate(_chunks(len(users), bs)):
        man["crc32"]["ul"][str(b)] = _crc(np.asarray(ul_mm[i:j]))
        man["crc32"][f"dl{K}"][str(b)] = _crc(np.asarray(dl_mm[i:j]))
    (d / "manifest.json").write_text(json.dumps(man))
    log(f"  speed_{s}: repaired {len(bad)} samples (round {round_id})")


# -------------------------------------------------------------------- extras
def write_metadata(s, n, speeds):
    a = int(RATIOS[0] * n); b = a + int(RATIOS[1] * n)
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "scenario": C.SCENARIO_NAME,
        "purpose": "per-speed TRAIN/VAL/TEST dataset (fixed speed, own split)",
        "speed_kmh": int(s),
        "num_samples": n,
        "split": {"train": a, "val": b - a, "test": n - b,
                  "ratios": list(RATIOS)},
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
                    help="tiny run: 200 samples/speed into "
                         "datasets_speed_train_smoke")
    ap.add_argument("--out", type=str, default=None,
                    help="output dir (default ./datasets_speed_train); use "
                         "another drive if C: is low on space, e.g. "
                         "--out E:/datasets_speed_train")
    args = ap.parse_args()
    if args.smoke:
        OUT_ROOT = Path("./datasets_speed_train_smoke")
        N_PER_SPEED = 200
        if OUT_ROOT.exists():
            shutil.rmtree(OUT_ROOT)
    elif args.out:
        OUT_ROOT = Path(args.out)

    speeds = C.SPEEDS_KMH
    n_total = len(speeds) * N_PER_SPEED
    log(f"Per-speed TRAIN sets: {len(speeds)} speeds x {N_PER_SPEED} samples "
        f"(own {int(RATIOS[0]*100)}/{int(RATIOS[1]*100)}/"
        f"{int(RATIOS[2]*100)} split each), k={K}, SNR {C.SNR_DB} dB")
    leftovers = [p for p in OUT_ROOT.iterdir() if p.name != "generation_log.txt"] \
        if OUT_ROOT.exists() else []
    if leftovers and not args.smoke:
        sys.exit(f"{OUT_ROOT} already exists - delete it first to regenerate")

    need = n_total * (C.N_UL_FRAMES + K) * A * 64 * 8 * C.DISK_MARGIN
    drive = Path(OUT_ROOT).drive or "."
    free = shutil.disk_usage(drive).free
    if free < need:
        sys.exit(f"not enough disk on {drive or 'current drive'}: "
                 f"need ~{need/1e9:.1f} GB, have {free/1e9:.1f} GB")

    ds = G.load_scenario()
    ch_params = G.make_ch_params()
    active = np.asarray(ds.get_idxs("active"))
    active = active[np.asarray(ds.num_paths)[active] >= C.MIN_PATHS]
    if len(active) < N_PER_SPEED + 1000:
        sys.exit(f"only {len(active)} active users, need {N_PER_SPEED}")
    rng = np.random.default_rng(C.SEED + 100360)
    log(f"Active users: {len(active)} | NOTE: users repeat across the 14 "
        f"speed datasets ({len(speeds)} x {N_PER_SPEED} = "
        f"{len(speeds) * N_PER_SPEED} samples)")

    for si, s in enumerate(speeds):
        # unique users WITHIN this dataset; reuse ACROSS datasets is allowed
        users = rng.choice(active, size=N_PER_SPEED, replace=False)
        vel = fixed_speed_vel(rng, int(s), N_PER_SPEED)
        lab = sdir(s) / "labels"
        lab.mkdir(parents=True, exist_ok=True)
        speeds_lab = np.full(N_PER_SPEED, s, dtype=np.int32)
        np.save(lab / "speeds_kmh.npy", speeds_lab)
        np.save(lab / "velocities_mps.npy", vel.astype(np.float32))
        np.save(lab / "user_indices.npy", users.astype(np.int64))
        splits = make_splits(N_PER_SPEED, int(s))
        np.savez(sdir(s) / "splits.npz", **splits)
        log(f"=== [{si + 1}/{len(speeds)}] generating speed_{s} "
            f"({N_PER_SPEED} samples, split "
            f"{len(splits['train'])}/{len(splits['val'])}/"
            f"{len(splits['test'])}) ===")
        generate_one(ds, ch_params, int(s), users, vel)
        rng_r = np.random.default_rng(C.SEED + 555 + int(s))
        for round_id in range(REPAIR_ROUNDS + 1):
            bad = validate_one(int(s), N_PER_SPEED)
            if not bad:
                break
            if round_id == REPAIR_ROUNDS:
                sys.exit(f"speed_{s}: still bad after {REPAIR_ROUNDS} rounds")
            repair_one(ds, ch_params, int(s), bad, active, rng_r, round_id + 1)
        write_metadata(int(s), N_PER_SPEED, speeds_lab)
        log(f"speed_{s}: DONE")

    (OUT_ROOT / "labels").mkdir(exist_ok=True)
    np.save(OUT_ROOT / "labels" / "timestamps_s.npy", C.TIMES_S)
    summary = {"root": str(OUT_ROOT), "samples_per_speed": N_PER_SPEED,
               "k": K, "snr_db": C.SNR_DB,
               "split_ratios": list(RATIOS),
               "user_reuse_across_speeds": True,
               "note": "users unique within each dataset, repeat across "
                       "speeds (scenario user limit); fresh zero-leakage "
                       "per-speed tests = datasets_speed_test/; "
                       "mixed-speed training = datasets_fdd/",
               "speeds_kmh": [int(s) for s in speeds], "seed": C.SEED}
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"SUCCESS - {len(speeds)} per-speed train datasets in {OUT_ROOT}")


if __name__ == "__main__":
    main()
