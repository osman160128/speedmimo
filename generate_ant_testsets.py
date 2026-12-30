"""
Generate per-antenna-count TEST datasets (DeepMIMO v4).

    ant_4, ant_8, ant_32, ant_64, ant_128        (5 datasets, 1xN ULA)
    (1x16 already exists = the main datasets_fdd/)

    ONLY the BS ULA length changes (N = 4..128, lambda/2 spacing); everything
    else matches training: 0.5 MHz UL/DL separation, 15 dB SNR on both links,
    mixed balanced speeds 100..360 km/h, 10 UL + 5 DL frames.

    Each dataset:
        ul_history.npy            (N_s, 10, N, 64)   @15 dB SNR
        dataset_5/dl_future.npy   (N_s, 5, N, 64)    k = 5 DL frames only
        labels/  speeds_kmh, velocities_mps, user_indices (+ shared timestamps)
        manifest.json / metadata.json

    Users are disjoint across all 5 datasets. Purpose: TESTING only.

Run:    python generate_ant_testsets.py
Smoke:  python generate_ant_testsets.py --smoke   (200 samples/ant, temp dir)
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
OUT_ROOT = Path("./datasets_ant_test")
N_PER_ANT = 6000                   # 20% test-size samples per dataset
K = 5                              # DL frames only
REPAIR_ROUNDS = 8
ANTS = [4, 8, 32, 64, 128]                   # 16 = datasets_fdd (skip)


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROOT / "generation_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def ddir(n):
    return OUT_ROOT / f"ant_{n}"


def ant_batch(n):
    """Smaller batches for big arrays (B x N x 128 x 15 complex64)."""
    return max(32, int(C.BATCH_SIZE * 16 / n))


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


def make_ch_params(n):
    """Channel params for a 1xN ULA (spacing 0.5 wavelength)."""
    import deepmimo as dm
    p = dm.ChannelParameters()
    p.bs_antenna.shape = [n, 1]
    p.bs_antenna.spacing = C.ANT_SPACING
    p.ue_antenna.shape = C.UE_ANT_SHAPE
    p.ue_antenna.spacing = C.ANT_SPACING
    p.ofdm.subcarriers = C.TOTAL_SC
    p.ofdm.selected_subcarriers = np.arange(C.TOTAL_SC)
    p.ofdm.bandwidth = C.BANDWIDTH_HZ
    p.freq_domain = True
    p.doppler = True
    return p


def compute_frames_ant(ds, ch_params, user_ids, vel, n):
    """(B,10,N,64) UL + (B,5,N,64) DL, AWGN 15 dB on both."""
    sub = ds.trim(idxs=np.asarray(user_ids))
    sub.rx_vel = vel
    chs = sub.compute_channels(ch_params, times=C.TIMES_S)
    h = np.asarray(chs)[:, 0]                     # (B, N, 128 sc, 15 t)
    h = np.moveaxis(h, -1, 1)                     # (B, 15 t, N, 128 sc)
    ul = h[:, :C.N_UL_FRAMES][:, :, :, C.UL_SC_IDX]
    dl = h[:, C.N_UL_FRAMES:][:, :, :, C.DL_SC_IDX]
    return G.add_awgn(ul), G.add_awgn(dl)


def generate_one(ds, n, users, vel):
    d = ddir(n)
    lab = d / "labels"
    lab.mkdir(parents=True, exist_ok=True)
    (d / f"dataset_{K}").mkdir(parents=True, exist_ok=True)
    ns = len(users)
    bs = ant_batch(n)
    ch_params = make_ch_params(n)
    ul_mm = np.lib.format.open_memmap(d / "ul_history.npy", "w+", C.DTYPE,
                                      (ns, C.N_UL_FRAMES, n, 64))
    dl_mm = np.lib.format.open_memmap(d / f"dataset_{K}" / "dl_future.npy",
                                      "w+", C.DTYPE, (ns, K, n, 64))
    manifest = {"bs_antennas": n, "batch_size": bs,
                "crc32": {"ul": {}, f"dl{K}": {}}}
    t0 = time.time()
    for b, (i, j) in enumerate(_chunks(ns, bs)):
        ul, dl = compute_frames_ant(ds, ch_params, users[i:j], vel[i:j], n)
        ul_mm[i:j] = ul
        dl_mm[i:j] = dl
        manifest["crc32"]["ul"][str(b)] = _crc(ul)
        manifest["crc32"][f"dl{K}"][str(b)] = _crc(dl)
        if b % 10 == 0 or j == ns:
            eta = (time.time() - t0) / j * (ns - j)
            log(f"  ant_{n}: batch {b + 1} ({j}/{ns}, ETA {eta/60:.1f} min)")
    ul_mm.flush(); dl_mm.flush()
    (d / "manifest.json").write_text(json.dumps(manifest))


# ---------------------------------------------------------------- validation
def validate_one(n, ns):
    d = ddir(n)
    bad = set()
    ul = np.load(d / "ul_history.npy", mmap_mode="r")
    dl = np.load(d / f"dataset_{K}" / "dl_future.npy", mmap_mode="r")
    power = np.zeros(ns)
    for i, j in _chunks(ns, C.BATCH_SIZE):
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
    for i, j in _chunks(ns, 2000):
        cu = G_val_corr(np.asarray(ul[i:j, -1]), np.asarray(dl[i:j, 0]))
        cd = G_val_corr(np.asarray(dl[i:j, 0]), np.asarray(dl[i:j, -1]))
        frozen = np.where((cu > C.FROZEN_CORR_TH) | (cd > C.FROZEN_CORR_TH))[0]
        bad.update((i + frozen).tolist())
    rng = np.random.default_rng(0)
    idx = rng.choice(ns, min(C.N_SPOT_CHECK, ns), replace=False)
    identical = [int(i) for i in idx
                 if np.array_equal(np.asarray(ul[i, -1]), np.asarray(dl[i, 0]))]
    bad.update(identical)
    man = json.loads((d / "manifest.json").read_text())
    bs = man["batch_size"]
    for name, arr in (("ul", ul), (f"dl{K}", dl)):
        for b, (i, j) in enumerate(_chunks(ns, bs)):
            if _crc(np.asarray(arr[i:j])) != man["crc32"][name].get(str(b)):
                bad.update(range(i, j))
    log(f"  ant_{n} validation: {len(bad)} bad samples "
        f"(median power {med:.3e})")
    return bad


def repair_one(ds, n, bad, pool, round_id):
    """Regenerate bad rows with fresh reserve users (same speeds/headings)."""
    d = ddir(n)
    lab = d / "labels"
    users = np.load(lab / "user_indices.npy")
    vel = np.load(lab / "velocities_mps.npy")
    new_users = pool[:len(bad)]
    pool = pool[len(bad):]
    ch_params = make_ch_params(n)
    bs = ant_batch(n)
    ul_mm = np.lib.format.open_memmap(d / "ul_history.npy", "r+")
    dl_mm = np.lib.format.open_memmap(d / f"dataset_{K}" / "dl_future.npy", "r+")
    rows = np.array(sorted(bad))
    for a in range(0, len(rows), bs):
        r = rows[a:a + bs]
        ul, dl = compute_frames_ant(ds, ch_params,
                                    new_users[a:a + bs], vel[r], n)
        ul_mm[r] = ul
        dl_mm[r] = dl
        users[r] = new_users[a:a + bs]
    ul_mm.flush(); dl_mm.flush()
    np.save(lab / "user_indices.npy", users)
    man = json.loads((d / "manifest.json").read_text())
    for b, (i, j) in enumerate(_chunks(len(users), bs)):
        man["crc32"]["ul"][str(b)] = _crc(np.asarray(ul_mm[i:j]))
        man["crc32"][f"dl{K}"][str(b)] = _crc(np.asarray(dl_mm[i:j]))
    (d / "manifest.json").write_text(json.dumps(man))
    log(f"  ant_{n}: repaired {len(bad)} samples (round {round_id})")
    return pool


# -------------------------------------------------------------------- extras
def write_metadata(n, ns, speeds):
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "scenario": C.SCENARIO_NAME,
        "purpose": "per-antenna-count TEST dataset (1xN ULA)",
        "bs_ant_shape": [n, 1],
        "bs_antennas": n,
        "ant_spacing_wavelengths": C.ANT_SPACING,
        "num_samples": ns,
        "frames": {"ul": C.N_UL_FRAMES, "dl": K,
                   "frame_duration_s": C.FRAME_DURATION_S,
                   "timestamps_s": C.TIMES_S.tolist()},
        "frame_shape": {"bs_antennas": n, "subcarriers": C.N_SUBCARRIERS},
        "snr_db": C.SNR_DB,
        "noise_applied_to": "ul_and_dl",
        "speeds_kmh": C.SPEEDS_KMH.tolist(),
        "speed_counts": {int(s): int((speeds == s).sum())
                         for s in C.SPEEDS_KMH},
        "seed": C.SEED,
        "dtype": str(np.dtype(C.DTYPE)),
        "input": f"ul_history.npy ({ns}, {C.N_UL_FRAMES}, {n}, 64)",
        "target": f"dataset_{K}/dl_future.npy ({ns}, {K}, {n}, 64)",
    }
    (ddir(n) / "metadata.json").write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------------- main
def main():
    global OUT_ROOT, N_PER_ANT
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run: 200 samples/ant into datasets_ant_test_smoke")
    args = ap.parse_args()
    if args.smoke:
        OUT_ROOT = Path("./datasets_ant_test_smoke")
        N_PER_ANT = 200
        if OUT_ROOT.exists():
            shutil.rmtree(OUT_ROOT)

    n_total = len(ANTS) * N_PER_ANT
    log(f"Per-antenna TEST sets: {len(ANTS)} configs {ANTS} x {N_PER_ANT} "
        f"samples, k={K} DL frames, 15 dB SNR, mixed speeds")
    leftovers = [p for p in OUT_ROOT.iterdir() if p.name != "generation_log.txt"] \
        if OUT_ROOT.exists() else []
    if leftovers and not args.smoke:
        sys.exit(f"{OUT_ROOT} already exists - delete it first to regenerate")

    ds = G.load_scenario()
    active = np.asarray(ds.get_idxs("active"))
    active = active[np.asarray(ds.num_paths)[active] >= C.MIN_PATHS]
    if len(active) < n_total + 1000:
        sys.exit(f"only {len(active)} active users, need {n_total}")
    rng = np.random.default_rng(C.SEED + 16128)
    rng.shuffle(active)
    pool = active[n_total:].copy()           # reserve for repairs
    log(f"Active users: {len(active)} (using {n_total}, reserve {len(pool)})")

    for ai, n in enumerate(ANTS):
        i0, i1 = ai * N_PER_ANT, (ai + 1) * N_PER_ANT
        users = active[i0:i1]
        speeds, vel = mixed_speeds_vel(rng, N_PER_ANT)
        lab = ddir(n) / "labels"
        lab.mkdir(parents=True, exist_ok=True)
        np.save(lab / "speeds_kmh.npy", speeds)
        np.save(lab / "velocities_mps.npy", vel.astype(np.float32))
        np.save(lab / "user_indices.npy", users.astype(np.int64))
        log(f"=== [{ai + 1}/{len(ANTS)}] generating ant_{n} "
            f"({N_PER_ANT} samples) ===")
        generate_one(ds, n, users, vel)
        for round_id in range(REPAIR_ROUNDS + 1):
            bad = validate_one(n, N_PER_ANT)
            if not bad:
                break
            if round_id == REPAIR_ROUNDS:
                sys.exit(f"ant_{n}: still bad after {REPAIR_ROUNDS} rounds")
            pool = repair_one(ds, n, bad, pool, round_id + 1)
        write_metadata(n, N_PER_ANT, speeds)
        log(f"ant_{n}: DONE")

    (OUT_ROOT / "labels").mkdir(exist_ok=True)
    np.save(OUT_ROOT / "labels" / "timestamps_s.npy", C.TIMES_S)
    summary = {"root": str(OUT_ROOT), "samples_per_ant": N_PER_ANT,
               "k": K, "snr_db": C.SNR_DB,
               "bs_antennas": ANTS,
               "note": "1x16 = datasets_fdd/",
               "speeds_kmh": C.SPEEDS_KMH.tolist(), "seed": C.SEED}
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"SUCCESS - {len(ANTS)} per-antenna test datasets in {OUT_ROOT}")


if __name__ == "__main__":
    main()
