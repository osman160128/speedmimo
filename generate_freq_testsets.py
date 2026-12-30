"""
Generate per-frequency-separation TEST datasets (DeepMIMO v4).

    freq_1MHz, freq_1.5MHz, ..., freq_5MHz        (9 datasets)
    (separation 0.5 MHz already exists = main datasets_fdd/)

    Idea : keep SCS = 7.8125 kHz and the 1x16 / mixed-speed setup, but place
           the DL band at a different subcarrier offset -> larger UL<->DL
           center-frequency separation tests the FDD mapping harder.
               UL band = SC 0..63          (center 31.5 * SCS)
               DL band = SC off..off+63    (center (off+31.5) * SCS)
               separation = off * SCS  ->  off = sep_mhz * 128
           0.5 MHz = off 64 (the original), 5 MHz = off 640 (704 SC total).

    Each dataset:
        ul_history.npy            (N, 10, 16, 64)   @15 dB SNR
        dataset_5/dl_future.npy   (N, 5, 16, 64)    k = 5 DL frames only
        labels/  speeds_kmh, velocities_mps, user_indices (+ shared timestamps)
        manifest.json / metadata.json

    Mixed balanced speeds 100..360 km/h, SNR 15 dB (same as training) -
    ONLY the UL/DL separation differs. Users disjoint across datasets.
    Purpose: TESTING only.

Run:    python generate_freq_testsets.py
Smoke:  python generate_freq_testsets.py --smoke   (200 samples/freq, temp dir)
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
OUT_ROOT = Path("./datasets_freq_test")
N_PER_FREQ = 6000                  # 20% test-size samples per dataset
K = 5                              # DL frames only
REPAIR_ROUNDS = 8
SEPS_MHZ = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]     # 0.5 = datasets_fdd

SCS_HZ = C.BANDWIDTH_HZ / C.TOTAL_SC               # 7.8125 kHz (keep fixed)
N_SC = C.N_SUBCARRIERS                             # 64 per link
A = C.N_ANT


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROOT / "generation_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fmt(sep):
    return str(sep).rstrip("0").rstrip(".")


def ddir(sep):
    return OUT_ROOT / f"freq_{fmt(sep)}MHz"


def sep_params(sep):
    """-> (offset_sc, total_sc, batch) for a given separation in MHz."""
    off = int(round(sep * 1e6 / SCS_HZ))
    total = off + N_SC
    assert abs(off * SCS_HZ / 1e6 - sep) < 1e-9, "separation must be a SCS multiple"
    bs = C.BATCH_SIZE if total <= 256 else (250 if total <= 512 else 128)
    return off, total, bs


# --------------------------------------------------------------- generation
def mixed_speeds_vel(rng, n):
    speeds = np.tile(C.SPEEDS_KMH, n // len(C.SPEEDS_KMH) + 1)[:n]
    rng.shuffle(speeds)
    heading = rng.uniform(0, 2 * np.pi, n)
    v = speeds * C.KMH_TO_MS
    vel = np.stack([v * np.cos(heading), v * np.sin(heading),
                    np.zeros_like(v)], axis=1)
    return speeds.astype(np.int32), vel


def make_ch_params(sep):
    import deepmimo as dm
    off, total, _ = sep_params(sep)
    p = dm.ChannelParameters()
    p.bs_antenna.shape = C.BS_ANT_SHAPE
    p.bs_antenna.spacing = C.ANT_SPACING
    p.ue_antenna.shape = C.UE_ANT_SHAPE
    p.ue_antenna.spacing = C.ANT_SPACING
    p.ofdm.subcarriers = total
    p.ofdm.selected_subcarriers = np.arange(total)
    p.ofdm.bandwidth = total * SCS_HZ
    p.freq_domain = True
    p.doppler = True
    return p


def compute_frames_freq(ds, ch_params, user_ids, vel, sep):
    off, _, _ = sep_params(sep)
    sub = ds.trim(idxs=np.asarray(user_ids))
    sub.rx_vel = vel
    chs = sub.compute_channels(ch_params, times=C.TIMES_S)
    h = np.asarray(chs)[:, 0]                     # (B, A, total sc, 15 t)
    h = np.moveaxis(h, -1, 1)
    ul = h[:, :C.N_UL_FRAMES][:, :, :, :N_SC]
    dl = h[:, C.N_UL_FRAMES:][:, :, :, off:off + N_SC]
    return G.add_awgn(ul), G.add_awgn(dl)


def generate_one(ds, sep, users, vel):
    d = ddir(sep)
    lab = d / "labels"
    lab.mkdir(parents=True, exist_ok=True)
    (d / f"dataset_{K}").mkdir(parents=True, exist_ok=True)
    n = len(users)
    _, _, bs = sep_params(sep)
    ch_params = make_ch_params(sep)
    ul_mm = np.lib.format.open_memmap(d / "ul_history.npy", "w+", C.DTYPE,
                                      (n, C.N_UL_FRAMES, A, N_SC))
    dl_mm = np.lib.format.open_memmap(d / f"dataset_{K}" / "dl_future.npy",
                                      "w+", C.DTYPE, (n, K, A, N_SC))
    manifest = {"separation_mhz": sep, "batch_size": bs,
                "crc32": {"ul": {}, f"dl{K}": {}}}
    t0 = time.time()
    for b, (i, j) in enumerate(_chunks(n, bs)):
        ul, dl = compute_frames_freq(ds, ch_params, users[i:j], vel[i:j], sep)
        ul_mm[i:j] = ul
        dl_mm[i:j] = dl
        manifest["crc32"]["ul"][str(b)] = _crc(ul)
        manifest["crc32"][f"dl{K}"][str(b)] = _crc(dl)
        if b % 10 == 0 or j == n:
            eta = (time.time() - t0) / j * (n - j)
            log(f"  freq_{fmt(sep)}MHz: batch {b + 1} ({j}/{n}, "
                f"ETA {eta/60:.1f} min)")
    ul_mm.flush(); dl_mm.flush()
    (d / "manifest.json").write_text(json.dumps(manifest))


# ---------------------------------------------------------------- validation
def validate_one(sep, n):
    d = ddir(sep)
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
    log(f"  freq_{fmt(sep)}MHz validation: {len(bad)} bad samples "
        f"(median power {med:.3e})")
    return bad


def repair_one(ds, sep, bad, pool, round_id):
    d = ddir(sep)
    lab = d / "labels"
    users = np.load(lab / "user_indices.npy")
    vel = np.load(lab / "velocities_mps.npy")
    new_users = pool[:len(bad)]
    pool = pool[len(bad):]
    ch_params = make_ch_params(sep)
    _, _, bs = sep_params(sep)
    ul_mm = np.lib.format.open_memmap(d / "ul_history.npy", "r+")
    dl_mm = np.lib.format.open_memmap(d / f"dataset_{K}" / "dl_future.npy", "r+")
    rows = np.array(sorted(bad))
    for a in range(0, len(rows), bs):
        r = rows[a:a + bs]
        ul, dl = compute_frames_freq(ds, ch_params, new_users[a:a + bs],
                                     vel[r], sep)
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
    log(f"  freq_{fmt(sep)}MHz: repaired {len(bad)} samples (round {round_id})")
    return pool


# -------------------------------------------------------------------- extras
def write_metadata(sep, n, speeds):
    off, total, _ = sep_params(sep)
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "scenario": C.SCENARIO_NAME,
        "purpose": "per-frequency-separation TEST dataset (UL->DL mapping)",
        "separation_mhz": sep,
        "scs_hz": SCS_HZ,
        "dl_band_offset_sc": off,
        "total_subcarriers_generated": total,
        "num_samples": n,
        "frames": {"ul": C.N_UL_FRAMES, "dl": K,
                   "frame_duration_s": C.FRAME_DURATION_S,
                   "timestamps_s": C.TIMES_S.tolist()},
        "frame_shape": {"bs_antennas": A, "subcarriers": N_SC},
        "snr_db": C.SNR_DB,
        "noise_applied_to": "ul_and_dl",
        "speeds_kmh": C.SPEEDS_KMH.tolist(),
        "speed_counts": {int(s): int((speeds == s).sum()) for s in C.SPEEDS_KMH},
        "seed": C.SEED,
        "dtype": str(np.dtype(C.DTYPE)),
        "input": f"ul_history.npy ({n}, {C.N_UL_FRAMES}, {A}, 64)",
        "target": f"dataset_{K}/dl_future.npy ({n}, {K}, {A}, 64)",
    }
    (ddir(sep) / "metadata.json").write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------------- main
def main():
    global OUT_ROOT, N_PER_FREQ
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run: 200 samples/freq into datasets_freq_test_smoke")
    args = ap.parse_args()
    if args.smoke:
        OUT_ROOT = Path("./datasets_freq_test_smoke")
        N_PER_FREQ = 200
        if OUT_ROOT.exists():
            shutil.rmtree(OUT_ROOT)

    n_total = len(SEPS_MHZ) * N_PER_FREQ
    log(f"Per-frequency TEST sets: {len(SEPS_MHZ)} separations {SEPS_MHZ} MHz"
        f" x {N_PER_FREQ} samples, k={K} DL frames, 15 dB SNR, mixed speeds")
    leftovers = [p for p in OUT_ROOT.iterdir() if p.name != "generation_log.txt"] \
        if OUT_ROOT.exists() else []
    if leftovers and not args.smoke:
        sys.exit(f"{OUT_ROOT} already exists - delete it first to regenerate")

    ds = G.load_scenario()
    active = np.asarray(ds.get_idxs("active"))
    active = active[np.asarray(ds.num_paths)[active] >= C.MIN_PATHS]
    if len(active) < n_total + 1000:
        sys.exit(f"only {len(active)} active users, need {n_total}")
    rng = np.random.default_rng(C.SEED + 777)
    rng.shuffle(active)
    pool = active[n_total:].copy()
    log(f"Active users: {len(active)} (using {n_total}, reserve {len(pool)})")

    for fi, sep in enumerate(SEPS_MHZ):
        i0, i1 = fi * N_PER_FREQ, (fi + 1) * N_PER_FREQ
        users = active[i0:i1]
        speeds, vel = mixed_speeds_vel(rng, N_PER_FREQ)
        lab = ddir(sep) / "labels"
        lab.mkdir(parents=True, exist_ok=True)
        np.save(lab / "speeds_kmh.npy", speeds)
        np.save(lab / "velocities_mps.npy", vel.astype(np.float32))
        np.save(lab / "user_indices.npy", users.astype(np.int64))
        log(f"=== [{fi + 1}/{len(SEPS_MHZ)}] generating freq_{fmt(sep)}MHz "
            f"({N_PER_FREQ} samples) ===")
        generate_one(ds, sep, users, vel)
        for round_id in range(REPAIR_ROUNDS + 1):
            bad = validate_one(sep, N_PER_FREQ)
            if not bad:
                break
            if round_id == REPAIR_ROUNDS:
                sys.exit(f"freq_{fmt(sep)}MHz: still bad after {REPAIR_ROUNDS} rounds")
            pool = repair_one(ds, sep, bad, pool, round_id + 1)
        write_metadata(sep, N_PER_FREQ, speeds)
        log(f"freq_{fmt(sep)}MHz: DONE")

    (OUT_ROOT / "labels").mkdir(exist_ok=True)
    np.save(OUT_ROOT / "labels" / "timestamps_s.npy", C.TIMES_S)
    summary = {"root": str(OUT_ROOT), "samples_per_freq": N_PER_FREQ,
               "k": K, "snr_db": C.SNR_DB,
               "separations_mhz": SEPS_MHZ,
               "note": "separation 0.5 MHz = datasets_fdd/",
               "scs_hz": SCS_HZ,
               "speeds_kmh": C.SPEEDS_KMH.tolist(), "seed": C.SEED}
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"SUCCESS - {len(SEPS_MHZ)} per-frequency test datasets in {OUT_ROOT}")


if __name__ == "__main__":
    main()
