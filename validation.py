"""
Validation of the 5 FDD channel-prediction datasets (chunked, memory safe).

  1. structure   - files exist, exact shapes/dtypes, metadata present
  2. labels      - speeds in {100..360} balanced, unique users, monotonic times
  3. numeric     - no NaN/Inf, no dead (zero-power) frames, no power outliers
  4. temporal    - Doppler really applied (frames not frozen) + same-band
                   temporal correlation decreases with speed
  5. ul_vs_dl    - UL and DL bands not numerically identical (FDD split ok)
  6. integrity   - per-batch CRC32 (ul + dataset_5) vs manifest;
                   dataset_1..4 are (near-exact) slices of dataset_5

run_all_checks() -> (report, bad_sample_indices); the generator regenerates
only the bad samples and re-checks until everything passes.

Standalone:  python validation.py   [--skip-crc]
"""
import argparse
import json
import sys
import zlib
from datetime import datetime

import numpy as np

import config as C

EPS = 1e-12


def _corr_rows(a, b):
    n = a.shape[0]
    av = a.reshape(n, -1).astype(np.complex128)
    bv = b.reshape(n, -1).astype(np.complex128)
    num = np.abs(np.einsum("ij,ij->i", av, np.conj(bv)))
    den = np.linalg.norm(av, axis=1) * np.linalg.norm(bv, axis=1) + EPS
    return num / den


def _crc32(arr):
    return zlib.crc32(np.ascontiguousarray(arr).tobytes())


def _rows_equal(a, b, rtol=1e-3):
    """Near-equality relative to data scale (repaired rows may differ at
    float rounding level; real corruption differs at O(1) relative)."""
    scale = float(np.abs(b).max()) + 1e-30
    return bool(np.abs(a - b).max() <= rtol * scale)


def _chunks(n, step):
    for i in range(0, n, step):
        yield i, min(i + step, n)


# ------------------------------------------------------------------ checks
def check_structure():
    details, ok = {}, True
    A = C.N_ANT
    expected = {C.UL_FILE: (C.NUM_SAMPLES, C.N_UL_FRAMES, A, 64)}
    for k in C.DL_HORIZONS:
        expected[C.dl_file(k)] = (C.NUM_SAMPLES, k, A, 64)
    for path, shape in expected.items():
        if not path.exists():
            details[str(path)] = "MISSING"; ok = False; continue
        arr = np.load(path, mmap_mode="r")
        good = arr.shape == shape and arr.dtype == C.DTYPE
        details[str(path)] = f"shape={arr.shape} {'OK' if good else 'WRONG'}"
        ok &= good
    for f in (C.SPEED_FILE, C.VELOCITY_FILE, C.USER_IDX_FILE, C.TIMES_FILE,
              C.META_FILE):
        details[str(f)] = "OK" if f.exists() else "MISSING"
        ok &= f.exists()
    return {"passed": bool(ok), "details": details}, set()


def check_labels():
    speeds = np.load(C.SPEED_FILE)
    users = np.load(C.USER_IDX_FILE)
    times = np.load(C.TIMES_FILE)
    ok_set = set(np.unique(speeds)) == set(C.SPEEDS_KMH.tolist())
    counts = {int(s): int((speeds == s).sum()) for s in C.SPEEDS_KMH}
    per = C.NUM_SAMPLES / len(C.SPEEDS_KMH)
    balanced = all(abs(c - per) <= 1 for c in counts.values())
    unique_users = len(np.unique(users)) == len(users)
    mono = bool(np.all(np.diff(times) > 0)) and len(times) == C.N_TOTAL_FRAMES
    ok = ok_set and balanced and unique_users and mono
    return {"passed": bool(ok), "details": {
        "speed_values_ok": ok_set, "counts": counts, "balanced": balanced,
        "unique_users": unique_users, "times_monotonic": mono}}, set()


def check_numeric():
    bad = set()
    n = C.NUM_SAMPLES
    power = np.zeros(n)
    ul = np.load(C.UL_FILE, mmap_mode="r")
    dl5 = np.load(C.dl_file(C.N_DL_FRAMES_MAX), mmap_mode="r")
    finite_ok, dead = True, 0
    for i, j in _chunks(n, C.BATCH_SIZE):
        u = np.asarray(ul[i:j]); d = np.asarray(dl5[i:j])
        if not (np.isfinite(u).all() and np.isfinite(d).all()):
            finite_ok = False
            r_u = ~np.isfinite(u).reshape(j - i, -1).all(axis=1)
            r_d = ~np.isfinite(d).reshape(j - i, -1).all(axis=1)
            bad.update(np.arange(i, j)[r_u | r_d].tolist())
        power[i:j] = (np.abs(u) ** 2).mean(axis=(1, 2, 3))
        fp_u = (np.abs(u) ** 2).mean(axis=(2, 3))
        fp_d = (np.abs(d) ** 2).mean(axis=(2, 3))
        rows = np.where((fp_u <= 0).any(1) | (fp_d <= 0).any(1))[0]
        dead += len(rows); bad.update((i + rows).tolist())
    med = float(np.median(power[power > 0])) if (power > 0).any() else 0.0
    lo, hi = med * 10 ** (-C.POWER_OUTLIER_DB / 10), med * 10 ** (C.POWER_OUTLIER_DB / 10)
    out = np.where((power < lo) | (power > hi))[0]
    bad.update(out.tolist())
    ok = finite_ok and dead == 0 and len(out) == 0
    return {"passed": bool(ok), "details": {
        "finite": finite_ok, "dead": dead, "median_power": med,
        "outliers": int(len(out))}}, bad


def check_temporal():
    bad = set()
    n = C.NUM_SAMPLES
    ul = np.load(C.UL_FILE, mmap_mode="r")
    dl5 = np.load(C.dl_file(C.N_DL_FRAMES_MAX), mmap_mode="r")
    speeds = np.load(C.SPEED_FILE)
    corr_ud = np.zeros(n)   # last UL vs first DL (cross-band + 1 step)
    corr_dl = np.zeros(n)   # first vs last DL (same band, pure temporal)
    for i, j in _chunks(n, 2000):
        corr_ud[i:j] = _corr_rows(np.asarray(ul[i:j, -1]), np.asarray(dl5[i:j, 0]))
        corr_dl[i:j] = _corr_rows(np.asarray(dl5[i:j, 0]), np.asarray(dl5[i:j, -1]))
    frozen = np.where((corr_ud > C.FROZEN_CORR_TH) | (corr_dl > C.FROZEN_CORR_TH))[0]
    bad.update(frozen.tolist())
    trend = {int(s): float(corr_dl[speeds == s].mean()) for s in C.SPEEDS_KMH}
    srt = sorted(trend)
    lo = float(np.mean([trend[s] for s in srt[:3]]))
    hi = float(np.mean([trend[s] for s in srt[-3:]]))
    trend_ok = lo > hi
    ok = len(frozen) == 0 and trend_ok
    return {"passed": bool(ok), "details": {
        "frozen": int(len(frozen)), "corr_ul_dl_mean": float(corr_ud.mean()),
        "temporal_corr_by_speed": trend, "low_avg": lo, "high_avg": hi,
        "decreases_with_speed": trend_ok}}, bad


def check_ul_dl_distinct():
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(C.NUM_SAMPLES, min(C.N_SPOT_CHECK, C.NUM_SAMPLES),
                             replace=False))
    ul = np.load(C.UL_FILE, mmap_mode="r")
    dl5 = np.load(C.dl_file(C.N_DL_FRAMES_MAX), mmap_mode="r")
    identical = [int(i) for i in idx
                 if np.array_equal(np.asarray(ul[i, -1]), np.asarray(dl5[i, 0]))]
    return {"passed": len(identical) == 0,
            "details": {"identical": identical[:20]}}, set(identical)


def check_integrity(skip_crc=False):
    details, ok = {}, True
    if not skip_crc and C.MANIFEST_FILE.exists():
        man = json.loads(C.MANIFEST_FILE.read_text())
        bs = man["batch_size"]
        for name, path in (("ul", C.UL_FILE),
                           ("dl5", C.dl_file(C.N_DL_FRAMES_MAX))):
            arr = np.load(path, mmap_mode="r")
            mism = sum(_crc32(np.asarray(arr[i:j])) != man["crc32"][name].get(str(b))
                       for b, (i, j) in enumerate(_chunks(C.NUM_SAMPLES, bs)))
            details[f"crc_{name}"] = "OK" if mism == 0 else f"{mism} mismatches"
            ok &= mism == 0
    else:
        details["crc"] = "skipped"
    rng = np.random.default_rng(1)
    idx = np.sort(rng.choice(C.NUM_SAMPLES, min(C.N_SPOT_CHECK, C.NUM_SAMPLES),
                             replace=False))
    dl5 = np.load(C.dl_file(C.N_DL_FRAMES_MAX), mmap_mode="r")
    for k in C.DL_HORIZONS[:-1]:
        dk = np.load(C.dl_file(k), mmap_mode="r")
        same = all(_rows_equal(np.asarray(dk[i]), np.asarray(dl5[i, :k]))
                   for i in idx)
        details[f"dataset_{k}_slice_of_5"] = same
        ok &= same
    return {"passed": bool(ok), "details": details}, set()


# -------------------------------------------------------------------- main
def run_all_checks(skip_crc=False, verbose=True):
    report = {"timestamp": datetime.now().isoformat(timespec="seconds"),
              "checks": {}}
    bad = set()

    res, _ = check_structure()
    report["checks"]["structure"] = res
    if verbose:
        print(f"[{'PASS' if res['passed'] else 'FAIL'}] structure")
    if not res["passed"]:
        report["passed"] = False
        report["bad_samples"] = []
        _save(report)
        return report, set()

    for name, fn in (("labels", check_labels), ("numeric", check_numeric),
                     ("temporal", check_temporal),
                     ("ul_vs_dl", check_ul_dl_distinct),
                     ("integrity", lambda: check_integrity(skip_crc))):
        res, b = fn()
        report["checks"][name] = res
        bad.update(b)
        if verbose:
            print(f"[{'PASS' if res['passed'] else 'FAIL'}] {name}: "
                  f"{res['details']}")

    report["passed"] = all(c["passed"] for c in report["checks"].values()) and not bad
    report["bad_samples"] = sorted(bad)
    _save(report)
    if verbose:
        print(f"==> OVERALL: {'ALL CHECKS PASSED' if report['passed'] else 'FAILED'}"
              f"  ({len(bad)} bad samples)")
    return report, bad


def _save(report):
    C.ROOT_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORT_FILE.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-crc", action="store_true")
    args = ap.parse_args()
    rep, _ = run_all_checks(skip_crc=args.skip_crc)
    sys.exit(0 if rep["passed"] else 1)
