"""
NIST randomness evaluation using the OLD double-threshold quantizer
(mean +/- 0.3*std per sample, guard band -> discarded), as in the 2020
script. This is a SEPARATE experiment: it writes NEW files and does not
modify the existing GDQG NIST graph or any other figure.

Same protocol / test battery / plot style as test_randomness_transformer.py.

Outputs (runs_transformer_pkg/figures/):
    nist_double_threshold.png   bar chart of pass ratios  (NEW graph)
    nist_double_threshold.csv   Table III-style table      (NEW)
    nist_double_threshold.json  pass ratios + settings      (NEW)

Run:
    set KMP_DUPLICATE_LIB_OK=TRUE
    python nist_double_threshold.py --n-test 2000 --bits 2
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nistrng

import run_benchmark as B
from plot_pkg_figures_transformer import load_model, predict_dl

# paper Table III test names -> nistrng battery keys (same as existing test)
TESTS = {
    "Approximate Entropy": "approximate_entropy",
    "Block Frequency": "frequency_within_block",
    "Cumulative Sums": "cumulative sums",
    "Discrete Fourier Transform": "dft",
    "Frequency": "monobit",
    "Ranking": "binary_matrix_rank",
    "Runs": "runs",
    "Serial": "serial",
}
ALPHA = 0.01
KEY_LEN = 128
QUAN_FACTOR = 0.3   # old script: quan_factor = 0.3
GUARD = -1          # old script marks guard-band positions with -1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="PKGFormer")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--n-test", type=int, default=2000)
    p.add_argument("--max-blocks", type=int, default=20000)
    p.add_argument("--out-dir", default="runs_transformer_pkg")
    return p.parse_args()


def double_threshold_key_bits(y_true, y_pred, factor=QUAN_FACTOR):
    """2020 double-threshold quantization, mutual guard-band discard.

    y_true, y_pred: (N, A, K) complex arrays (Bob's measured / Alice's
    predicted first DL frame). Each side fits its own mean +/- factor*std
    over its full real+imag feature vector. A feature below the lower
    threshold -> 0, above the upper -> 1, in between -> guard (discarded).
    Positions in a guard band for EITHER side are dropped from both, then
    Alice's surviving bits are returned as variable-length arrays.
    """
    n = y_true.shape[0]

    def flat(z):
        return np.concatenate([z.real.reshape(n, -1),
                               z.imag.reshape(n, -1)], axis=1)

    t, p = flat(y_true), flat(y_pred)
    mu_t, sd_t = t.mean(axis=1, keepdims=True), t.std(axis=1, keepdims=True)
    mu_p, sd_p = p.mean(axis=1, keepdims=True), p.std(axis=1, keepdims=True)
    up_t, dn_t = mu_t + factor * sd_t, mu_t - factor * sd_t
    up_p, dn_p = mu_p + factor * sd_p, mu_p - factor * sd_p

    bt = np.where(t > up_t, 1, np.where(t < dn_t, 0, GUARD)).astype(np.int16)
    bp = np.where(p > up_p, 1, np.where(p < dn_p, 0, GUARD)).astype(np.int16)
    valid = (bt != GUARD) & (bp != GUARD)
    return [row[valid[i]] for i, row in enumerate(bp)]


def generate_key_bits(model, ul, measured, horizon):
    """Alice's key bit stream, spliced across users like the paper."""
    pred = predict_dl(model, ul, batch=256)            # (N, L, A, K)
    keys = double_threshold_key_bits(measured[:, 0], pred[:, 0])
    n = len(keys)
    length = max(len(k) for k in keys)
    pad = np.full((n, length), -1, dtype=np.int16)
    for i, k in enumerate(keys):
        pad[i, :len(k)] = k
    stream = pad.T.reshape(-1)                        # interleave across users
    return stream[stream >= 0]


def make_blocks(flat, block_len, max_blocks):
    n = min(flat.size // block_len, max_blocks)
    return flat[:n * block_len].reshape(n, block_len)


def run_test(name, battery_key, blocks):
    passed, ps, total = 0, [], 0
    for b in blocks:
        r = nistrng.run_by_name_battery(
            battery_key, b.astype(np.int64), nistrng.SP800_22R1A_BATTERY,
            check_eligibility=True)
        if r is None:
            continue
        res, _ = r
        p = float(res.score)
        ps.append(p)
        passed += int(bool(res.passed))
        total += 1
    ratio = passed / total if total else float("nan")
    return ratio, float(np.mean(ps)) if ps else float("nan"), total


def main():
    args = parse_args()
    out = Path(args.out_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)

    print(f"[setup] model={args.model}, n_test={args.n_test}, "
          f"max_blocks={args.max_blocks}, quan_factor={QUAN_FACTOR}", flush=True)
    model = load_model(args.model, args.horizon)
    _, _, te_idx = B.get_split()
    te_idx = np.asarray(te_idx)[:args.n_test]

    ul = np.asarray(B.ul_mm()[te_idx])
    measured = np.asarray(B.dl5_mm()[te_idx])          # Bob's measured DL CSI
    flat = generate_key_bits(model, ul, measured, args.horizon)
    print(f"[setup] key bits generated: {flat.size:,} "
          f"({flat.mean():.4f} mean bit value)", flush=True)

    blocks = make_blocks(flat, KEY_LEN, args.max_blocks)
    t = blocks.shape[0]
    print(f"[setup] {t:,} sets of {KEY_LEN}-bit keys", flush=True)

    results = {}
    for name, bkey in TESTS.items():
        data = blocks
        note = ""
        if name == "Ranking":                         # nistrng needs 38x32x32
            rank_len = 38 * 32 * 32
            data = make_blocks(flat, rank_len, max(1, args.max_blocks // 304))
            note = "38x32x32-bit sets (38912 bits) - nistrng requirement"
        ratio, mean_p, n = run_test(name, bkey, data)
        results[name] = {"pass_ratio": ratio, "mean_p_value": mean_p,
                         "n_sets": n, "note": note}
        print(f"  {name:<28} pass={ratio:.4f}  mean p={mean_p:.4f}  "
              f"n={n:,}", flush=True)

    # NEW output files only (existing GDQG NIST files untouched)
    with open(out / "nist_double_threshold.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Test", "Pass ratio", "Mean p-value", "Sets", "Note"])
        for name, r in results.items():
            w.writerow([name, f"{r['pass_ratio']:.4f}",
                        f"{r['mean_p_value']:.4f}", r["n_sets"], r["note"]])

    payload = {
        "model": args.model, "horizon": args.horizon,
        "n_test_users": args.n_test, "quantizer": "double_threshold",
        "quan_factor": QUAN_FACTOR, "alpha": ALPHA,
        "key_len": KEY_LEN, "t_sets": t, "tests": results,
        "note": ("old double-threshold quantizer: per-side mean +/- 0.3*std, "
                 "guard band discarded; data stored at 15 dB"),
    }
    (out / "nist_double_threshold.json").write_text(json.dumps(payload, indent=2))

    # NEW NIST bar chart (same style as the existing GDQG NIST graph)
    names = list(results)
    vals = [results[n]["pass_ratio"] for n in names]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(names, vals, color="tab:blue")
    ax.axhline(0.99, color="tab:red", ls="--", lw=1, label="0.99 reference")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Pass ratio")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.grid(alpha=.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "nist_double_threshold.png", dpi=160)
    plt.close(fig)

    print("\n=== Table III-style result (double-threshold quantization) ===")
    for name, r in results.items():
        print(f"  {name:<28} {r['pass_ratio']:.4f}")
    print(f"[done] saved CSV/JSON/PNG to {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
