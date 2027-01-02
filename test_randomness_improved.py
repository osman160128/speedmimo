"""
NIST SP 800-22 randomness evaluation with an unbiased key-bit quantizer and
protocol-compliant sequence lengths.

Two fixes over test_randomness_transformer.py:
  1. Equal-probability adaptive quantization with symmetric guard bands
     (keybits.eqprob_key_matrix) + public bit-position interleaving.
     The old GDQG assumed Gaussian CSI and produced guard bands of unequal
     width on tail vs. middle intervals (mean bit ~0.46, biased bit positions),
     which systematically failed Frequency / Cumulative Sums.
  2. NIST SP 800-22 minimum sequence lengths: 10,000-bit sequences for the
     seven short-block tests and 38,912 bits (38 x 32 x 32 matrices) for
     Binary Matrix Rank. Cutting into 128-bit blocks is invalid for the
     Serial and DFT implementations in nistrng: even cryptographic random
     bits fail Serial (~0.01 pass ratio) at 128 bits.
  3. Bonferroni correction for multi-p-value tests: nistrng's Serial test
     produces two p-values and marks a sequence as passed only if BOTH are
     >= alpha, giving an expected pass ratio of 1-(1-alpha)^2 ~= 0.98 for
     truly random bits at alpha=0.01. Testing each p-value at alpha/2
     restores the intended 0.99 expected pass ratio.

Outputs (default: runs_transformer_pkg/figures/):
    transformer_nist_randomness.csv / .json / .png

Run (env with torch + scipy + nistrng, e.g. "Multienvorment"):
    python test_randomness_improved.py --n-test 2000 --bits 2
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nistrng

import keybits as K
import run_benchmark as B
from plot_pkg_figures_transformer import load_model, predict_dl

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
SEQ_LEN = 10000                 # >= 1000 required by DFT; 16 patterns in Serial
RANK_SEQ_LEN = 38 * 32 * 32     # 38 matrices of 32x32 required by nistrng


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="PKGFormer")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--n-test", type=int, default=2000)
    p.add_argument("--bits", type=int, default=2)
    p.add_argument("--max-sets", type=int, default=500,
                   help="max NIST sequences per test")
    p.add_argument("--quantizer", choices=["eqprob", "gdqg"], default="eqprob")
    p.add_argument("--no-bonferroni", action="store_true",
                   help="use nistrng's uncorrected multi-p-value pass rule")
    p.add_argument("--out-dir", default="runs_transformer_pkg")
    return p.parse_args()


def quantize(x, ref, bits, kind):
    if kind == "eqprob":
        return K.eqprob_key_matrix(x, bits=bits, ref=ref, drop_guard=False)
    return K.gdqg_key_matrix(x, bits=bits, ref=ref, drop_guard=False)


def run_test(battery_key, flat, seq_len, max_sets, bonferroni=True):
    n_sets = min(flat.size // seq_len, max_sets)
    blocks = flat[:n_sets * seq_len].reshape(n_sets, seq_len)
    passed, ps, total = 0, [], 0
    for b in blocks:
        r = nistrng.run_by_name_battery(
            battery_key, b.astype(np.int64), nistrng.SP800_22R1A_BATTERY,
            check_eligibility=True)
        if r is None:
            continue
        res, _ = r
        scores = np.atleast_1d(np.asarray(res._score_list, dtype=float))
        ps.append(float(np.nanmean(scores)))
        if bonferroni and scores.size > 1:
            passed += int(bool(np.nanmin(scores) >= ALPHA / scores.size))
        else:
            passed += int(bool(res.passed))
        total += 1
    return (passed / total if total else float("nan"),
            float(np.mean(ps)) if ps else float("nan"), total)


def main():
    args = parse_args()
    out = Path(args.out_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)

    bonf = not args.no_bonferroni
    print(f"[setup] quantizer={args.quantizer}, bits={args.bits}, "
          f"seq_len={SEQ_LEN}, rank_seq_len={RANK_SEQ_LEN}, "
          f"max_sets={args.max_sets}, bonferroni={bonf}", flush=True)
    model = load_model(args.model, args.horizon)
    _, _, te_idx = B.get_split()
    te_idx = np.asarray(te_idx)[:args.n_test]

    ul = np.asarray(B.ul_mm()[te_idx])
    bob = np.asarray(B.dl5_mm()[te_idx])
    pred = predict_dl(model, ul, batch=256)

    ka = quantize(pred[:, 0], pred[:, 0], args.bits, args.quantizer)
    kb = quantize(bob[:, 0], pred[:, 0], args.bits, args.quantizer)
    ker = K.key_error_rate(ka, kb)
    flat = ka[ka != K.DROPPED].astype(np.int64)
    print(f"[setup] key bits={flat.size:,}, mean bit={flat.mean():.6f}, "
          f"KER={ker:.5f}, KGR={(1 - ker) * 100:.3f}%", flush=True)

    results = {}
    t0 = time.time()
    for name, bkey in TESTS.items():
        seq_len = RANK_SEQ_LEN if name == "Ranking" else SEQ_LEN
        ratio, mean_p, n = run_test(bkey, flat, seq_len, args.max_sets, bonf)
        results[name] = {"pass_ratio": ratio, "mean_p_value": mean_p,
                         "n_sets": n, "seq_len_bits": seq_len}
        print(f"  {name:<28} pass={ratio:.4f}  mean p={mean_p:.4f}  "
              f"n={n:,}  len={seq_len}", flush=True)
    print(f"[setup] NIST battery finished in {time.time() - t0:.1f}s", flush=True)

    with open(out / "transformer_nist_randomness.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Test", "Pass ratio", "Mean p-value", "Sets", "Sequence length (bits)"])
        for name, r in results.items():
            w.writerow([name, f"{r['pass_ratio']:.4f}", f"{r['mean_p_value']:.4f}",
                        r["n_sets"], r["seq_len_bits"]])

    payload = {
        "model": args.model, "horizon": args.horizon,
        "n_test_users": args.n_test, "bits_per_component": args.bits,
        "quantizer": args.quantizer, "alpha": ALPHA,
        "bonferroni_multipvalue": bonf,
        "key_bits": int(flat.size), "mean_bit": float(flat.mean()),
        "ker": ker, "kgr_percent": (1.0 - ker) * 100.0,
        "seq_len_bits": SEQ_LEN, "rank_seq_len_bits": RANK_SEQ_LEN,
        "tests": results,
    }
    (out / "transformer_nist_randomness.json").write_text(
        json.dumps(payload, indent=2))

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
    fig.savefig(out / "transformer_nist_randomness.png", dpi=160)
    plt.close(fig)

    print("\n=== Improved NIST result ===", flush=True)
    for name, r in results.items():
        print(f"  {name:<28} {r['pass_ratio']:.4f}", flush=True)
    print(f"[done] saved CSV/JSON/PNG to {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
