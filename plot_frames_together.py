"""
ONE graph per metric: x = predicted frame 1..5, one line per TRAINED model
(k=1..5), all tested on the k=5 horizon (rollout beyond training frame).

    nmse_vs_frame_all_k.png   NMSE (dB)
    ker_vs_frame_all_k.png    KER (log scale)
    kgr_vs_frame_all_k.png    KGR (% of ideal = 1 - KER)

Input : runs_per_k/results_per_k.json
Output: runs_per_k/figures/{nmse,ker,kgr}_vs_frame_all_k.png

Run:   python plot_frames_together.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL = "PKGFormer"
SRC = Path("runs_per_k/results_per_k.json")
OUT_DIR = Path("runs_per_k/figures")

# Legacy results_per_k.json stored KGR in bit/s. Convert to % of ideal.
# n_key_bits = 16 ants * 64 subcarriers * 2 (real/imag) * 2 bits = 4096;
# frame = 2.5e-4 s  ->  max rate = 4096 / 2.5e-4 = 16,384,000 bit/s.
KGR_MAX_RATE = 16 * 64 * 2 * 2 / 2.5e-4


def to_percent(vals):
    """Accept KGR in % (current) or legacy bit/s -> return %."""
    return [v / KGR_MAX_RATE * 100.0 if v > 100 else v for v in vals]


METRICS = [("cross_nmse_db_per_frame", "NMSE (dB)", "nmse",
            "NMSE vs predicted frame", None),
           ("cross_ker_per_frame", "KER", "ker",
            "KER vs predicted frame", "log"),
           ("cross_kgr_per_frame", "KGR", "kgr",
            "KGR vs predicted frame", None)]


def main():
    if not SRC.exists():
        raise SystemExit(f"{SRC} not found - run run_per_k.py first")
    j = json.loads(SRC.read_text())
    ks = j["config"]["k_list"]
    kmax = max(ks)
    colors = {"1": "tab:blue", "2": "tab:orange", "3": "tab:green",
              "4": "tab:purple", "5": "tab:red"}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for key, ylab, short, tit_base, yscale in METRICS:
        data = j[key][MODEL]
        fig, ax = plt.subplots(figsize=(11, 7))
        for ktr in ks:
            cur = data.get(f"{ktr}->{kmax}")
            if cur is None:
                continue
            if short == "kgr":
                cur = to_percent(cur)
            extra = " (rollout beyond k)" if ktr < kmax else ""
            ax.plot(range(1, len(cur) + 1), cur, marker="o", lw=2.5, ms=9,
                    color=colors.get(str(ktr)),
                    label=f"trained k={ktr}{extra}")
        ax.set_xticks(range(1, kmax + 1))
        ax.set_xlabel("predicted DL frame", fontsize=13)
        ax.set_ylabel(ylab, fontsize=13)
        if yscale:
            ax.set_yscale(yscale)
        if short == "kgr":
            ax.yaxis.set_major_formatter(
                matplotlib.ticker.PercentFormatter(xmax=100))
        ax.grid(alpha=.3)
        ax.legend(fontsize=12)
        fig.tight_layout()
        out = OUT_DIR / f"{short}_vs_frame_all_k.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"[ok] {out}")


if __name__ == "__main__":
    main()
