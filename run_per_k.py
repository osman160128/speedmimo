"""
Train EACH model for EACH horizon k = 1..5 INDIVIDUALLY, then CROSS-TEST:
every k-trained model is evaluated on ALL other frame datasets.

    Data : the EXISTING datasets_fdd/ - dataset_k (k=1..5) are exact slices
           of the same 30 000 samples sharing the same 70/10/20 split, so
           every k gets its own identical train/val/test rows. No new data
           is generated here.
    Train: for every (model, k_train): fresh model trained ONLY on
           dataset_k. Checkpoints ckpt/<model>_k<k>.pt - k=5 reuses the
           existing benchmark checkpoints automatically.
    Test : CROSS-K matrix - the k_train model is tested on every k_test:
             k_test <= k_train : first k_test outputs used directly
             k_test >  k_train : autoregressive rollout (predict_horizon)
           Metrics per (model, k_train, k_test): NMSE (lin/dB, per frame)
           + PKG metrics KER/KGR of the last predicted frame (keybits.py).

Outputs (runs_per_k/):
    figures/perk_nmse_bar.png   - diagonal NMSE per model, grouped by k
    figures/perk_heatmap.png    - models x k diagonal heatmap (dB)
    figures/perk_ker.png        - diagonal KER (last frame) vs k
    figures/perk_kgr.png        - diagonal KGR (last frame) vs k
    figures/cross_<model>.png   - 5x5 k_train x k_test NMSE heatmap (dB)
    results_per_k.json          - diagonal AND cross-k numbers

Run:   python run_per_k.py
"""
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as C
import keybits as kb
import run_benchmark as rb

K_LIST = [1, 2, 3, 4, 5]
RUNS = Path("runs_per_k")
FIG_DIR = RUNS / "figures"
RESULTS = RUNS / "results_per_k.json"
CKPT_DIR = rb.CKPT_DIR

TS_FRAME, DEVICE = rb.TS_FRAME, rb.DEVICE
# frame test: Transformer ONLY. For ALL models use: MODEL_NAMES = rb.MODEL_NAMES
MODEL_NAMES = ["PKGFormer"]
COLORS = rb.COLORS


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


ker_kgr_per_frame = kb.ker_kgr_per_frame  # shared GDQG implementation


# ---------------------------------------------------------------- figures
def fig_bar(mat):
    fig, ax = plt.subplots(figsize=(11, 6))
    n_m, n_k = len(MODEL_NAMES), len(K_LIST)
    w = 0.8 / n_m
    xs = np.arange(n_k)
    for i, m in enumerate(MODEL_NAMES):
        ax.bar(xs + i * w, mat[i], width=w, label=m, color=COLORS[m])
    ax.set_yscale("log")
    ax.set_xticks(xs + 0.4, [f"k={k}" for k in K_LIST])
    ax.set_ylabel("NMSE (dB)")
    pass
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(FIG_DIR / "perk_nmse_bar.png", dpi=150)
    plt.close(fig)


def fig_heatmap(mat_db):
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(mat_db, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(K_LIST)), [f"k={k}" for k in K_LIST])
    ax.set_yticks(range(len(MODEL_NAMES)), MODEL_NAMES)
    for i in range(len(MODEL_NAMES)):
        for j in range(len(K_LIST)):
            ax.text(j, i, f"{mat_db[i, j]:.1f}", ha="center", va="center",
                    fontsize=8,
                    color="w" if mat_db[i, j] > mat_db.mean() else "k")
    fig.colorbar(im, label="NMSE (dB)")
    pass
    fig.tight_layout(); fig.savefig(FIG_DIR / "perk_heatmap.png", dpi=150)
    plt.close(fig)


def fig_metric(mat, fname, ylabel, title, logy=False, percent=False):
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, m in enumerate(MODEL_NAMES):
        ax.plot(K_LIST, mat[i], marker="o", color=COLORS[m], label=m)
    ax.set_xticks(K_LIST)
    ax.set_xlabel("horizon k (per-k trained model, last predicted frame)")
    ax.set_ylabel(ylabel)
    if percent:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=100))
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / fname, dpi=150)
    plt.close(fig)


def fig_cross(mat_db, model):
    """5x5 heatmap: rows = k_train, cols = k_test (NMSE dB)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mat_db, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(K_LIST)), [f"k={k}" for k in K_LIST])
    ax.set_yticks(range(len(K_LIST)), [f"k={k}" for k in K_LIST])
    for i in range(len(K_LIST)):
        for j in range(len(K_LIST)):
            ax.text(j, i, f"{mat_db[i, j]:.1f}", ha="center", va="center",
                    fontsize=8,
                    color="w" if mat_db[i, j] > mat_db.mean() else "k")
    fig.colorbar(im, label="NMSE (dB)")
    ax.set_xlabel("tested on dataset_k")
    ax.set_ylabel("trained on dataset_k")
    pass
    fig.tight_layout()
    safe = model.replace("(", "").replace(")", "")
    fig.savefig(FIG_DIR / f"cross_{safe}.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- main
def main():
    torch.manual_seed(rb.SEED)
    np.random.seed(rb.SEED)
    for d in (RUNS, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log(f"device = {DEVICE} | models = {len(MODEL_NAMES)} | k = {K_LIST}")
    log("NOTE: k=5 reuses existing benchmark checkpoints; only k=1..4 train.")

    rb.ensure_positions()
    pos = np.load(rb.POS_FILE)
    tr_idx, va_idx, te_idx = rb.get_split()
    rb.PosNorm.fit(pos, tr_idx)
    pos_va, pos_te = rb.PosNorm.get(pos, va_idx), rb.PosNorm.get(pos, te_idx)
    y5 = np.asarray(rb.dl5_mm()[te_idx])                # [N,5,A,64]

    nmse = np.zeros((len(MODEL_NAMES), len(K_LIST)))    # diagonal (k=k)
    ker_last = np.zeros_like(nmse)                      # diagonal last-frame
    kgr_last = np.zeros_like(nmse)
    nmse_pf, ker_pf, kgr_pf = {}, {}, {}
    # cross-k matrix per model: [k_train, k_test] linear NMSE
    cross = {m: np.zeros((len(K_LIST), len(K_LIST))) for m in MODEL_NAMES}
    cross_ker = {m: np.zeros((len(K_LIST), len(K_LIST))) for m in MODEL_NAMES}
    cross_kgr = {m: np.zeros((len(K_LIST), len(K_LIST))) for m in MODEL_NAMES}
    # per-frame curves for every cross combo (for frame 1..5 graphs)
    cross_nmse_pf, cross_ker_pf, cross_kgr_pf = {}, {}, {}

    for ki, k in enumerate(K_LIST):
        for mi, m in enumerate(MODEL_NAMES):
            log(f"=== k={k}: train/load {m} (10 UL -> {k} DL) ===")
            model, _ = rb.train_one(m, k, tr_idx, va_idx, pos, pos_va)
            # ---- cross-k: test this k-trained model on ALL k_test -------
            for kj, kte in enumerate(K_LIST):
                yte = y5[:, :kte]
                yhat = rb.predict_horizon(model, k, te_idx, pos_te,
                                          horizon=kte)
                cross[m][ki, kj] = rb.nmse_lin(yhat, yte)
                ker, kgr = ker_kgr_per_frame(yhat, yte)
                cross_ker[m][ki, kj], cross_kgr[m][ki, kj] = ker[-1], kgr[-1]
                cross_nmse_pf.setdefault(m, {})[f"{k}->{kte}"] = \
                    rb.nmse_db_per_frame(yhat, yte)
                cross_ker_pf.setdefault(m, {})[f"{k}->{kte}"] = ker
                cross_kgr_pf.setdefault(m, {})[f"{k}->{kte}"] = kgr
                if kj == ki:                        # diagonal: full record
                    nmse[mi, ki] = cross[m][ki, kj]
                    ker_last[mi, ki] = ker[-1]
                    kgr_last[mi, ki] = kgr[-1]
                    nmse_pf.setdefault(m, {})[k] = \
                        rb.nmse_db_per_frame(yhat, yte)
                    ker_pf.setdefault(m, {})[k] = ker
                    kgr_pf.setdefault(m, {})[k] = kgr
            log(f"{m} k={k}: NMSE(diag) "
                f"{10 * math.log10(nmse[mi, ki] + 1e-12):.2f} dB | "
                f"cross row: " + " ".join(
                    f"{10 * math.log10(v + 1e-12):5.2f}"
                    for v in cross[m][ki]))

    nmse_db = 10 * np.log10(nmse + 1e-12)
    RESULTS.write_text(json.dumps({
        "config": {"models": MODEL_NAMES, "k_list": K_LIST,
                   "protocol": "each model trained separately per k on "
                               "dataset_k (same 70/10/20 split)",
                   "snr_db": C.SNR_DB, "device": DEVICE},
        "nmse_linear": {m: {f"k{k}": float(nmse[mi, ki])
                            for ki, k in enumerate(K_LIST)}
                        for mi, m in enumerate(MODEL_NAMES)},
        "nmse_db": {m: {f"k{k}": float(nmse_db[mi, ki])
                        for ki, k in enumerate(K_LIST)}
                    for mi, m in enumerate(MODEL_NAMES)},
        "ker_last_frame": {m: {f"k{k}": float(ker_last[mi, ki])
                               for ki, k in enumerate(K_LIST)}
                           for mi, m in enumerate(MODEL_NAMES)},
        "kgr_last_frame": {m: {f"k{k}": float(kgr_last[mi, ki])
                               for ki, k in enumerate(K_LIST)}
                           for mi, m in enumerate(MODEL_NAMES)},
        "nmse_db_per_frame": nmse_pf,
        "ker_per_frame": ker_pf,
        "kgr_per_frame": kgr_pf,
        "cross_nmse_linear": {m: {f"{K_LIST[i]}->{K_LIST[j]}":
                                  float(cross[m][i, j])
                                  for i in range(len(K_LIST))
                                  for j in range(len(K_LIST))}
                              for m in MODEL_NAMES},
        "cross_nmse_db": {m: {f"{K_LIST[i]}->{K_LIST[j]}":
                              float(10 * np.log10(cross[m][i, j] + 1e-12))
                              for i in range(len(K_LIST))
                              for j in range(len(K_LIST))}
                          for m in MODEL_NAMES},
        "cross_ker_last": {m: {f"{K_LIST[i]}->{K_LIST[j]}":
                               float(cross_ker[m][i, j])
                               for i in range(len(K_LIST))
                               for j in range(len(K_LIST))}
                           for m in MODEL_NAMES},
        "cross_kgr_last": {m: {f"{K_LIST[i]}->{K_LIST[j]}":
                               float(cross_kgr[m][i, j])
                               for i in range(len(K_LIST))
                               for j in range(len(K_LIST))}
                           for m in MODEL_NAMES},
        "cross_nmse_db_per_frame": cross_nmse_pf,
        "cross_ker_per_frame": cross_ker_pf,
        "cross_kgr_per_frame": cross_kgr_pf,
    }, indent=2))

    fig_bar(nmse)
    fig_heatmap(nmse_db)
    fig_metric(ker_last, "perk_ker.png", "KER",
               "KER vs horizon k (per-k trained models)", logy=True)
    fig_metric(kgr_last, "perk_kgr.png", "KGR",
               "KGR vs horizon k (per-k trained models)", percent=True)
    for m in MODEL_NAMES:
        fig_cross(10 * np.log10(cross[m] + 1e-12), m)

    print("\n==== TEST NMSE (dB, k-frame mean) - per-k trained ====")
    print("model          |" + "|".join(f" k={k} " for k in K_LIST) + "| mean")
    for mi, m in enumerate(MODEL_NAMES):
        row = " | ".join(f"{nmse_db[mi, ki]:5.2f}" for ki in range(len(K_LIST)))
        print(f"{m:<15}| {row} | {nmse_db[mi].mean():5.2f}")
    print(f"\nresults -> {RESULTS}\nfigures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
