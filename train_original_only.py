"""
Train ONLY the original-paper Transformer baseline (registered as
"Transformer" -> TransformerOrig class). PKGFormer and all other models are
left completely untouched: their results and checkpoints are preserved.

After training, this script updates ONLY the baseline's entries in
results_benchmark.json and regenerates the benchmark NMSE figures.

Run:  python train_original_only.py
      (add --force-train to retrain even if a checkpoint exists)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import run_benchmark as B

NAME = "Transformer"          # maps to TransformerOrig in models.py


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    torch.manual_seed(B.SEED)
    np.random.seed(B.SEED)
    for d in (B.RUNS, B.FIG_DIR, B.CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    B.ensure_positions()
    pos = np.load(B.POS_FILE)
    tr_idx, va_idx, te_idx = B.get_split()
    B.PosNorm.fit(pos, tr_idx)
    pos_va, pos_te = B.PosNorm.get(pos, va_idx), B.PosNorm.get(pos, te_idx)
    y5 = np.asarray(B.dl5_mm()[te_idx])

    # ---- train ONLY the original Transformer -------------------------
    log(f"=== training {NAME} (original Transformer) on dataset_5 ===")
    model, hist = B.train_one(NAME, B.HORIZON_MAX, tr_idx, va_idx, pos, pos_va)

    # ---- test it on all 5 datasets -----------------------------------
    yhat5 = B.predict_horizon(model, B.HORIZON_MAX, te_idx, pos_te,
                              horizon=B.HORIZON_MAX)
    nmse = []
    for k in B.K_LIST:
        v = B.nmse_lin(yhat5[:, :k], y5[:, :k])
        nmse.append(v)
        log(f"{NAME} -> ds{k}: NMSE {v:.4f} ({10 * math.log10(v + 1e-12):.2f} dB)")
    pf_nmse = B.nmse_db_per_frame(yhat5, y5)

    # ---- update ONLY this model's entries in results_benchmark.json ---
    results = json.loads(B.RESULTS.read_text())
    results["nmse_linear"][NAME] = {
        f"ds{k}": float(nmse[j]) for j, k in enumerate(B.K_LIST)}
    results["nmse_db"][NAME] = {
        f"ds{k}": float(10 * math.log10(nmse[j] + 1e-12))
        for j, k in enumerate(B.K_LIST)}
    results["nmse_db_per_frame_ds5"][NAME] = pf_nmse
    results["training_history"][NAME] = hist
    B.RESULTS.write_text(json.dumps(results, indent=2))
    log(f"updated {B.RESULTS} (only '{NAME}' entries)")

    # ---- regenerate benchmark figures using the updated results ------
    j = results
    ks = B.K_LIST
    mat = np.array([[j["nmse_linear"][m][f"ds{k}"] for k in ks]
                    for m in B.MODEL_NAMES])
    B.fig_bar(mat)
    B.fig_heatmap(mat)
    B.fig_per_frame(j["nmse_db_per_frame_ds5"], "bench_nmse_per_frame.png",
                    "NMSE (dB)")
    B.fig_training(j["training_history"])
    log("benchmark figures regenerated")


if __name__ == "__main__":
    main()
