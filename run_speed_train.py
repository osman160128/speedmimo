"""
Train Transformer PER SPEED and cross-test across speeds.

    Train: for each speed s in {100..360, step 20}: a FRESH Transformer
           trained ONLY on datasets_speed_train/speed_s
           (own splits.npz: 70% train / 10% val / 20% test).
           Checkpoints: runs_speed_train/ckpt/speed_<s>/Transformer_k5.pt
           (existing checkpoints are skipped - safe to stop/restart).
    Test : every trained model is evaluated on the FRESH per-speed test sets
           datasets_speed_test/speed_<j>/ (disjoint users, zero leakage):
               - NMSE (linear + dB, 5-frame mean + per frame)
               - PKG metrics KER/KGR (keybits.py quantization)
           -> full 14x14 (trained speed i x tested speed j) matrix.

Outputs (runs_speed_train/):
    figures/speedtrain_heatmap_nmse.png   14x14 NMSE (dB) heatmap
    figures/speedtrain_heatmap_ker.png    14x14 KER (5th frame) heatmap
    figures/speedtrain_diag.png           diagonal NMSE/KER/KGR vs speed
    results_speed_train.json              all numbers

Run:    python run_speed_train.py
        python run_speed_train.py --train E:/datasets_speed_train
"""
import argparse
import json
import math
import time
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as C
import keybits as kb
import run_benchmark as rb
from run_speed_test import ker_kgr_per_frame, predict as predict_local

MODEL = "PKGFormer"
TRAIN_ROOT = Path("./datasets_speed_train")     # use --train for other drives
TEST_ROOT = Path("./datasets_speed_test")       # fresh zero-leakage test sets
RUNS = Path("runs_speed_train")
FIG_DIR = RUNS / "figures"
RESULTS = RUNS / "results_speed_train.json"

K_HOR = rb.HORIZON_MAX
DEVICE = rb.DEVICE
MODEL_NAMES = [MODEL]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def list_speeds(root):
    speeds = [int(d.name.split("_")[1]) for d in sorted(root.glob("speed_*"))]
    if not speeds:
        sys_exit(f"no speed datasets in {root}")
    return speeds


def sys_exit(msg):
    raise SystemExit(msg)


# ------------------------------------------------------------- positions
def load_rx_pos():
    """rx positions of ALL users (train + test sets) via both caches."""
    cache = RUNS / "rx_positions_cache.npy"
    if cache.exists():
        return np.load(cache)
    log("extracting rx positions from DeepMIMO (once)...")
    import deepmimo as dm
    ds = dm.load(C.SCENARIO_NAME)
    np.save(cache, np.asarray(ds.rx_pos).astype(np.float32))
    return np.load(cache)


# ------------------------------------------------------------- training
def train_speed(s, rx):
    """Train (or load) Transformer for one speed. Returns (mu, sd)."""
    d = TRAIN_ROOT / f"speed_{s}"
    if not (d / "splits.npz").exists():
        sys_exit(f"missing {d/'splits.npz'} - run generate_speed_trainsets.py")
    ul = np.load(d / "ul_history.npy")
    dl = np.load(d / f"dataset_{K_HOR}" / "dl_future.npy")
    users = np.load(d / "labels" / "user_indices.npy")
    sp = np.load(d / "splits.npz")
    tr_idx, va_idx = sp["train"], sp["val"]
    pos_s = rx[users]

    # point run_benchmark's data source at THIS speed dataset
    rb._UL, rb._DL = ul, dl
    rb.PosNorm.fit(pos_s, tr_idx)
    pos_va = rb.PosNorm.get(pos_s, va_idx)
    # per-speed checkpoint dir (never touches runs_bench/ckpt)
    rb.CKPT_DIR = RUNS / "ckpt" / f"speed_{s}"
    rb.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model, _ = rb.train_one(MODEL, K_HOR, tr_idx, va_idx, pos_s, pos_va)
    return model, rb.PosNorm.mu.copy(), rb.PosNorm.sd.copy()


def load_speed_model(s, mu, sd):
    ckpt = RUNS / "ckpt" / f"speed_{s}" / f"{MODEL}_k{K_HOR}.pt"
    if not ckpt.exists():
        sys_exit(f"missing checkpoint {ckpt}")
    model = rb.make_model(MODEL, K_HOR).to(DEVICE)
    ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck.get("best_state") or ck["model"])
    return model


# ------------------------------------------------------------- evaluation
def load_test_set(j, rx):
    d = TEST_ROOT / f"speed_{j}"
    ul = np.load(d / "ul_history.npy")
    dl = np.load(d / f"dataset_{K_HOR}" / "dl_future.npy")
    users = np.load(d / "labels" / "user_indices.npy")
    return ul, dl, rx[users]


# ---------------------------------------------------------------- figures
def fig_heatmap(mat, fname, title, cbar_label, logy=False):
    speeds = [int(d.name.split("_")[1]) for d in sorted(TEST_ROOT.glob("speed_*"))]
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(mat, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(speeds)), [str(s) for s in speeds], rotation=45)
    ax.set_yticks(range(len(speeds)), [str(s) for s in speeds])
    for i in range(len(speeds)):
        for j in range(len(speeds)):
            v = mat[i, j]
            txt = f"{v:.1f}" if abs(v) < 100 else f"{v:.0f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="w" if v > np.nanmean(mat) else "k")
    fig.colorbar(im, label=cbar_label)
    ax.set_xlabel("tested speed (km/h)")
    ax.set_ylabel("trained speed (km/h)")
    pass
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150)
    plt.close(fig)


def fig_diag(speeds, nmse_db, ker_d, kgr_d):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].plot(speeds, nmse_db, marker="o", color="tab:red", lw=2)
    axes[0].set_ylabel("NMSE (dB)")
    pass
    axes[1].plot(speeds, ker_d, marker="o", color="tab:red", lw=2)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("KER")
    pass
    axes[2].plot(speeds, kgr_d, marker="o", color="tab:red", lw=2)
    axes[2].set_ylabel("KGR")
    axes[2].yaxis.set_major_formatter(
        matplotlib.ticker.PercentFormatter(xmax=100))
    for ax in axes:
        ax.set_xticks(speeds[::2])
        ax.set_xlabel("speed (km/h)")
        ax.grid(alpha=.3)
    pass
    fig.tight_layout()
    fig.savefig(FIG_DIR / "speedtrain_diag.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- main
def main():
    global TRAIN_ROOT
    rb.FORCE_RETRAIN = "--force-train" in sys.argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=str, default=None,
                    help="train datasets root (default ./datasets_speed_train)")
    args, _ = ap.parse_known_args()   # --force-train handled above
    if args.train:
        TRAIN_ROOT = Path(args.train)

    torch.manual_seed(rb.SEED)
    for d in (RUNS, FIG_DIR, RUNS / "ckpt"):
        d.mkdir(parents=True, exist_ok=True)
    if not list_speeds(TEST_ROOT):
        sys_exit(f"no fresh test sets in {TEST_ROOT}")
    train_speeds = list_speeds(TRAIN_ROOT)
    test_speeds = list_speeds(TEST_ROOT)
    log(f"device = {DEVICE} | model = {MODEL} | train speeds = {train_speeds}")
    log(f"fresh test sets = {test_speeds} (zero leakage)")

    rx = load_rx_pos()

    # ---- train per speed (skips finished checkpoints) --------------------
    norm = {}
    for s in train_speeds:
        log(f"=== training {MODEL} on speed_{s} "
            f"({TRAIN_ROOT}/speed_{s}) ===")
        _, mu, sd = train_speed(s, rx)
        norm[s] = (mu, sd)

    # ---- cross-test: trained i x tested j (fresh test sets) --------------
    n_tr, n_te = len(train_speeds), len(test_speeds)
    nmse = np.zeros((n_tr, n_te))
    ker_f5 = np.zeros((n_tr, n_te))
    kgr_f5 = np.zeros((n_tr, n_te))
    for i, si in enumerate(train_speeds):
        mu, sd = norm[si]
        model = load_speed_model(si, mu, sd)
        for j, sj in enumerate(test_speeds):
            ul, dl, pos = load_test_set(sj, rx)
            pos_n = ((pos - mu) / sd).astype(np.float32)
            yhat = predict_local(model, ul, pos_n)
            nmse[i, j] = rb.nmse_lin(yhat, dl)
            ker, kgr = ker_kgr_per_frame(yhat, dl)
            ker_f5[i, j], kgr_f5[i, j] = ker[-1], kgr[-1]
        log(f"trained {si}: " + " ".join(
            f"{10 * math.log10(v + 1e-12):5.1f}" for v in nmse[i]))

    # ---- mixed-speed model (trained on all speeds) on the same test sets --
    log("=== evaluating mixed-speed model on all fresh test sets ===")
    # mixed model was trained on datasets_fdd with PosNorm on its train split
    pos_main = np.load(C.LABELS_DIR / "positions.npy")
    tr_idx, _, _ = rb.get_split()
    rb.PosNorm.fit(pos_main, tr_idx)
    mix_mu, mix_sd = rb.PosNorm.mu.copy(), rb.PosNorm.sd.copy()
    mix_ckpt = Path("runs_bench/ckpt") / f"PKGFormer_k{K_HOR}.pt"
    if not mix_ckpt.exists():
        mix_ckpt = Path("runs_bench/ckpt") / f"{MODEL}_k{K_HOR}.pt"
    mix_model = rb.make_model(MODEL, K_HOR).to(DEVICE)
    ck = torch.load(mix_ckpt, map_location=DEVICE, weights_only=False)
    mix_model.load_state_dict(ck.get("best_state") or ck["model"])
    mix_model.eval()
    mix_nmse, mix_ker, mix_kgr = [], [], []
    for sj in test_speeds:
        ul, dl, pos = load_test_set(sj, rx)  # positions in metres
        # mixed-speed PosNorm fitted on the full training split
        pos_n = ((pos - mix_mu) / mix_sd).astype(np.float32)
        yhat = predict_local(mix_model, ul, pos_n)
        mix_nmse.append(rb.nmse_lin(yhat, dl))
        ker, kgr = ker_kgr_per_frame(yhat, dl)
        mix_ker.append(ker[-1]); mix_kgr.append(kgr[-1])
    mix_nmse_db = [float(10 * np.log10(v + 1e-12)) for v in mix_nmse]
    log("mixed-speed NMSE (dB): " + " ".join(f"{v:5.2f}" for v in mix_nmse_db))

    nmse_db = 10 * np.log10(nmse + 1e-12)
    diag = [test_speeds.index(s) for s in train_speeds if s in test_speeds]
    nmse_db_diag = [nmse_db[i, test_speeds.index(s)]
                    for i, s in enumerate(train_speeds) if s in test_speeds]
    ker_diag = [ker_f5[i, test_speeds.index(s)]
                for i, s in enumerate(train_speeds) if s in test_speeds]
    kgr_diag = [kgr_f5[i, test_speeds.index(s)]
                for i, s in enumerate(train_speeds) if s in test_speeds]

    RESULTS.write_text(json.dumps({
        "config": {"model": MODEL, "train_root": str(TRAIN_ROOT),
                   "test_root": str(TEST_ROOT),
                   "train_speeds": train_speeds, "test_speeds": test_speeds,
                   "k": K_HOR, "snr_db": C.SNR_DB, "device": DEVICE},
        "cross_nmse_linear": {str(si): {str(sj): float(nmse[i, j])
                                        for j, sj in enumerate(test_speeds)}
                              for i, si in enumerate(train_speeds)},
        "cross_nmse_db": {str(si): {str(sj): float(nmse_db[i, j])
                                    for j, sj in enumerate(test_speeds)}
                          for i, si in enumerate(train_speeds)},
        "cross_ker_frame5": {str(si): {str(sj): float(ker_f5[i, j])
                                       for j, sj in enumerate(test_speeds)}
                             for i, si in enumerate(train_speeds)},
        "cross_kgr_frame5": {str(si): {str(sj): float(kgr_f5[i, j])
                                       for j, sj in enumerate(test_speeds)}
                             for i, si in enumerate(train_speeds)},
        "mixed_speed": {
            "nmse_linear": {str(sj): float(mix_nmse[j])
                            for j, sj in enumerate(test_speeds)},
            "nmse_db": {str(sj): float(mix_nmse_db[j])
                        for j, sj in enumerate(test_speeds)},
            "ker_frame5": {str(sj): float(mix_ker[j])
                           for j, sj in enumerate(test_speeds)},
            "kgr_frame5": {str(sj): float(mix_kgr[j])
                           for j, sj in enumerate(test_speeds)},
        },
    }, indent=2))

    fig_heatmap(nmse_db, "speedtrain_heatmap_nmse.png",
                f"{MODEL}: cross-speed NMSE (dB)\ntrained (rows) x tested "
                f"(cols, fresh users)", "NMSE (dB)")
    fig_heatmap(ker_f5, "speedtrain_heatmap_ker.png",
                f"{MODEL}: cross-speed KER (5th frame)\ntrained (rows) x "
                f"tested (cols, fresh users)", "KER")
    fig_diag([s for s in train_speeds if s in test_speeds], nmse_db_diag,
             ker_diag, kgr_diag)

    print("\n==== cross-speed NMSE (dB): trained rows x tested cols ====")
    print("train\\test |" + "|".join(f"{s:>6}" for s in test_speeds))
    for i, si in enumerate(train_speeds):
        print(f"{si:<10}|" + "|".join(f"{nmse_db[i, j]:6.1f}"
                                      for j in range(n_te)))
    print(f"\nresults -> {RESULTS}\nfigures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
