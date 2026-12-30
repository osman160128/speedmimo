"""
BENCHMARK: 7 models (incl. the lightweight query-token Transformer).

    Models   : Transformer, KGNET, CNN, LSTM, CNNLSTM, GRU, RNN
    Train    : ONE model per architecture, trained ONLY on dataset_5
               (10 UL frames -> 5 DL frames)
    Test     : every model on the 20% TEST split of ALL 5 datasets
               (dataset_k = first k DL frames -> compare first k outputs)
    Split    : 70% train / 10% val / 20% test  (identical for all models)
    Protocol : identical for every model (AdamW + cosine, NMSE loss,
               300 epochs, early stopping only after epoch 100)

Outputs (runs_bench/):
    figures/bench_nmse_bar.png        - NMSE per dataset, grouped by model
    figures/bench_heatmap.png         - models x datasets heatmap (dB)
    figures/bench_training.png        - val NMSE curves (per dataset)
    figures/bench_nmse_per_frame.png  - NMSE vs predicted frame (ds5)
    results_benchmark.json            - all numbers
    ckpt/<model>_k<k>.pt              - checkpoints (re-runs skip finished)

Run FIRST:  python generate_datasets.py     (creates datasets_fdd)
Then:       python run_benchmark.py
"""
import copy
import sys
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import config as C
import models as M

# ================================================================== config
K_LIST = [1, 2, 3, 4, 5]
HORIZON_MAX = 5
RATIOS = (0.70, 0.10, 0.20)
EPOCHS = 300
MIN_EPOCHS = 100                       # early stopping disabled before this
PATIENCE = 50                      # generous patience: with the cosine LR
                                   # schedule the biggest gains come late
BATCH = 128
EVAL_BATCH = 512
LR = 1e-3
SEED = 42
FORCE_RETRAIN = "--force-train" in sys.argv
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

P_PAST = C.N_UL_FRAMES                 # 10
K_SUB = C.N_SUBCARRIERS                # 64
A_ANT = C.N_ANT                        # 16
IN_CH = 2 * A_ANT                      # 32 (interleaved re/im)
TS_FRAME = C.FRAME_DURATION_S

RUNS = Path("runs_bench")
FIG_DIR = RUNS / "figures"
CKPT_DIR = RUNS / "ckpt"
RESULTS = RUNS / "results_benchmark.json"
POS_FILE = C.LABELS_DIR / "positions.npy"
SPLIT_FILE = C.ROOT_DIR / "splits_70_10_20.npz"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ============================================================ data helpers
_UL = None
_DL = None


def ul_mm():
    global _UL
    if _UL is None:
        if not C.UL_FILE.exists():
            raise SystemExit("datasets_fdd not found - run generate_datasets.py first!")
        _UL = np.load(C.UL_FILE, mmap_mode="r")
    return _UL


def dl5_mm():
    global _DL
    if _DL is None:
        _DL = np.load(C.dl_file(5), mmap_mode="r")
    return _DL


def to_ri(h):
    """(..., A, K) complex -> (..., 2A, K) float32 interleaved re/im."""
    x = np.stack([h.real, h.imag], axis=-2)
    return x.reshape(*x.shape[:-3], x.shape[-3] * 2, x.shape[-1]).astype(np.float32)


def from_ri(x):
    """(..., 2A, K) real interleaved -> (..., A, K) complex."""
    *lead, cin, k = x.shape
    x = x.reshape(*lead, cin // 2, 2, k)
    return x[..., 0, :] + 1j * x[..., 1, :]


def ensure_positions():
    if POS_FILE.exists():
        return
    log("extracting user positions from DeepMIMO...")
    import deepmimo as dm
    ds = dm.load(C.SCENARIO_NAME)
    users = np.load(C.USER_IDX_FILE)
    np.save(POS_FILE, np.asarray(ds.rx_pos)[users].astype(np.float32))


def get_split():
    if SPLIT_FILE.exists():
        z = np.load(SPLIT_FILE)
        return z["train"], z["val"], z["test"]
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(C.NUM_SAMPLES)
    a, b = int(RATIOS[0] * C.NUM_SAMPLES), int((RATIOS[0] + RATIOS[1]) * C.NUM_SAMPLES)
    np.savez(SPLIT_FILE, train=perm[:a], val=perm[a:b], test=perm[b:])
    return get_split()


class PosNorm:
    mu, sd = 0.0, 1.0

    @classmethod
    def fit(cls, pos, idx):
        cls.mu = pos[idx].mean(0)
        cls.sd = pos[idx].std(0) + 1e-8

    @classmethod
    def get(cls, pos, idx):
        return ((pos[idx] - cls.mu) / cls.sd).astype(np.float32)


class BenchDataset(Dataset):
    """x: (P, 2A, K) real interleaved (rms-normalized), y: (k, 2A, K), pos."""

    def __init__(self, idx, k, pos_n):
        self.idx, self.k, self.pos = np.asarray(idx), k, pos_n

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        r = int(self.idx[i])
        u = np.asarray(ul_mm()[r])                    # (10, A, 64)
        y = np.asarray(dl5_mm()[r, :self.k])          # (k,  A, 64)
        rms = np.sqrt((np.abs(u) ** 2).sum()) + 1e-12
        return (torch.from_numpy(to_ri(u / rms)),
                torch.from_numpy(to_ri(y / rms)),
                torch.from_numpy(self.pos[i]))


# ================================================================== models
def nmse_per_sample(pred, target):
    """Training NMSE: per-sample ||err||^2 / ||target||^2 over (L, C, K)."""
    err = ((pred - target) ** 2).sum(dim=(1, 2, 3))
    ref = (target ** 2).sum(dim=(1, 2, 3)) + 1e-12
    return err / ref


def make_model(name, L):
    return M.make_model(name, P_PAST, L, K_SUB, IN_CH)


MODEL_NAMES = M.MODEL_NAMES
COLORS = M.COLORS


# ================================================================ training
def train_one(name, L, tr_idx, va_idx, pos, pos_va):
    ckpt = CKPT_DIR / f"{name.replace('(', '').replace(')', '')}_k{L}.pt"
    torch.manual_seed(SEED + L)
    model = make_model(name, L).to(DEVICE)
    if ckpt.exists() and not FORCE_RETRAIN:
        ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        h = ck.get("history", {"train": [], "val": []})
        if len(h["train"]) >= MIN_EPOCHS:
            try:
                model.load_state_dict(ck["best_state"] or ck["model"])
                log(f"{name} k{L}: checkpoint loaded ({len(h['train'])} ep)")
                return model, h
            except RuntimeError:
                log(f"{name} k{L}: incompatible checkpoint -> retraining")

    # Standard Transformer (TransformerOrig) is much larger and needs a
    # lower LR + warmup; architecture is unchanged, only training settings.
    is_orig = (name == "TransformerOrig")
    lr = 3e-4 if is_orig else LR
    warmup = 10 if is_orig else 0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def lr_lambda(ep):
        if warmup and ep < warmup:
            return (ep + 1) / warmup
        progress = (ep - warmup) / max(1, EPOCHS - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    tr_dl = DataLoader(BenchDataset(tr_idx, L, PosNorm.get(pos, tr_idx)),
                       batch_size=BATCH, shuffle=True, drop_last=True)
    va_dl = DataLoader(BenchDataset(va_idx, L, pos_va), batch_size=EVAL_BATCH)
    best, best_state, bad = float("inf"), None, 0
    hist = {"train": [], "val": []}
    for ep in range(1, EPOCHS + 1):
        model.train()
        tl, nb = 0.0, 0
        for x, t, p in tr_dl:
            x, t, p = x.to(DEVICE), t.to(DEVICE), p.to(DEVICE)
            out = model(x, p, t) if is_orig else model(x, p)  # teacher forcing
            loss = nmse_per_sample(out, t).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item(); nb += 1
        sch.step()
        model.eval()
        vl, nv = 0.0, 0
        with torch.no_grad():
            for x, t, p in va_dl:
                x, t, p = x.to(DEVICE), t.to(DEVICE), p.to(DEVICE)
                vl += nmse_per_sample(model(x, p), t).sum().item()
                nv += len(x)
        tl /= max(nb, 1); vl /= max(nv, 1)
        hist["train"].append(tl); hist["val"].append(vl)
        if ep % 10 == 0 or ep == 1:
            log(f"{name} k{L} epoch {ep:03d}/{EPOCHS}  train {tl:.4f}  val {vl:.4f}")
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE and ep >= MIN_EPOCHS:
                log(f"{name} k{L}: early stop ep {ep} (best {best:.4f})")
                break
    torch.save({"best_state": best_state, "model": model.state_dict(),
                "history": hist}, ckpt)
    model.load_state_dict(best_state)
    return model, hist


# =============================================================== evaluation
@torch.no_grad()
def predict_horizon(model, L, te_idx, pos_te, horizon=HORIZON_MAX):
    """Predict `horizon` DL frames (autoregressive rollout if L < horizon)."""
    model.eval()
    U = np.asarray(ul_mm()[te_idx])                     # [N,P,A,64]
    rms = np.sqrt((np.abs(U) ** 2).sum(axis=(1, 2, 3), keepdims=True)) + 1e-12
    W = U.copy()
    chunks, got = [], 0
    while got < horizon:
        pr = []
        for s in range(0, len(te_idx), EVAL_BATCH):
            x = torch.from_numpy(to_ri(W[s:s + EVAL_BATCH] / rms[s:s + EVAL_BATCH])).to(DEVICE)
            p = torch.from_numpy(pos_te[s:s + EVAL_BATCH]).to(DEVICE)
            pr.append(from_ri(model(x, p).cpu().numpy()))
        pc = np.concatenate(pr) * rms
        chunks.append(pc)
        got += pc.shape[1]
        W = np.concatenate([W, pc], axis=1)[:, -P_PAST:]
    return np.concatenate(chunks, axis=1)[:, :horizon]


def nmse_per_sample_np(yhat, y):
    """Numpy counterpart of the training loss nmse_per_sample().

    Same definition: per-sample ||err||^2 / ||target||^2, then mean over
    samples. All evaluation/test NMSE values use this function, so training
    and testing share the same NMSE calculation.
    """
    per = ((np.abs(yhat - y) ** 2).sum(axis=(1, 2, 3))
           / ((np.abs(y) ** 2).sum(axis=(1, 2, 3)) + 1e-12))
    return float(per.mean())


# Backward-compatible name used by all evaluation scripts.
nmse_lin = nmse_per_sample_np


def nmse_db_per_frame(yhat, y):
    """Per-frame dB of the same per-sample NMSE used in training."""
    err = (np.abs(yhat - y) ** 2).sum(axis=(2, 3))
    ref = (np.abs(y) ** 2).sum(axis=(2, 3)) + 1e-12
    return (10 * np.log10((err / ref).mean(axis=0) + 1e-12)).tolist()


# ================================================================= figures


def fig_bar(mat):
    fig, ax = plt.subplots(figsize=(11, 6))
    n_m, n_k = len(MODEL_NAMES), len(K_LIST)
    w = 0.8 / n_m
    xs = np.arange(n_k)
    for i, m in enumerate(MODEL_NAMES):
        ax.bar(xs + i * w, mat[i], width=w, label=m, color=COLORS[m])
    ax.set_yscale("log")
    ax.axhline(0.2, color="r", ls="--", lw=1, label="0.2 target")
    ax.set_xticks(xs + 0.4, [f"dataset_{k}" for k in K_LIST])
    ax.set_ylabel("NMSE (dB)")
    pass
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(FIG_DIR / "bench_nmse_bar.png", dpi=150)
    plt.close(fig)


def fig_heatmap(mat):
    mat_db = 10 * np.log10(mat + 1e-12)
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(mat_db, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(K_LIST)), [f"ds{k}" for k in K_LIST])
    ax.set_yticks(range(len(MODEL_NAMES)), MODEL_NAMES)
    for i in range(len(MODEL_NAMES)):
        for j in range(len(K_LIST)):
            ax.text(j, i, f"{mat_db[i, j]:.1f}", ha="center", va="center",
                    fontsize=8,
                    color="w" if mat_db[i, j] > mat_db.mean() else "k")
    fig.colorbar(im, label="NMSE (dB)")
    pass
    fig.tight_layout(); fig.savefig(FIG_DIR / "bench_heatmap.png", dpi=150)
    plt.close(fig)


def fig_training(histories):
    fig, ax = plt.subplots(figsize=(10, 6))
    for m in MODEL_NAMES:
        h = histories[m]
        ax.plot(10 * np.log10(np.array(h["val"]) + 1e-12),
                color=COLORS[m], label=m)
    ax.set_xlabel("epoch"); ax.set_ylabel("NMSE (dB)")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    pass
    fig.tight_layout(); fig.savefig(FIG_DIR / "bench_training.png", dpi=150)
    plt.close(fig)


def fig_per_frame(data, fname, ylabel, logy=False, percent=False):
    fig, ax = plt.subplots(figsize=(9, 6))
    for m in MODEL_NAMES:
        ax.plot(range(1, HORIZON_MAX + 1), data[m], marker="o",
                color=COLORS[m], label=m)
    ax.set_xticks(range(1, HORIZON_MAX + 1))
    ax.set_xlabel("predicted DL frame")
    ax.set_ylabel(ylabel)
    if percent:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=100))
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    if logy:
        ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(FIG_DIR / fname, dpi=150)
    plt.close(fig)


# ==================================================================== main
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    for d in (RUNS, FIG_DIR, CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log(f"device = {DEVICE} | models = {len(MODEL_NAMES)} | "
        f"train on dataset_5, test on all 5 datasets")
    log(f"NOTE: {len(MODEL_NAMES)} training runs (~15-25 min each on "
        f"RTX 4090). Re-runs skip finished checkpoints.")

    ensure_positions()
    pos = np.load(POS_FILE)
    tr_idx, va_idx, te_idx = get_split()
    log(f"split: train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}")
    PosNorm.fit(pos, tr_idx)
    pos_va, pos_te = PosNorm.get(pos, va_idx), PosNorm.get(pos, te_idx)
    y5 = np.asarray(dl5_mm()[te_idx])                   # [N,5,A,64] clean

    # ---------------- train: ONE model per architecture on dataset_5 ----
    models, histories = {}, {}
    for m in MODEL_NAMES:
        log(f"=== training {m} on dataset_5 (5 DL frames) ===")
        models[m], histories[m] = train_one(m, HORIZON_MAX, tr_idx, va_idx,
                                            pos, pos_va)
    fig_training(histories)

    # ---------------- test each model on ALL 5 datasets (20% test) ------
    # dataset_k target = first k frames of dataset_5 -> one prediction per
    # model covers all 5 test evaluations.
    mat = np.zeros((len(MODEL_NAMES), len(K_LIST)))     # linear NMSE
    pf_nmse = {}
    for i, m in enumerate(MODEL_NAMES):
        log(f"=== testing {m} on all 5 datasets (20% test each) ===")
        yhat5 = predict_horizon(models[m], HORIZON_MAX, te_idx, pos_te,
                                horizon=HORIZON_MAX)
        for j, k in enumerate(K_LIST):
            mat[i, j] = nmse_lin(yhat5[:, :k], y5[:, :k])
            log(f"{m} -> ds{k}: NMSE {mat[i, j]:.4f} "
                f"({10 * math.log10(mat[i, j] + 1e-12):.2f} dB)")
        pf_nmse[m] = nmse_db_per_frame(yhat5, y5)

    # ---------------- save + figures ----------------------------------
    RESULTS.write_text(json.dumps({
        "config": {"models": MODEL_NAMES, "k_list": K_LIST, "ratios": RATIOS,
                   "epochs": EPOCHS, "min_epochs": MIN_EPOCHS, "seed": SEED,
                   "n_ant": A_ANT, "ts_frame_s": TS_FRAME, "device": DEVICE},
        "nmse_linear": {m: {f"ds{k}": float(mat[i, j]) for j, k in enumerate(K_LIST)}
                        for i, m in enumerate(MODEL_NAMES)},
        "nmse_db": {m: {f"ds{k}": float(10 * math.log10(mat[i, j] + 1e-12))
                        for j, k in enumerate(K_LIST)}
                    for i, m in enumerate(MODEL_NAMES)},
        "nmse_db_per_frame_ds5": pf_nmse,
        "training_history": {m: histories[m] for m in MODEL_NAMES},
    }, indent=2))
    print(f"results -> {RESULTS}")

    fig_bar(mat)
    fig_heatmap(mat)
    fig_per_frame(pf_nmse, "bench_nmse_per_frame.png", "NMSE (dB)")

    print("\n============ TEST NMSE (linear) ============")
    print("model |" + "|".join(f"  ds{k}  " for k in K_LIST) + "|   mean")
    for i, m in enumerate(MODEL_NAMES):
        row = " | ".join(f"{mat[i, j]:6.4f}" for j in range(len(K_LIST)))
        print(f"{m:<14} | {row} | {mat[i].mean():6.4f}")
    print(f"\nfigures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
