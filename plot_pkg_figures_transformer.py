"""
Reproduce Figs. 10 and 12 of the KGNet paper
    "Deep-Learning-Based Physical-Layer Secret Key Generation for FDD Systems"
using the Transformer model and the FDD dataset in this folder.

    Fig. 10  KER (solid) and KGR (dashed) vs SNR for several quantization bits
    Fig. 12  NVD vs SNR: Alice-Bob raw, Alice-Bob after mapping, Eve-Bob

Outputs (default: runs_transformer_pkg/figures/):
    transformer_fig10_ker_kgr.png
    transformer_fig12_nvd.png
    results.json

Run (env with torch + scipy + matplotlib, e.g. the "Multienvorment" conda env):
    set KMP_DUPLICATE_LIB_OK=TRUE
    python plot_pkg_figures_transformer.py --n-test 1500

NOTE on SNR: the stored UL/DL data ALREADY contains 15 dB AWGN (config.py).
For a target SNR below 15 dB we add extra complex Gaussian noise to reach it.
For a target above 15 dB the existing noise cannot be removed, so the curves
flatten - that is a property of the dataset, not of the model.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

import torch

import config as C
import run_benchmark as B
import keybits as K

NATIVE_SNR = float(C.SNR_DB)          # 15 dB on both UL and DL in the dataset
LAMBDA_HALF = 3e8 / 3.5e9 / 2         # ~0.043 m at 3.5 GHz


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="PKGFormer",
                   help="model name in make_model (default: Transformer)")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--n-test", type=int, default=1500,
                   help="number of test users to average over")
    p.add_argument("--snrs", default="0,5,10,15,20,25,30,35,40")
    p.add_argument("--eve-dist", type=float, default=0.15,
                   help="target Bob-Eve separation in metres (paper: 0.15 m)")
    p.add_argument("--bits", default="1,2,3,4",
                   help="quantization bits per real/imag component for Fig.10")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="runs_transformer_pkg")
    return p.parse_args()


def load_model(name, horizon):
    model = B.make_model(name, horizon).to(B.DEVICE)
    ck = torch.load(B.CKPT_DIR / f"{name}_k{horizon}.pt",
                    map_location=B.DEVICE, weights_only=False)
    state = ck.get("best_state") or ck["model"]
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_dl(model, ul, batch=256):
    """ul: (N,P,A,K) complex -> predicted DL (N,L,A,K) complex."""
    n = ul.shape[0]
    rms = np.sqrt((np.abs(ul) ** 2).sum(axis=(1, 2, 3), keepdims=True)) + 1e-12
    out = []
    for s in range(0, n, batch):
        x = torch.from_numpy(B.to_ri(ul[s:s + batch] / rms[s:s + batch])).to(B.DEVICE)
        y = model(x, None).cpu().numpy()
        out.append(B.from_ri(y))
    return np.concatenate(out, axis=0) * rms


def add_extra_noise(h, target_snr, rng):
    """Add AWGN on top of the stored 15 dB data to reach `target_snr`."""
    if target_snr >= NATIVE_SNR:
        return h.copy()
    axes = tuple(range(1, h.ndim))
    p_sig = (np.abs(h) ** 2).mean(axis=axes, keepdims=True)
    var_total = p_sig / (10 ** (target_snr / 10)) / 2
    var_native = p_sig / (10 ** (NATIVE_SNR / 10)) / 2
    sigma = np.sqrt(np.maximum(var_total - var_native, 0))
    noise = sigma * (rng.standard_normal(h.shape)
                     + 1j * rng.standard_normal(h.shape))
    return (h + noise).astype(np.complex64)


def nvd(x, ref):
    """NVD(x, ref) = ||x-ref||^2 / ||ref||^2, per sample."""
    axes = tuple(range(1, x.ndim))
    num = (np.abs(x - ref) ** 2).sum(axis=axes)
    den = (np.abs(ref) ** 2).sum(axis=axes) + 1e-12
    return num / den


def find_eve_indices(positions, bob_idx, target_dist, rng):
    """For each Bob user pick a different user ~target_dist metres away."""
    tree = cKDTree(positions)
    bob_pos = positions[bob_idx]
    dists, idxs = tree.query(bob_pos, k=min(300, len(positions)))
    eve = np.empty(len(bob_idx), dtype=np.int64)
    chosen_d = np.empty(len(bob_idx))
    for i in range(len(bob_idx)):
        cand = idxs[i]
        d = dists[i]
        ok = (cand != bob_idx[i]) & (d > LAMBDA_HALF * 1.2)
        if not np.any(ok):
            ok = (cand != bob_idx[i])
        cc, dd = cand[ok], d[ok]
        j = np.argmin(np.abs(dd - target_dist))
        eve[i] = cc[j]
        chosen_d[i] = dd[j]
    return eve, chosen_d


def ker_kgr(alice, bob, bits, frame_s):
    """KER and KGR between predicted (Alice) and measured (Bob) CSI."""
    ka = K.gdqg_key_matrix(alice, bits, drop_guard=False)
    kb = K.gdqg_key_matrix(bob, bits, drop_guard=False)
    ker = K.key_error_rate(ka, kb)
    kgr = (1 - ker) * 100.0   # % of ideal (KER=0) key rate
    return float(ker), float(kgr)


def plot_fig10(snrs, ker, kgr, bits_list, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for b in bits_list:
        c = f"C{bits_list.index(b)}"
        ax[0].plot(snrs, ker[b], marker="o", color=c, label=f"{b} bit(s)/comp")
        ax[1].plot(snrs, kgr[b], marker="o", color=c, label=f"{b} bit(s)/comp")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("SNR (dB)"); ax[0].set_ylabel("KER")
    ax[1].set_xlabel("SNR (dB)")
    ax[1].set_ylabel("KGR")
    ax[1].yaxis.set_major_formatter(
        matplotlib.ticker.PercentFormatter(xmax=100))
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "transformer_fig10_ker_kgr.png", dpi=160)
    plt.close(fig)


def plot_fig12(snrs, nvd_origin, nvd_map, nvd_eve, out):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(snrs, nvd_origin, marker="o", color="tab:green", label="Alice-Bob (raw UL vs DL)")
    ax.plot(snrs, nvd_map, marker=">", color="tab:orange", label="Alice-Bob (after Transformer)")
    ax.plot(snrs, nvd_eve, marker="<", color="tab:red", label="Eve-Bob")
    ax.set_yscale("log")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("NVD (log)")
    pass
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(out / "transformer_fig12_nvd.png", dpi=160)
    plt.close(fig)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    snrs = [float(x) for x in args.snrs.split(",")]
    bits_list = [int(x) for x in args.bits.split(",")]
    out = Path(args.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    out = out / "figures"

    print(f"[setup] model={args.model}, horizon={args.horizon}, "
          f"n_test={args.n_test}, device={B.DEVICE}", flush=True)
    model = load_model(args.model, args.horizon)

    tr_idx, va_idx, te_idx = B.get_split()
    te_idx = np.asarray(te_idx)[:args.n_test]
    positions = np.load(C.LABELS_DIR / "positions.npy")
    pos_te = B.PosNorm.get(positions, te_idx)

    eve_idx, eve_d = find_eve_indices(positions, te_idx, args.eve_dist, rng)
    print(f"[setup] Bob-Eve distance: median {np.median(eve_d):.3f} m "
          f"(min {eve_d.min():.3f}, max {eve_d.max():.3f})", flush=True)

    ul = np.asarray(B.ul_mm()[te_idx])                       # (N,10,16,64)
    dl = np.asarray(B.dl5_mm()[te_idx])                      # (N,5,16,64)
    dl_eve = np.asarray(B.dl5_mm()[eve_idx])                 # (N,5,16,64)

    ker = {b: [] for b in bits_list}
    kgr = {b: [] for b in bits_list}
    nvo, nvm, nve = [], [], []

    for snr in snrs:
        ul_n = add_extra_noise(ul, snr, rng)
        dl_n = add_extra_noise(dl, snr, rng)
        ev_n = add_extra_noise(dl_eve, snr, rng)

        pred = predict_dl(model, ul_n)                       # (N,5,16,64)

        nvo.append(float(nvd(ul_n[:, 0], dl_n[:, 0]).mean()))
        nvm.append(float(nvd(pred[:, 0], dl_n[:, 0]).mean()))
        nve.append(float(nvd(ev_n[:, 0], dl_n[:, 0]).mean()))

        for b in bits_list:
            k, g = ker_kgr(pred[:, 0], dl_n[:, 0], b, B.TS_FRAME)
            ker[b].append(k); kgr[b].append(g)
        print(f"[snr {snr:>4g} dB] NVD raw={nvo[-1]:.4f} "
              f"map={nvm[-1]:.4f} eve={nve[-1]:.4f} "
              f"KER(2bit)={ker.get(2, [float('nan')])[-1]:.4f}", flush=True)

    plot_fig10(snrs, ker, kgr, bits_list, out)
    plot_fig12(snrs, nvo, nvm, nve, out)

    results = {
        "model": args.model, "horizon": args.horizon, "n_test": args.n_test,
        "snrs": snrs, "bits": bits_list, "native_snr_db": NATIVE_SNR,
        "eve_distance_m": {"median": float(np.median(eve_d)),
                           "min": float(eve_d.min()), "max": float(eve_d.max())},
        "nvd": {"alice_bob_raw": nvo, "alice_bob_mapped": nvm, "eve_bob": nve},
        "ker": {str(b): ker[b] for b in bits_list},
        "kgr": {str(b): kgr[b] for b in bits_list},
        "note": "stored data already at 15 dB; SNR>15 curves capped by dataset noise; "
                "KGR in % of ideal (1-KER)",
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"[done] figures + results.json saved to {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
