"""
Regenerate EVERY figure from the saved results JSON files, displaying the
proposed model as "PKGFormer" (its key in the JSON files is still "Transformer").

No training, no model inference, no torch needed -- only the stored JSON.
Run:  python regen_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PCT = matplotlib.ticker.PercentFormatter(xmax=100)
MODELS = ["PKGFormer", "Transformer", "FNN", "KGNet", "CNN", "LSTM",
          "CNNLSTM", "GRU", "RNN"]
COLORS = {"PKGFormer": "tab:red", "Transformer": "tab:olive",
          "FNN": "tab:blue", "KGNet": "tab:cyan", "CNN": "tab:orange",
          "LSTM": "tab:green", "CNNLSTM": "tab:purple", "GRU": "tab:brown",
          "RNN": "tab:pink"}


def disp(m):
    """Display name (both PKGFormer and original Transformer are distinct)."""
    return m


def load(p):
    return json.loads(Path(p).read_text())


def pct_axes(ax):
    ax.yaxis.set_major_formatter(PCT)


def lines(j, key, xs, out, xlabel, ylabel, percent=False, logx=False):
    fig, ax = plt.subplots(figsize=(10, 6))
    for m in MODELS:
        if m not in j[key]:
            continue
        vals = [j[key][m][str(x)] for x in xs]
        ax.plot(xs, vals, marker="o", color=COLORS[m], label=disp(m))
    ax.set_xticks(xs, [str(x) for x in xs])
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if percent:
        pct_axes(ax)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("[ok]", out)


def per_frame(j, key, out, ylabel, percent=False):
    fig, ax = plt.subplots(figsize=(9, 6))
    frames = range(1, 6)
    for m in MODELS:
        if m not in j[key]:
            continue
        ax.plot(frames, j[key][m], marker="o", color=COLORS[m], label=disp(m))
    ax.set_xticks(frames)
    ax.set_xlabel("predicted DL frame")
    ax.set_ylabel(ylabel)
    if percent:
        pct_axes(ax)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("[ok]", out)


def heatmap(j, key, xs, out, cbar_label):
    present = [m for m in MODELS if m in j[key]]
    mat = np.array([[j[key][m][str(x)] for x in xs] for m in present])
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(mat, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(xs)), [str(x) for x in xs])
    ax.set_yticks(range(len(present)), [disp(m) for m in present])
    for i in range(len(present)):
        for k in range(len(xs)):
            ax.text(k, i, f"{mat[i, k]:.1f}", ha="center", va="center",
                    fontsize=8, color="w" if mat[i, k] > mat.mean() else "k")
    fig.colorbar(im, label=cbar_label)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("[ok]", out)


XL = {"ant": "BS antennas (1xN ULA)",
      "freq": "UL-DL center-frequency separation (MHz)",
      "snr": "SNR (dB)", "speed": "user speed (km/h)"}


def gen_test_suite(name, xkey, logx=False):
    short_name = name.split("_")[0]
    j = load(f"runs_{name}/results_{name}.json")
    xs = j["config"][xkey]
    base = f"runs_{name}/figures/{short_name}"
    xlabel = XL[short_name]
    lines(j, "nmse_db", xs, f"{base}_nmse_db.png", xlabel, "NMSE (dB)", logx=logx)
    lines(j, "nmse_db_frame1", xs, f"{base}_nmse_frame1.png", xlabel, "NMSE (dB)", logx=logx)
    lines(j, "ker_frame5", xs, f"{base}_ker_f5.png", xlabel, "KER", logx=logx)
    lines(j, "kgr_frame5", xs, f"{base}_kgr_f5.png", xlabel, "KGR", percent=True, logx=logx)
    heatmap(j, "nmse_db", xs, f"{base}_heatmap.png", "NMSE (dB)")


def gen_bench():
    j = load("runs_bench/results_benchmark.json")
    ks = j["config"]["k_list"]
    fig, ax = plt.subplots(figsize=(11, 6))
    w = 0.8 / len(MODELS)
    xs = np.arange(len(ks))
    for i, m in enumerate(MODELS):
        ax.bar(xs + i * w, [j["nmse_linear"][m][f"ds{k}"] for k in ks],
               width=w, label=disp(m), color=COLORS[m])
    ax.set_yscale("log")
    ax.axhline(0.2, color="r", ls="--", lw=1, label="0.2 target")
    ax.set_xticks(xs + 0.4, [f"dataset_{k}" for k in ks])
    ax.set_ylabel("NMSE (dB)")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig("runs_bench/figures/bench_nmse_bar.png", dpi=150)
    plt.close(fig)
    print("[ok] bench_nmse_bar.png")

    per_frame(j, "nmse_db_per_frame_ds5",
              "runs_bench/figures/bench_nmse_per_frame.png", "NMSE (dB)")
    per_frame(j, "ker_per_frame_ds5",
              "runs_bench/figures/bench_ker_per_frame.png", "KER")
    per_frame(j, "kgr_per_frame_ds5",
              "runs_bench/figures/bench_kgr_per_frame.png", "KGR", percent=True)

    mat = np.array([[j["nmse_linear"][m][f"ds{k}"] for k in ks] for m in MODELS])
    mat = 10 * np.log10(mat + 1e-12)
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(mat, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(ks)), [f"ds{k}" for k in ks])
    ax.set_yticks(range(len(MODELS)), [disp(m) for m in MODELS])
    for i in range(len(MODELS)):
        for k in range(len(ks)):
            ax.text(k, i, f"{mat[i, k]:.1f}", ha="center", va="center",
                    fontsize=8, color="w" if mat[i, k] > mat.mean() else "k")
    fig.colorbar(im, label="NMSE (dB)")
    fig.tight_layout()
    fig.savefig("runs_bench/figures/bench_heatmap.png", dpi=150)
    plt.close(fig)
    print("[ok] bench_heatmap.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    for m in MODELS:
        ax.plot(10 * np.log10(np.array(j["training_history"][m]["val"]) + 1e-12),
                color=COLORS[m], label=disp(m))
    ax.set_xlabel("epoch")
    ax.set_ylabel("NMSE (dB)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("runs_bench/figures/bench_training.png", dpi=150)
    plt.close(fig)
    print("[ok] bench_training.png")


def gen_per_k():
    j = load("runs_per_k/results_per_k.json")
    ks = j["config"]["k_list"]
    kmax = max(ks)
    colors = {"1": "tab:blue", "2": "tab:orange", "3": "tab:green",
              "4": "tab:purple", "5": "tab:red"}
    # per-k studies the proposed algorithm; results key may be the old
    # "Transformer" name -> display it as PKGFormer
    model = "Transformer" if "Transformer" in j["nmse_linear"] else "PKGFormer"
    for key, ylab, short, logy in [
        ("cross_nmse_db_per_frame", "NMSE (dB)", "nmse", False),
        ("cross_ker_per_frame", "KER", "ker", True),
        ("cross_kgr_per_frame", "KGR", "kgr", False),
    ]:
        data = j[key][model]
        fig, ax = plt.subplots(figsize=(11, 7))
        for ktr in ks:
            cur = data.get(f"{ktr}->{kmax}")
            if cur is None:
                continue
            extra = " (rollout beyond k)" if ktr < kmax else ""
            ax.plot(range(1, len(cur) + 1), cur, marker="o", lw=2.5, ms=9,
                    color=colors.get(str(ktr)), label=f"trained k={ktr}{extra}")
        ax.set_xticks(range(1, kmax + 1))
        ax.set_xlabel("predicted DL frame", fontsize=13)
        ax.set_ylabel(ylab, fontsize=13)
        if logy:
            ax.set_yscale("log")
        if short == "kgr":
            pct_axes(ax)
        ax.grid(alpha=.3)
        ax.legend(fontsize=12)
        fig.tight_layout()
        out = f"runs_per_k/figures/{short}_vs_frame_all_k.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("[ok]", out)

    # summary: NMSE bars + KER + KGR
    nmse = [j["nmse_db"][model][f"k{k}"] for k in ks]
    ker = [j["ker_last_frame"][model][f"k{k}"] for k in ks]
    kgr = [j["kgr_last_frame"][model][f"k{k}"] for k in ks]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.3))
    axes[0].bar(ks, nmse, color="tab:red")
    axes[0].set_ylabel("NMSE (dB)")
    axes[1].plot(ks, ker, marker="o", color="tab:red", lw=2)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("KER")
    axes[2].plot(ks, kgr, marker="o", color="tab:red", lw=2)
    axes[2].set_ylabel("KGR")
    pct_axes(axes[2])
    for a in axes:
        a.set_xticks(ks)
        a.set_xlabel("horizon k")
        a.grid(alpha=.3)
        a.set_title(f"PKGFormer: {a.get_ylabel()} vs k")
    fig.tight_layout()
    fig.savefig("runs_per_k/figures/perk_summary.png", dpi=150)
    plt.close(fig)
    print("[ok] perk_summary.png")

    # onegraph_k1
    data = j["cross_nmse_db_per_frame"][model]
    fig, ax = plt.subplots(figsize=(9, 6))
    for ktr in ks:
        cur = data.get(f"{ktr}->{kmax}")
        if cur is not None:
            ax.plot(range(1, len(cur) + 1), 10 ** (np.array(cur) / 10),
                    marker="o", lw=2, label=f"trained on dataset k={ktr}")
    ax.set_xticks(range(1, kmax + 1))
    ax.set_xlabel("predicted DL frame")
    ax.set_ylabel("NMSE (dB)")
    ax.set_yscale("log")
    ax.grid(alpha=.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("runs_per_k/figures/onegraph_k1.png", dpi=150)
    plt.close(fig)
    print("[ok] onegraph_k1.png")

    # cross heatmap (renamed PKGFormer)
    mat = np.array([[j["cross_nmse_db"][model][f"{i}->{kk}"]
                     for kk in ks] for i in ks])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mat, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(ks)), [f"k={k}" for k in ks])
    ax.set_yticks(range(len(ks)), [f"k={k}" for k in ks])
    fig.colorbar(im, label="NMSE (dB)")
    ax.set_xlabel("tested on dataset_k")
    ax.set_ylabel("trained on dataset_k")
    ax.set_title("PKGFormer: cross-horizon NMSE")
    fig.tight_layout()
    fig.savefig("runs_per_k/figures/cross_PKGFormer.png", dpi=150)
    plt.close(fig)
    print("[ok] cross_PKGFormer.png")


def gen_speed_train():
    j = load("runs_speed_train/results_speed_train.json")
    tr = [int(s) for s in j["config"]["train_speeds"]]
    te = [int(s) for s in j["config"]["test_speeds"]]
    mix = j.get("mixed_speed", {})
    mix_kgr = [mix["kgr_frame5"][str(s)] for s in te] if mix else [np.nan] * len(te)
    mix_ker = [mix["ker_frame5"][str(s)] for s in te] if mix else [np.nan] * len(te)
    mix_nmse = [mix["nmse_db"][str(s)] for s in te] if mix else [np.nan] * len(te)

    nmse = np.array([[j["cross_nmse_db"][str(si)][str(sj)] for sj in te] for si in tr])
    ker = np.array([[j["cross_ker_frame5"][str(si)][str(sj)] for sj in te] for si in tr])
    kgr = np.array([[j["cross_kgr_frame5"][str(si)][str(sj)] for sj in te] for si in tr])

    cmap = plt.get_cmap("plasma")
    for short, mat, mixv, ylab, pct in [
        ("nmse", nmse, mix_nmse, "NMSE (dB)", False),
        ("ker", ker, mix_ker, "KER", False),
        ("kgr", kgr, mix_kgr, "KGR", True),
    ]:
        fig, ax = plt.subplots(figsize=(12, 8))
        for i, s in enumerate(tr):
            ax.plot(te, mat[i], marker="o", ms=5, lw=1.8,
                    color=cmap(i / (len(tr) - 1)), label=f"per-speed {s}")
        ax.plot(te, mixv, marker="s", ms=8, lw=3.5, ls="--",
                color="black", label="MIXED-speed")
        ax.set_xticks(te)
        ax.set_xlabel("tested speed (km/h)", fontsize=13)
        ax.set_ylabel(ylab, fontsize=13)
        if pct:
            pct_axes(ax)
        ax.grid(alpha=.3)
        ax.legend(ncol=3, fontsize=9, loc="best")
        fig.tight_layout()
        out = f"runs_speed_train/figures/speedtrain_lines_{short}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("[ok]", out)
        if short in ("nmse", "ker"):
            row_labels = ["mixed-speed"] + [f"per-speed {s}" for s in tr]
            full = np.vstack([mixv, mat])
            fig, ax = plt.subplots(figsize=(10.5, 8.5))
            im = ax.imshow(full, cmap="viridis_r", aspect="auto")
            ax.set_xticks(range(len(te)), [str(s) for s in te], rotation=45)
            ax.set_yticks(range(len(row_labels)), row_labels)
            ax.axhline(0.5, color="red", lw=1.5, ls="--")
            fig.colorbar(im, label=ylab)
            ax.set_xlabel("tested speed (km/h)")
            ax.set_ylabel("trained speed (km/h)")
            fig.tight_layout()
            out = f"runs_speed_train/figures/speedtrain_heatmap_{short}.png"
            fig.savefig(out, dpi=150)
            plt.close(fig)
            print("[ok]", out)

    # diag
    diag = [te.index(s) for s in tr if s in te]
    diag_s = [s for s in tr if s in te]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].plot(diag_s, [nmse[tr.index(s), te.index(s)] for s in diag_s],
                 marker="o", color="tab:red", lw=2, label="per-speed (diag)")
    axes[0].plot(diag_s, [mix_nmse[te.index(s)] for s in diag_s],
                 marker="s", color="tab:blue", lw=2, ls="--", label="mixed")
    axes[0].set_ylabel("NMSE (dB)")
    axes[1].plot(diag_s, [ker[tr.index(s), te.index(s)] for s in diag_s],
                 marker="o", color="tab:red", lw=2, label="per-speed (diag)")
    axes[1].plot(diag_s, [mix_ker[te.index(s)] for s in diag_s],
                 marker="s", color="tab:blue", lw=2, ls="--", label="mixed")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("KER")
    axes[2].plot(diag_s, [kgr[tr.index(s), te.index(s)] for s in diag_s],
                 marker="o", color="tab:red", lw=2, label="per-speed (diag)")
    axes[2].plot(diag_s, [mix_kgr[te.index(s)] for s in diag_s],
                 marker="s", color="tab:blue", lw=2, ls="--", label="mixed")
    axes[2].set_ylabel("KGR")
    pct_axes(axes[2])
    for ax in axes:
        ax.set_xticks(diag_s[::2])
        ax.set_xlabel("speed (km/h)")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("runs_speed_train/figures/speedtrain_diag.png", dpi=150)
    plt.close(fig)
    print("[ok] speedtrain_diag.png")


def gen_pkg():
    j = load("runs_transformer_pkg/figures/results.json")
    snrs = j["snrs"]
    bits = [int(b) for b in j["bits"]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for b in bits:
        c = f"C{bits.index(b)}"
        ax[0].plot(snrs, j["ker"][str(b)], marker="o", color=c, label=f"{b} bit(s)/comp")
        ax[1].plot(snrs, j["kgr"][str(b)], marker="o", color=c, label=f"{b} bit(s)/comp")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("SNR (dB)")
    ax[0].set_ylabel("KER")
    ax[1].set_xlabel("SNR (dB)")
    ax[1].set_ylabel("KGR")
    pct_axes(ax[1])
    for a in ax:
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    fig.suptitle("PKGFormer")
    fig.tight_layout()
    fig.savefig("runs_transformer_pkg/figures/transformer_fig10_ker_kgr.png", dpi=150)
    plt.close(fig)
    print("[ok] transformer_fig10_ker_kgr.png")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(snrs, j["nvd"]["alice_bob_raw"], marker="o", color="tab:green", label="Alice-Bob (raw)")
    ax.plot(snrs, j["nvd"]["alice_bob_mapped"], marker=">", color="tab:orange", label="Alice-Bob (after PKGFormer)")
    ax.plot(snrs, j["nvd"]["eve_bob"], marker="<", color="tab:red", label="Eve-Bob")
    ax.set_yscale("log")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("NVD")
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("runs_transformer_pkg/figures/transformer_fig12_nvd.png", dpi=150)
    plt.close(fig)
    print("[ok] transformer_fig12_nvd.png")


def gen_nist():
    j = load("runs_transformer_pkg/figures/transformer_nist_randomness.json")
    names = list(j["tests"])
    vals = [j["tests"][n]["pass_ratio"] for n in names]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(names, vals, color="tab:blue")
    ax.axhline(0.99, color="tab:red", ls="--", lw=1, label="0.99 reference")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Pass ratio")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.grid(alpha=.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("runs_transformer_pkg/figures/transformer_nist_randomness.png", dpi=150)
    plt.close(fig)
    print("[ok] transformer_nist_randomness.png")


def main():
    jobs = [
        ("ant", lambda: gen_test_suite("ant_test", "bs_antennas", logx=True)),
        ("freq", lambda: gen_test_suite("freq_test", "separations_mhz")),
        ("snr", lambda: gen_test_suite("snr_test", "snrs_db")),
        ("speed", lambda: gen_test_suite("speed_test", "speeds_kmh")),
        ("bench", gen_bench),
        ("per_k", gen_per_k),
        ("speed_train", gen_speed_train),
        ("pkg", gen_pkg),
        ("nist", gen_nist),
    ]
    for name, fn in jobs:
        try:
            fn()
        except FileNotFoundError as e:
            print(f"[skip] {name}: {e.filename}")
    print("done - all figures regenerated with PKGFormer")


if __name__ == "__main__":
    main()
