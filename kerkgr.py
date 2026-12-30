"""
Evaluate KER and KGR using an ALREADY COMPLETED benchmark run.

No training is performed. This script:
  1. Loads the saved model checkpoints from runs_bench/ckpt/.
  2. Reuses the original test split and measured DL CSI.
  3. Runs prediction only.
  4. Quantizes predicted CSI (Alice) and measured CSI (Bob).
  5. Adds KER/KGR to runs_bench/results_benchmark.json.
  6. Creates KER and KGR per-frame plots.

Place this file in the SAME directory as your original run_benchmark.py,
then run:
    python evaluate_ker_kgr.py
"""

import json

import numpy as np
import torch

import keybits as K
import run_benchmark as B


BITS_RE = 2  # Bits per real/imaginary component; 2 bits = 4 levels


# ============================================================ KER and KGR
ker_kgr_per_frame = K.ker_kgr_per_frame  # shared GDQG implementation


# ============================================================ checkpoint I/O
def load_trained_model(model_name):
    """Load one existing k=5 checkpoint without performing any training."""
    checkpoint_name = (
        f"{model_name.replace('(', '').replace(')', '')}"
        f"_k{B.HORIZON_MAX}.pt"
    )
    checkpoint_path = B.CKPT_DIR / checkpoint_name

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run the original benchmark first."
        )

    model = B.make_model(model_name, B.HORIZON_MAX).to(B.DEVICE)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=B.DEVICE,
        weights_only=False,
    )

    state_dict = checkpoint.get("best_state") or checkpoint.get("model")
    if state_dict is None:
        raise KeyError(f"No model state found in {checkpoint_path}")

    model.load_state_dict(state_dict)
    model.eval()
    return model


# ============================================================ evaluation
def main():
    if not B.RESULTS.exists():
        raise FileNotFoundError(
            f"Benchmark results not found: {B.RESULTS}\n"
            "Run the original benchmark first."
        )

    B.FIG_DIR.mkdir(parents=True, exist_ok=True)
    B.ensure_positions()

    # Reuse exactly the same data split and position normalization as training.
    positions = np.load(B.POS_FILE)
    train_idx, _, test_idx = B.get_split()
    B.PosNorm.fit(positions, train_idx)
    pos_test = B.PosNorm.get(positions, test_idx)

    # Independently measured target DL CSI: [N, 5, A, K].
    measured_dl_csi = np.asarray(B.dl5_mm()[test_idx])

    ker_results = {}
    kgr_results = {}

    for model_name in B.MODEL_NAMES:
        print(f"\nEvaluating {model_name} (prediction only)...", flush=True)
        model = load_trained_model(model_name)

        predicted_dl_csi = B.predict_horizon(
            model,
            B.HORIZON_MAX,
            test_idx,
            pos_test,
            horizon=B.HORIZON_MAX,
        )

        ker, kgr = ker_kgr_per_frame(
            predicted_dl_csi,
            measured_dl_csi,
            bits=BITS_RE,
        )
        ker_results[model_name] = ker
        kgr_results[model_name] = kgr

        for frame in range(len(ker)):
            print(
                f"  Frame {frame + 1}: "
                f"KER = {ker[frame]:.6f}, "
                f"KGR = {kgr[frame]:.2f} %"
            )

        del model, predicted_dl_csi
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Preserve all existing NMSE/history results and append PKG metrics.
    results = json.loads(B.RESULTS.read_text())
    results.setdefault("config", {})["bits_re"] = BITS_RE
    results["ker_per_frame_ds5"] = ker_results
    results["kgr_per_frame_ds5"] = kgr_results
    B.RESULTS.write_text(json.dumps(results, indent=2))

    # Use the original benchmark plotting style.
    B.fig_per_frame(
        ker_results,
        "bench_ker_per_frame.png",
        "KER",
    )
    B.fig_per_frame(
        kgr_results,
        "bench_kgr_per_frame.png",
        "KGR",
        percent=True,
    )

    print(f"\nUpdated results: {B.RESULTS}")
    print(f"KER plot: {B.FIG_DIR / 'bench_ker_per_frame.png'}")
    print(f"KGR plot: {B.FIG_DIR / 'bench_kgr_per_frame.png'}")


if __name__ == "__main__":
    main()