"""
Evaluate ONLY the mixed-speed model on the 14 fresh test sets and add its
results to runs_speed_train/results_speed_train.json. Leaves all cross-speed
data untouched. No training.

Run:  python eval_mixed_only.py
"""
import json
from pathlib import Path

import numpy as np
import torch

import config as C
import run_benchmark as rb
from run_speed_test import ker_kgr_per_frame, predict as predict_local

MODEL = "PKGFormer"
TEST_ROOT = Path("./datasets_speed_test")
RESULTS = Path("runs_speed_train/results_speed_train.json")


def main():
    rb.FORCE_RETRAIN = False
    j = json.loads(RESULTS.read_text())
    te = [int(s) for s in j["config"]["test_speeds"]]

    rx_cache = Path("runs_speed_train/rx_positions_cache.npy")
    rx = np.load(rx_cache) if rx_cache.exists() else None
    if rx is None:
        import deepmimo as dm
        ds = dm.load(C.SCENARIO_NAME)
        rx = np.asarray(ds.rx_pos).astype(np.float32)
        np.save(rx_cache, rx)

    # mixed-speed PosNorm from the benchmark training split
    pos_main = np.load(C.LABELS_DIR / "positions.npy")
    tr_idx, _, _ = rb.get_split()
    rb.PosNorm.fit(pos_main, tr_idx)
    mu, sd = rb.PosNorm.mu.copy(), rb.PosNorm.sd.copy()

    ckpt = Path("runs_bench/ckpt") / f"{MODEL}_k5.pt"
    model = rb.make_model(MODEL, 5).to(rb.DEVICE)
    ck = torch.load(ckpt, map_location=rb.DEVICE, weights_only=False)
    model.load_state_dict(ck.get("best_state") or ck["model"])
    model.eval()

    nmse, ker, kgr = [], [], []
    for sj in te:
        d = TEST_ROOT / f"speed_{sj}"
        ul = np.load(d / "ul_history.npy")
        dl = np.load(d / "dataset_5" / "dl_future.npy")
        users = np.load(d / "labels" / "user_indices.npy")
        pos_n = ((rx[users] - mu) / sd).astype(np.float32)
        yhat = predict_local(model, ul, pos_n)
        nmse.append(rb.nmse_lin(yhat, dl))
        k, g = ker_kgr_per_frame(yhat, dl)
        ker.append(k[-1]); kgr.append(g[-1])
        print(f"speed {sj}: NMSE={nmse[-1]:.4f} KER={k[-1]:.4f} KGR={g[-1]:.2f}", flush=True)

    nmse_db = [float(10 * np.log10(v + 1e-12)) for v in nmse]
    j["mixed_speed"] = {
        "nmse_linear": {str(s): float(nmse[i]) for i, s in enumerate(te)},
        "nmse_db": {str(s): nmse_db[i] for i, s in enumerate(te)},
        "ker_frame5": {str(s): float(ker[i]) for i, s in enumerate(te)},
        "kgr_frame5": {str(s): float(kgr[i]) for i, s in enumerate(te)},
    }
    RESULTS.write_text(json.dumps(j, indent=2))
    print("added mixed_speed to", RESULTS)


if __name__ == "__main__":
    main()
