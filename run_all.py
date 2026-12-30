"""
ONE-CLICK full pipeline: force-retrain every model and regenerate every
figure. Continues even if a step fails; prints a final summary.

Run:  D:\\anaconda\\envs\\Multienvorment\\python.exe run_all.py
(or double-click run_all.bat)

All 9 models (models.py): PKGFormer (proposed, learnable queries),
Transformer (standard Vaswani encoder-decoder, autoregressive),
FNN, KGNet (paper), CNN, LSTM, CNNLSTM, GRU, RNN.

Steps 1 and 9 use --force-train: existing checkpoints are ignored and the
models are trained from scratch. All other steps reuse the freshly trained
checkpoints produced within this same run.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

STEPS = [
    ("benchmark (8 models x 5 horizons, FULL RETRAIN)",
     ["run_benchmark.py", "--force-train"]),
    ("benchmark KER/KGR", ["kerkgr.py"]),
    ("per-horizon k (proposed)", ["run_per_k.py"]),
    ("per-horizon figures", ["plot_frames_together.py"]),
    ("antenna test", ["run_ant_test.py"]),
    ("frequency test", ["run_freq_test.py"]),
    ("SNR test", ["run_snr_test.py"]),
    ("speed test", ["run_speed_test.py"]),
    ("speed-train (FULL RETRAIN)", ["run_speed_train.py", "--force-train"]),
    ("PKG figs 10/12", ["plot_pkg_figures_transformer.py", "--n-test", "1500"]),
    ("NIST randomness", ["test_randomness_transformer.py", "--n-test", "2000",
                         "--bits", "2"]),
]


def main():
    results = []
    print(f"[setup] python = {PY}")
    print(f"[setup] cwd    = {HERE}")
    print(f"[setup] {len(STEPS)} steps - full retrain - continues on failure\n",
          flush=True)
    for name, args in STEPS:
        print("\n" + "=" * 64, flush=True)
        print(f">>> {name}: {' '.join(args)}", flush=True)
        print("=" * 64, flush=True)
        t0 = time.time()
        ok = False
        try:
            r = subprocess.run([PY, *args], cwd=str(HERE))
            ok = (r.returncode == 0)
            if not ok:
                print(f"[WARN] exit code {r.returncode}", flush=True)
        except Exception as e:
            print(f"[ERROR] {e}", flush=True)
        dt = time.time() - t0
        print(f"<<< {name}: {'OK' if ok else 'FAILED'} ({dt / 60:.1f} min)",
              flush=True)
        results.append((name, ok, dt))

    print("\n" + "=" * 64 + "\nSUMMARY\n" + "=" * 64)
    for name, ok, dt in results:
        print(f"  {'OK    ' if ok else 'FAILED'}  {dt / 60:6.1f} min  {name}")
    failed = [n for n, ok, _ in results if not ok]
    print("\nAll steps finished - every figure regenerated." if not failed
          else f"\n{len(failed)} step(s) failed: {', '.join(failed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
