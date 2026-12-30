@echo off
cd /d "C:\Users\Admin\Desktop\PythonProject3\MIMOSPEED"
set KMP_DUPLICATE_LIB_OK=TRUE
set PY=D:\anaconda\envs\Multienvorment\python.exe

echo ============================================================
echo  FULL PIPELINE - PKGFormer + original Transformer baseline
echo  (force retrain all 9 models, regenerate every figure)
echo ============================================================

"%PY%" run_benchmark.py --force-train
"%PY%" kerkgr.py
"%PY%" run_per_k.py
"%PY%" plot_frames_together.py
"%PY%" run_ant_test.py
"%PY%" run_freq_test.py
"%PY%" run_snr_test.py
"%PY%" run_speed_test.py
"%PY%" run_speed_train.py --force-train
"%PY%" plot_pkg_figures_transformer.py --n-test 1500
"%PY%" test_randomness_transformer.py --n-test 2000 --bits 2

echo.
echo ============================================================
echo  DONE - all figures regenerated with PKGFormer + Transformer
echo ============================================================
pause >nul
