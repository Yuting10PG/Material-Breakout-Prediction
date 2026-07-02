@echo off
setlocal

REM 在当前目录训练模型（需已安装依赖）
set SCRIPT_DIR=%~dp0
cd /d %SCRIPT_DIR%

python train_fam_breakout_model.py --input ..\20260106_merged_labeled_data.csv --out-dir .\artifacts

echo.
echo Training finished.
pause
