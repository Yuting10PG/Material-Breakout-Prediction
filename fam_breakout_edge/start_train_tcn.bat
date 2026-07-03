@echo off
setlocal

REM 在当前目录训练 TCN 断裂预测模型（需已安装依赖）
set SCRIPT_DIR=%~dp0
cd /d %SCRIPT_DIR%

python train_fam_breakout_tcn.py --input ..\20260106_merged_labeled_data.csv --out-dir .\artifacts

echo.
echo TCN training finished.
pause
