@echo off
setlocal

REM 在当前目录启动在线推理（按 config_inference.json）
set SCRIPT_DIR=%~dp0
cd /d %SCRIPT_DIR%

python run_fam_breakout_inference.py --config .\config_inference.json

echo.
echo Inference stopped.
pause
