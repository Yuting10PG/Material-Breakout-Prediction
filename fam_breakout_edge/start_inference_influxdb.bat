@echo off
setlocal

REM 在当前目录启动 InfluxDB 实时推理（按 config_inference_influxdb.json）
set SCRIPT_DIR=%~dp0
cd /d %SCRIPT_DIR%

python run_fam_breakout_inference_influxdb.py --config .\config_inference_influxdb.json

echo.
echo Inference stopped.
pause
