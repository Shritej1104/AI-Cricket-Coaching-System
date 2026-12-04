@echo off
REM Starts the Gradio app at http://127.0.0.1:7860 (needs the model weights, see models\README.md).
cd /d "%~dp0"
set CRICKET_V2_ROOT=%~dp0
set PYTHONPATH=%~dp0src
python -B -m cricket_final.gradio_app
