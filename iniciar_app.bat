@echo off
cd /d "%~dp0"
pip install -r requirements_app.txt >nul 2>&1
start "" pythonw app_contador.py
