@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" run app.py
) else (
    echo Virtual environment not found. Please follow README.md installation steps.
    pause
)
