@echo off
cd /d "%~dp0"
call .\.venv\Scripts\activate.bat
python application\dashboard.py 8089
pause
