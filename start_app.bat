@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
rem Open the app after the model has had time to load
start "" cmd /c "timeout /t 25 >nul & start http://127.0.0.1:5001"
python backend.py
pause