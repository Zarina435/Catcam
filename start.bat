@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" goto :setup
if not exist "holistic_landmarker.task" goto :setup
".venv\Scripts\python.exe" -c "import cv2, mediapipe, PIL" >nul 2>&1
if errorlevel 1 goto :setup
goto :launch

:setup
echo Setting up CatCam...
call setup.bat
if errorlevel 1 exit /b 1

:launch
start "" ".venv\Scripts\pythonw.exe" "%~dp0app.pyw"
