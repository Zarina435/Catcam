@echo off
cd /d "%~dp0"

py -3.14 --version >nul 2>&1
if errorlevel 1 (
    echo Installing Python 3.14, required by MediaPipe...
    py install 3.14
    if errorlevel 1 goto :failed
)

if not exist ".venv\Scripts\python.exe" (
    py -3.14 -m venv .venv
    if errorlevel 1 goto :failed
)

".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

if not exist "holistic_landmarker.task" (
    echo Downloading the face, hand, and pose model...
    curl.exe --fail --location --output "holistic_landmarker.task.part" "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task"
    if errorlevel 1 (
        if exist "holistic_landmarker.task.part" del /q "holistic_landmarker.task.part"
        goto :failed
    )
    move /y "holistic_landmarker.task.part" "holistic_landmarker.task" >nul
    if errorlevel 1 goto :failed
)

echo Setup complete. Starting CatCam...
exit /b 0

:failed
echo.
echo Could not set up CatCam. See the error above.
pause
exit /b 1
