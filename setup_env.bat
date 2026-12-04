@echo off
title AI Currency Authenticator - Automatic Environment Setup
setlocal enabledelayedexpansion

echo ==============================================================================
echo   AI SMART CURRENCY AUTHENTICATOR - AUTOMATIC ENVIRONMENT SETUP
echo ==============================================================================
echo.

:: 1. Check if Python is installed
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not detected in your system PATH!
    echo.
    echo Please install Python 3.10 or 3.11 (64-bit) from:
    echo   https://www.python.org/downloads/
    echo.
    echo CRITICAL: During Python installation, make sure to check:
    echo   [X] "Add python.exe to PATH"
    echo.
    pause
    exit /b 1
)

echo [STEP 1/4] Found Python installation:
python --version
echo.

:: 2. Create virtual environment if it doesn't exist
if not exist "%~dp0venv\Scripts\python.exe" (
    echo [STEP 2/4] Creating virtual environment (venv)...
    python -m venv "%~dp0venv"
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Failed to create virtual environment!
        pause
        exit /b 1
    )
    echo  -> Virtual environment created successfully.
) else (
    echo [STEP 2/4] Existing virtual environment found.
)
echo.

:: 3. Upgrade pip & Install requirements
echo [STEP 3/4] Installing required libraries from requirements.txt...
echo (This may take a few minutes depending on your internet connection)
echo.
"%~dp0venv\Scripts\python.exe" -m pip install --upgrade pip
"%~dp0venv\Scripts\pip.exe" install -r "%~dp0requirements.txt"
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to install all dependencies. Please check your internet connection.
    pause
    exit /b 1
)
echo.

:: 4. Verify installation
echo [STEP 4/4] Verifying library installation...
"%~dp0venv\Scripts\python.exe" -c "import cv2, tensorflow, flask, requests, numpy, PIL; print('  -> [VERIFIED] All core libraries loaded successfully!')"
if %ERRORLEVEL% NEQ 0 (
    echo [WARNING] One or more libraries failed to verify. Please check error output above.
) else (
    echo.
    echo ==============================================================================
    echo  [SUCCESS] Environment setup complete!
    echo  You can now run the system:
    echo    - Double-click 'test_images.bat' to test sample currency images offline
    echo    - Double-click 'run_dashboard.bat' for the Web Dashboard (http://localhost:5000)
    echo    - Double-click 'run_app.bat' for the Desktop HUD window
    echo ==============================================================================
)
echo.
pause
