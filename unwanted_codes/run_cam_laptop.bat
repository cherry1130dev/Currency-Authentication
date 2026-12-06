@echo off
title AI Currency Authenticator - Laptop Webcam
echo ========================================================
echo  Starting AI Currency Authenticator with Laptop Webcam
echo ========================================================
echo.
"%~dp0venv\Scripts\python.exe" "%~dp0app.py" --source laptop
pause
