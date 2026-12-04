@echo off
title AI Currency Authenticator - Web Dashboard
echo ========================================================
echo  Starting AI Currency Authentication Web Dashboard
echo  ESP32-CAM Source: http://192.168.4.1:81/stream
echo  Local Dashboard:  http://localhost:5000
echo ========================================================
echo.
"%~dp0venv\Scripts\python.exe" "%~dp0dashboard.py" --source esp32 --url http://192.168.4.1:81/stream --port 5000
pause
