@echo off
title AI Currency Authenticator - ESP32-CAM Stream
echo ========================================================
echo  Starting AI Currency Authenticator with ESP32-CAM
echo  Stream URL: http://192.168.4.1:81/stream
echo ========================================================
echo.
"%~dp0venv\Scripts\python.exe" "%~dp0app.py" --source esp32 --url http://192.168.4.1:81/stream
pause
