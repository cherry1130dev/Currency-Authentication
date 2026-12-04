@echo off
title AI Currency Authenticator - Desktop HUD
echo ========================================================
echo  Starting AI Currency Authenticator Desktop HUD
echo  ESP32-CAM Source: http://192.168.4.1:81/stream
echo ========================================================
echo.
"%~dp0venv\Scripts\python.exe" "%~dp0app.py" --source esp32 --url http://192.168.4.1:81/stream
pause
