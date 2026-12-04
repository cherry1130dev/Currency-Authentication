@echo off
title AI Currency Authenticator - Train Binary Model
echo ========================================================
echo  AI Currency Authenticator - Binary Classifier Training
echo  Architecture: MobileNetV2 Transfer Learning
echo  Device: CPU (Intel Core 5)
echo ========================================================
echo.
"%~dp0venv\Scripts\python.exe" "%~dp0train_binary.py"
echo.
pause
