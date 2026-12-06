@echo off
title AI Currency Authenticator - Web Dashboard
echo ========================================================
echo  Starting AI Currency Authentication Web Dashboard
echo  Camera Source:   Uses IP saved in Web Dashboard
echo  Local Dashboard: http://localhost:5000
echo ========================================================
echo.
"%~dp0venv\Scripts\python.exe" "%~dp0dashboard.py" --port 5000
pause
