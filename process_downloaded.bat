@echo off
title AI Currency Authenticator - Process Downloaded Notes
echo ========================================================
echo  AI Currency Authenticator - Dual-Sided Note Processor
echo  Splitting Front and Back from downloaded notes...
echo ========================================================
echo.
"%~dp0venv\Scripts\python.exe" "%~dp0process_downloaded_notes.py"
echo.
pause
