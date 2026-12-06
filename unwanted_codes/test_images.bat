@echo off
title AI Currency Authenticator - Test Image Suite
echo ========================================================
echo  AI Currency Authenticator - Test Image Suite
echo  Running AI evaluation across all test images...
echo ========================================================
echo.
"%~dp0venv\Scripts\python.exe" "%~dp0test_image.py" --dir "%~dp0test_images"
echo.
echo ========================================================
echo  Testing complete! Check the 'test_images\output' folder
echo  to view the visual annotated detection images.
echo ========================================================
echo.
pause
