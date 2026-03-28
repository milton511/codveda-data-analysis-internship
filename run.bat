@echo off
echo ========================================
echo Codveda Data Analysis System
echo ========================================
echo.
echo Starting server...
echo.

cd /d C:\Users\mohik\Desktop\codveda-data-analysis-internship

if not exist "src\app.py" (
    echo ERROR: src\app.py not found!
    echo Please make sure all files are in the correct location.
    pause
    exit /b 1
)

python src\app.py

pause