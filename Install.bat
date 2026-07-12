@echo off
title Face Recognition - Installer

echo ============================================
echo   Face Recognition - Installer
echo ============================================
echo.

echo [1/5] Checking Python 3.11...
py -3.11 --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11 not found!
    echo Please download from:
    echo https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
    echo Check "Add python.exe to PATH" during install.
    pause
    exit /b 1
)
py -3.11 --version
echo [OK] Python 3.11 found.
echo.

echo [2/5] Removing old dlib...
py -3.11 -m pip uninstall dlib dlib-bin face-recognition face-recognition-models -y >nul 2>&1
echo [OK] Done.
echo.

echo [3/5] Updating pip...
py -3.11 -m pip install --upgrade pip >nul 2>&1
echo [OK] Done.
echo.

echo [4/5] Installing libraries (this may take a few minutes)...
echo       - numpy
py -3.11 -m pip install "numpy<2.0" >nul 2>&1
echo       - opencv-python
py -3.11 -m pip install opencv-python >nul 2>&1
echo       - onnxruntime
py -3.11 -m pip install onnxruntime >nul 2>&1
echo       - insightface
py -3.11 -m pip install insightface >nul 2>&1
echo [OK] Done.
echo.

echo [5/5] Testing installation...
py -3.11 -c "import cv2, numpy, onnxruntime, insightface; print('[OK] All libraries imported successfully')"
if errorlevel 1 (
    echo [ERROR] Something went wrong. Please check the error above.
    pause
    exit /b 1
)

echo.
echo ============================================
echo   Installation Complete!
echo   Run the program with:
echo     py -3.11 face.py
echo ============================================
echo.
pause
