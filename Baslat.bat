@echo off
cd /d "%~dp0"
echo Image to 3D STL Maker baslatiliyor...
python main.py
if %errorlevel% neq 0 (
    echo.
    echo HATA: Python yuklu degil ya da bir sorun olustu.
    echo python.exe PATH'te olmali.
    pause
)
