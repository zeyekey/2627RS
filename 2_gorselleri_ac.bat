@echo off
rem img-001.zip icinden RQ1 test goruntulerini (58.746 adet) data\deepfashion\img altina acar.
rem Sifreyi sen yazarsin; ekranda gorunmez, hicbir yere kaydedilmez.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Once 1_kurulum.bat calistirilmali.
  pause
  exit /b 1
)
.venv\Scripts\python.exe scripts\unzip_deepfashion.py --zip "..\img-001.zip" --data data\deepfashion
echo.
pause
