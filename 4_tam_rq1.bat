@echo off
rem RQ1 tam kosu: 47.434 sorgu, 11.312 galeri goruntusu, CLIP ve FashionCLIP, hazir kutu kirpimlari.
cd /d "%~dp0"
if not exist logs mkdir logs
call .venv\Scripts\activate.bat
set PYTHONUNBUFFERED=1
echo Calisiyor... Pencereyi kapatma.
python scripts\rq1_retrieval.py --data data\deepfashion --crop gt --num-workers 2 > logs\4_tam.log 2>&1
powershell -NoProfile -Command "Get-Content logs\4_tam.log -Tail 12"
echo.
echo BITTI. Bu pencereyi kapatabilirsin.
pause
