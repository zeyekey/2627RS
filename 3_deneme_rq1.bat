@echo off
rem RQ1 deneme kosusu: ilk 500 sorgu, tum galeri, CLIP ve FashionCLIP.
rem Ilk seferde iki model indirilir (~1.2 GB). Ayrintilar logs\3_deneme.log dosyasinda.
cd /d "%~dp0"
if not exist logs mkdir logs
call .venv\Scripts\activate.bat
set PYTHONUNBUFFERED=1
echo Calisiyor... ilk seferde modeller indirildigi icin 5-15 dakika surebilir. Pencereyi kapatma.
python scripts\rq1_retrieval.py --data data\deepfashion --crop gt --limit-queries 500 --num-workers 2 > logs\3_deneme.log 2>&1
powershell -NoProfile -Command "Get-Content logs\3_deneme.log -Tail 12"
echo.
echo BITTI. Bu pencereyi kapatabilirsin.
pause
