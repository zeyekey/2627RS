@echo off
rem RQ1 dedektor denemesi: ilk 200 sorgu goruntusunde Grounding DINO (tiny).
rem Ilk calismada model indirilir (~700 MB). Recall@K hesaplanmaz; sadece hiz ve kutu orani.
cd /d "%~dp0"
if not exist logs mkdir logs
call .venv\Scripts\activate.bat
set PYTHONUNBUFFERED=1
echo Calisiyor... Pencereyi kapatma.
python -m pytest -q tests\test_rq1_detect.py tests\test_rq1_multicrop.py > logs\5_dedektor_deneme.log 2>&1
python scripts\rq1_detect.py --data data\deepfashion --side queries --limit 200 >> logs\5_dedektor_deneme.log 2>&1
powershell -NoProfile -Command "Get-Content logs\5_dedektor_deneme.log -Tail 25"
echo.
echo BITTI. Bu pencereyi kapatabilirsin.
pause
