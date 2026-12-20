@echo off
rem Ayni 200 goruntude dedektor, fp16 (daha hizli olabilir). Kutular fp32 denemesiyle karsilastirilacak.
cd /d "%~dp0"
if not exist logs mkdir logs
call .venv\Scripts\activate.bat
set PYTHONUNBUFFERED=1
echo Calisiyor... Pencereyi kapatma.
python scripts\rq1_detect.py --data data\deepfashion --side queries --limit 200 --fp16 > logs\5b_dedektor_fp16_deneme.log 2>&1
powershell -NoProfile -Command "Select-String -Path logs\5b_dedektor_fp16_deneme.log -Pattern 'done in','share_with_box','Error','error' | ForEach-Object { $_.Line }"
echo.
echo BITTI. Bu pencereyi kapatabilirsin.
pause
