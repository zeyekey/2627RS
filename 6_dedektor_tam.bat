@echo off
rem RQ1 dedektor tam kosu: 47.434 sorgu + 11.312 magaza goruntusu, sonra iki dedektor kosulu ve analiz.
rem Uzun surer; bilgisayar prize takili kalsin. Yarida kalirsa bu dosyayi tekrar calistir, kaldigi yerden devam eder.
cd /d "%~dp0"
if not exist logs mkdir logs
call .venv\Scripts\activate.bat
set PYTHONUNBUFFERED=1
set LOG=logs\6_dedektor_tam.log
echo Basladi: %date% %time% >> %LOG%
echo [1/3] Dedektor calisiyor (uzun surer)... Pencereyi kapatma.
python scripts\rq1_detect.py --data data\deepfashion --side both >> %LOG% 2>&1 || goto :hata
echo [2/3] Iki dedektor kosulunda arama...
python scripts\rq1_retrieval.py --data data\deepfashion --crop det --num-workers 2 >> %LOG% 2>&1 || goto :hata
python scripts\rq1_retrieval.py --data data\deepfashion --crop det_both --num-workers 2 >> %LOG% 2>&1 || goto :hata
echo [3/3] Analiz...
python scripts\rq1_analysis.py --data data\deepfashion --crop det >> %LOG% 2>&1 || goto :hata
python scripts\rq1_analysis.py --data data\deepfashion --crop det_both >> %LOG% 2>&1 || goto :hata
echo BITTI: %date% %time% >> %LOG%
powershell -NoProfile -Command "Get-Content logs\6_dedektor_tam.log -Tail 20"
echo.
echo BITTI. Bu pencereyi kapatabilirsin.
pause
exit /b 0
:hata
echo HATA >> %LOG%
powershell -NoProfile -Command "Get-Content logs\6_dedektor_tam.log -Tail 20"
echo.
echo HATA olustu. Claude'a haber ver; ayrintilar logs\6_dedektor_tam.log dosyasinda.
pause
exit /b 1
