@echo off
rem DENEME: her kiyafet parcasi icin ayri aday listesi (degerlendirilmedi, ekipte tartismak icin).
rem Fotograflar data\fotolar klasorunden okunur; sonuclar outputs\candidates_parca klasorune yazilir.
cd /d "%~dp0"
if not exist logs mkdir logs
setlocal enabledelayedexpansion
set PHOTOS=
for %%f in (data\fotolar\*.jpg data\fotolar\*.jpeg data\fotolar\*.png data\fotolar\*.webp) do set PHOTOS=!PHOTOS! "%%f"
if "!PHOTOS!"=="" goto :bos
call .venv\Scripts\activate.bat
set PYTHONUNBUFFERED=1
set LOG=logs\8_foto_aday_parca.log
echo Basladi: %date% %time% > %LOG%
echo [1/2] FashionCLIP, parca basina liste... Pencereyi kapatma.
python scripts\deneme_parca_aday.py --photo !PHOTOS! --vectors data\hm_vectors --encoder fashionclip --k 100 --show 10 >> %LOG% 2>&1 || goto :hata
echo [2/2] CLIP, parca basina liste...
python scripts\deneme_parca_aday.py --photo !PHOTOS! --vectors data\hm_vectors --encoder clip --k 100 --show 10 >> %LOG% 2>&1 || goto :hata
echo BITTI: %date% %time% >> %LOG%
echo.
echo BITTI. Sonuclar outputs\candidates_parca klasorunde. Bu pencereyi kapatabilirsin.
pause
exit /b 0
:bos
echo data\fotolar klasorunde fotograf yok.
pause
exit /b 1
:hata
echo HATA >> %LOG%
powershell -NoProfile -Command "Get-Content logs\8_foto_aday_parca.log -Tail 20"
echo.
echo HATA olustu. Claude'a haber ver; ayrintilar logs\8_foto_aday_parca.log dosyasinda.
pause
exit /b 1
