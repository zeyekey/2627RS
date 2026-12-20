@echo off
rem Kendi fotograflarindan HM aday listesi (B is akisi, photo_to_candidates).
rem Fotograflari data\fotolar klasorune koy (jpg, jpeg, png, webp). Fotograflar bilgisayardan cikmaz.
rem Her fotograf icin outputs\candidates klasorune FashionCLIP ve CLIP sonuclari (JSON) yazilir.
cd /d "%~dp0"
if not exist logs mkdir logs
if not exist data\fotolar mkdir data\fotolar
setlocal enabledelayedexpansion
set PHOTOS=
for %%f in (data\fotolar\*.jpg data\fotolar\*.jpeg data\fotolar\*.png data\fotolar\*.webp) do set PHOTOS=!PHOTOS! "%%f"
if "!PHOTOS!"=="" goto :bos
set ARTICLES=
if exist data\hm\articles.csv set ARTICLES=--articles data\hm\articles.csv
call .venv\Scripts\activate.bat
set PYTHONUNBUFFERED=1
set LOG=logs\7_foto_aday.log
echo Basladi: %date% %time% > %LOG%
echo [1/2] FashionCLIP ile aday arama... Pencereyi kapatma.
python scripts\photo_to_candidates.py --photo !PHOTOS! --vectors data\hm_vectors --encoder fashionclip --k 100 --show 10 !ARTICLES! >> %LOG% 2>&1 || goto :hata
echo [2/2] CLIP ile aday arama...
python scripts\photo_to_candidates.py --photo !PHOTOS! --vectors data\hm_vectors --encoder clip --k 100 --show 10 !ARTICLES! >> %LOG% 2>&1 || goto :hata
echo BITTI: %date% %time% >> %LOG%
powershell -NoProfile -Command "Get-Content logs\7_foto_aday.log -Tail 30"
echo.
echo BITTI. Sonuclar outputs\candidates klasorunde. Bu pencereyi kapatabilirsin.
pause
exit /b 0
:bos
echo data\fotolar klasorunde fotograf yok. Once fotograflari oraya koy (jpg, jpeg, png, webp).
pause
exit /b 1
:hata
echo HATA >> %LOG%
powershell -NoProfile -Command "Get-Content logs\7_foto_aday.log -Tail 20"
echo.
echo HATA olustu. Claude'a haber ver; ayrintilar logs\7_foto_aday.log dosyasinda.
pause
exit /b 1
