@echo off
rem Sablon bazli senaryolar (rapordaki ornek top-10 tablosu icin).
rem 1) configs\demo_scenarios.json sablonlarina uyan birer musteri secer (yalniz egitim penceresi, t_dat <= train_end).
rem 2) Her fotografin FashionCLIP aday listesini o musteriler icin kaskadla siralar (scripts\hybrid_demo.py).
rem 3) Rapor tablosunu yazar: urun tipi ve renk; musteri ve urun kimligi yok.
rem Gerekenler: data\hm\transactions_train.csv, data\hm\articles.csv (baska yerdeyse: set HM_DATA=D:\irs_proje)
rem             outputs\candidates\*_fashionclip.json (once 7_foto_aday.bat). Tek fotograf icin: set CAND=outputs\candidates\foto2_fashionclip.json
rem Model: varsayilan repurchase (--light, GPU gerekmez, birkac dakika). VBPR icin: set MODEL=vbpr
rem        (data\hm_vectors gerekir, tum egitim verisiyle fit eder, CPU'da uzun surer; ayarlar icin set PARAMS=...\baseline_results.json)
rem DIKKAT: outputs\scenarios\scenario_users.json ve *_cascade_*.json musteri kimligi icerir.
rem         GitHub'a, rapora, WhatsApp'a koyma. Rapora yalniz *_table_*.md / .csv girer.
cd /d "%~dp0"
if not exist logs mkdir logs
if not defined HM_DATA set HM_DATA=data\hm
if not defined MODEL set MODEL=repurchase
if not defined VECTORS set VECTORS=data\hm_vectors
set PATTERN=outputs\candidates\*_fashionclip.json
if defined CAND set PATTERN=%CAND%
if not exist "%HM_DATA%\transactions_train.csv" goto :veri_yok
if not exist "%HM_DATA%\articles.csv" goto :veri_yok
if not exist %PATTERN% goto :aday_yok
set EXTRA=
if /i "%MODEL%"=="repurchase" set EXTRA=--light
if /i "%MODEL%"=="popularity" set EXTRA=--light
if /i "%MODEL%"=="vbpr" set EXTRA=--vectors %VECTORS%
if /i "%MODEL%"=="vbpr" if not exist "%VECTORS%\fashionclip_vectors_fp16.npy" goto :vektor_yok
if defined PARAMS set EXTRA=%EXTRA% --params-from "%PARAMS%"
call .venv\Scripts\activate.bat
set PYTHONUNBUFFERED=1
set LOG=logs\11_senaryolar.log
echo Basladi: %date% %time% model=%MODEL% > %LOG%
echo [1/3] Sablonlara uyan musteriler seciliyor - H^&M dosyasi bir kez okunur, birkac dakika surebilir...
if exist outputs\scenarios\scenario_users.json goto :secili
python scripts\demo_scenarios.py select --data "%HM_DATA%" --out-dir outputs\scenarios >> %LOG% 2>&1 || goto :hata
goto :kaskad
:secili
echo   outputs\scenarios\scenario_users.json zaten var, yeniden secilmiyor. Yeniden secmek icin bu dosyayi sil.
:kaskad
echo [2/3] Kaskad listeleri ve tablolar, model=%MODEL%. Pencereyi kapatma.
for %%f in (%PATTERN%) do (
  echo   %%~nf
  python scripts\hybrid_demo.py --data "%HM_DATA%" --candidates "%%f" --demo-users outputs\scenarios\scenario_users.json --model %MODEL% %EXTRA% --k 12 --out "outputs\scenarios\%%~nf_cascade_%MODEL%.json" >> %LOG% 2>&1 || goto :hata
  python scripts\demo_scenarios.py table --candidates "%%f" --cascade "outputs\scenarios\%%~nf_cascade_%MODEL%.json" --profiles outputs\scenarios\scenario_profiles.json --articles "%HM_DATA%\articles.csv" --out "outputs\scenarios\%%~nf_table_%MODEL%" >> %LOG% 2>&1 || goto :hata
)
echo [3/3] Bitti.
echo BITTI: %date% %time% >> %LOG%
powershell -NoProfile -Command "Get-Content logs\11_senaryolar.log -Tail 25"
echo.
echo BITTI. Tablolar outputs\scenarios\*_table_%MODEL%.md dosyalarinda. Bu pencereyi kapatabilirsin.
pause
exit /b 0
:veri_yok
echo %HM_DATA% klasorunde transactions_train.csv veya articles.csv yok.
echo H^&M dosyalari baska yerdeyse once: set HM_DATA=D:\irs_proje
pause
exit /b 1
:aday_yok
echo %PATTERN% bulunamadi. Once 7_foto_aday.bat ile aday listesini olustur.
pause
exit /b 1
:vektor_yok
echo VBPR icin %VECTORS%\fashionclip_vectors_fp16.npy gerekli. Takim Drive'indaki hm_vectors klasorunu data\hm_vectors olarak koy
echo ya da: set VECTORS=klasorun\yolu
pause
exit /b 1
:hata
echo HATA >> %LOG%
powershell -NoProfile -Command "Get-Content logs\11_senaryolar.log -Tail 20"
echo.
echo HATA olustu. Ayrintilar logs\11_senaryolar.log dosyasinda.
pause
exit /b 1
