@echo off
rem Sablon bazli senaryolar (rapordaki ornek top-10 tablosu icin).
rem 1) configs\demo_scenarios.json sablonlarina uyan birer musteri secer (yalniz egitim penceresi, t_dat <= train_end).
rem 2) Her fotografin FashionCLIP aday listesini o musteriler icin kaskadla siralar (scripts\hybrid_demo.py).
rem 3) Rapor tablosunu yazar: urun tipi ve renk; musteri ve urun kimligi yok.
rem Gerekenler: H&M transactions_train.csv ve articles.csv (data\hm, data ve bir ust klasorde aranir; baska yerdeyse: set HM_DATA=klasorun\yolu)
rem             outputs\candidates\*_fashionclip.json (once 7_foto_aday.bat). Tek fotograf icin: set CAND=outputs\candidates\foto2_fashionclip.json
rem Model: varsayilan VBPR (rapordaki kaskad VBPR skoruyla siralar). Secilmis ayarlar configs\demo_tuned_params.json'dan gelir.
rem        VBPR tum egitim verisiyle fit eder: NVIDIA GPU varsa dakikalar, yoksa saatler surebilir. Vektor klasoru gerekir.
rem        Hizli deneme icin: set MODEL=repurchase (GPU ve vektor gerekmez, birkac dakika).
rem DIKKAT: outputs\scenarios\scenario_users.json ve *_cascade_*.json musteri kimligi icerir.
rem         GitHub'a, rapora, WhatsApp'a koyma. Rapora yalniz *_table_*.md / .csv girer.
cd /d "%~dp0"
if not exist logs mkdir logs
if not defined HM_DATA if exist data\hm\transactions_train.csv set HM_DATA=data\hm
if not defined HM_DATA if exist data\transactions_train.csv set HM_DATA=data
if not defined HM_DATA if exist ..\transactions_train.csv set HM_DATA=..
if not defined HM_DATA set HM_DATA=data\hm
if not defined MODEL set MODEL=vbpr
if not defined PARAMS set PARAMS=configs\demo_tuned_params.json
if not defined VECTORS if exist data\hm_vectors\fashionclip_vectors_fp16.npy set VECTORS=data\hm_vectors
if not defined VECTORS if exist data\hm_vectors\hm_vectors\fashionclip_vectors_fp16.npy set VECTORS=data\hm_vectors\hm_vectors
if not defined VECTORS if exist data\2627RS_hm_vectors\fashionclip_vectors_fp16.npy set VECTORS=data\2627RS_hm_vectors
if not defined VECTORS if exist data\2627RS_hm_vectors\hm_vectors\fashionclip_vectors_fp16.npy set VECTORS=data\2627RS_hm_vectors\hm_vectors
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
if exist "%PARAMS%" set EXTRA=%EXTRA% --params-from "%PARAMS%"
if not defined VENV set VENV=.venv
if not exist "%VENV%\Scripts\activate.bat" goto :venv_yok
call "%VENV%\Scripts\activate.bat"
python -c "import scipy, yaml" 2>nul || pip install scipy PyYAML >> logs\11_senaryolar_pip.log 2>&1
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
echo [2/3] Kaskad listeleri ve tablolar, model=%MODEL%. VBPR ise uzun surebilir, pencereyi kapatma.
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
echo H^&M Kaggle klasorunun yolunu ver, ornek: set HM_DATA=C:\Users\ADIN\Downloads\h-and-m-personalized-fashion-recommendations
pause
exit /b 1
:aday_yok
echo %PATTERN% bulunamadi. Once 7_foto_aday.bat ile aday listesini olustur.
pause
exit /b 1
:vektor_yok
echo VBPR icin %VECTORS%\fashionclip_vectors_fp16.npy gerekli. Takim Drive'indaki hm_vectors klasorunu data\hm_vectors olarak koy
echo ya da: set VECTORS=klasorun\yolu   Vektorsuz hizli deneme: set MODEL=repurchase
pause
exit /b 1
:venv_yok
echo %VENV%\Scripts\activate.bat yok. Once 1_kurulum.bat calistir ya da baska klasordeki ortami ver: set VENV=..\2627RS_rq1\.venv
pause
exit /b 1
:hata
echo HATA >> %LOG%
powershell -NoProfile -Command "Get-Content logs\11_senaryolar.log -Tail 20"
echo.
echo HATA olustu. Ayrintilar logs\11_senaryolar.log dosyasinda.
pause
exit /b 1
