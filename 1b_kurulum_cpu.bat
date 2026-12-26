@echo off
rem RQ1 kurulum, GPU olmayan bilgisayar icin: Python sanal ortami + PyTorch (yalniz CPU) + diger paketler.
rem GPU varsa 1_kurulum.bat kullan. Ayrintilar logs\1b_kurulum_cpu.log dosyasina yazilir.
cd /d "%~dp0"
if not exist logs mkdir logs
set LOG=logs\1b_kurulum_cpu.log
echo Kurulum basladi: %date% %time% > %LOG%
echo [1/4] Python sanal ortami hazirlaniyor...
if not exist .venv\Scripts\python.exe py -3.13 -m venv .venv >> %LOG% 2>&1
if not exist .venv\Scripts\python.exe python -m venv .venv >> %LOG% 2>&1
if not exist .venv\Scripts\python.exe goto :hata
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip >> %LOG% 2>&1
echo [2/4] PyTorch - yalniz CPU - kuruluyor...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu >> %LOG% 2>&1 || goto :hata
echo [3/4] Diger paketler kuruluyor...
pip install -r requirements.txt >> %LOG% 2>&1 || goto :yedek
goto :rq1
:yedek
echo UYARI: requirements.txt tam kurulamadi - implicit olmadan ALS/BPR calismaz, repurchase ve VBPR calisir >> %LOG%
echo   UYARI: implicit kurulamadi, ALS/BPR calismaz. Ayrinti logda.
pip install scipy PyYAML pytest >> %LOG% 2>&1 || goto :hata
:rq1
pip install -r requirements-rq1.txt >> %LOG% 2>&1 || goto :hata
echo [4/4] Kontrol ediliyor...
python -c "import torch; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available())"
python -c "import torch; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available())" >> %LOG% 2>&1
python -c "import faiss; print('faiss', faiss.__version__)" >> %LOG% 2>&1 || echo faiss yok - arama NumPy ile yapilacak >> %LOG%
python -m pytest -q tests\test_rq1_retrieval.py tests\test_demo_scenarios.py >> %LOG% 2>&1
echo KURULUM BITTI >> %LOG%
echo.
echo KURULUM BITTI. Modeller ilk calistirmada indirilir, toplam yaklasik 2 GB. Bu pencereyi kapatabilirsin.
pause
exit /b 0
:hata
echo HATA >> %LOG%
powershell -NoProfile -Command "Get-Content logs\1b_kurulum_cpu.log -Tail 20"
echo.
echo HATA olustu. Ayrintilar logs\1b_kurulum_cpu.log dosyasinda.
pause
exit /b 1
