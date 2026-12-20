@echo off
rem RQ1 kurulum: Python sanal ortami + PyTorch (CUDA 12.6) + diger paketler.
rem Ayrintilar logs\1_kurulum.log dosyasina yazilir.
cd /d "%~dp0"
if not exist logs mkdir logs
set LOG=logs\1_kurulum.log
echo Kurulum basladi: %date% %time% > %LOG%
echo [1/4] Python sanal ortami hazirlaniyor...
if not exist .venv\Scripts\python.exe py -3.13 -m venv .venv >> %LOG% 2>&1
if not exist .venv\Scripts\python.exe python -m venv .venv >> %LOG% 2>&1
if not exist .venv\Scripts\python.exe goto :hata
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip >> %LOG% 2>&1
echo [2/4] PyTorch (CUDA 12.6) indiriliyor ve kuruluyor - yaklasik 2.5-3 GB, birkac dakika surebilir...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 >> %LOG% 2>&1 || goto :hata
echo [3/4] Diger paketler kuruluyor...
pip install -r requirements-rq1.txt >> %LOG% 2>&1 || goto :hata
echo [4/4] Kontrol ediliyor...
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.version.cuda, torch.__version__)" >> %LOG% 2>&1
python -c "import faiss; print('faiss', faiss.__version__)" >> %LOG% 2>&1 || echo faiss yok - arama NumPy ile yapilacak >> %LOG%
python -m pytest -q tests\test_rq1_retrieval.py tests\test_deepfashion.py >> %LOG% 2>&1
echo KURULUM BITTI >> %LOG%
echo.
echo KURULUM BITTI. Bu pencereyi kapatabilirsin.
pause
exit /b 0
:hata
echo HATA >> %LOG%
echo.
echo HATA olustu. Claude'a haber ver; ayrintilar logs\1_kurulum.log dosyasinda.
pause
exit /b 1
