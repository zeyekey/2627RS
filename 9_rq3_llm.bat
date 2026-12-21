@echo off
rem RQ3: Qwen3-4B (4-bit) ile 200 H&M dogrulama haftasi urunu icin aciklama uret, dogrula, ozetle.
rem Ilk calistirmada model (~8 GB) indirilir. Ayrintilar logs\9_rq3_llm.log dosyasinda.
cd /d "%~dp0"
if not exist logs mkdir logs
set LOG=logs\9_rq3_llm.log
echo Basladi: %date% %time% > %LOG%
if not exist .venv\Scripts\python.exe (echo Once 1_kurulum.bat calistirilmali. & pause & exit /b 1)
call .venv\Scripts\activate.bat
echo [1/4] RQ3 paketleri kuruluyor...
pip install transformers accelerate bitsandbytes pyyaml pandas >> %LOG% 2>&1 || goto :hata
echo [2/4] Model deneme calismasi (3 sentetik urun)...
python scripts\rq3_smoke_model.py --model-config configs\rq3_model_local.yaml >> %LOG% 2>&1 || goto :hata
echo [3/4] 200 urun icin aciklama uretiliyor (10-30 dakika)...
python scripts\run_rq3.py --data data --out outputs\rq3\val_llm --period validation --n 200 --seed 42 --unit article --generator hf --model-config configs\rq3_model_local.yaml --note "LLM run, Qwen3-4B 4-bit, validation week, verifier after description-cue fix" >> %LOG% 2>&1 || goto :hata
echo [4/4] Ozet reports\rq3_llm.json dosyasina yaziliyor...
python scripts\rq3_export_summary.py --run outputs\rq3\val_llm --label llm_qwen3_4b --out reports\rq3_llm.json >> %LOG% 2>&1 || goto :hata
echo BITTI >> %LOG%
echo.
echo BITTI. Denetim sayfasi: outputs\rq3\val_llm\audit_template.csv
pause
exit /b 0
:hata
echo HATA >> %LOG%
echo HATA - ayrinti: %LOG%
pause
exit /b 1
