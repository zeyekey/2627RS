@echo off
rem v1.0 raporunu Word ile PDF'e cevirir ve teslim zip'ini olusturur.
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File scripts\docx_to_pdf.ps1 -Docx submission\v1.0\I2RS_2627F_TermProject_b_v1.0.docx || goto :hata
if exist .venv\Scripts\python.exe (call .venv\Scripts\activate.bat)
python scripts\package_v10.py || goto :hata
echo.
echo BITTI: submission\v1.0\I2RS_2627F_TermProject_b_v1.0.pdf ve submission\I2RS_2627F_TermProject_b_v1.0.zip
pause
exit /b 0
:hata
echo HATA
pause
exit /b 1
