@echo off
rem Save the report in Word, then double-click this file: new PDF, new zip.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\export_report_pdf.ps1
if errorlevel 1 goto failed
python scripts\package_v11.py
if errorlevel 1 goto failed
echo.
echo DONE. Upload this file: submission\I2RS_2627F_TermProject_b_v1.1.zip
if not "%1"=="nopause" pause
exit /b 0
:failed
echo.
echo NOT FINISHED. The zip was not updated; read the message above.
if not "%1"=="nopause" pause
exit /b 1
