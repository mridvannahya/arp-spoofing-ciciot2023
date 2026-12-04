@echo off
echo started %date% %time% > "%~dp0bat_log.txt"
cd /d "%~dp0src" >> "%~dp0bat_log.txt" 2>&1
echo cwd %cd% >> "%~dp0bat_log.txt"
if exist "..\..\..\.venv\Scripts\python.exe" (echo venv ok >> "%~dp0bat_log.txt") else (echo venv MISSING >> "%~dp0bat_log.txt")
echo Revizyon analizleri calisiyor. Bu pencereyi kapatmayin.
"..\..\..\.venv\Scripts\python.exe" run_revision_local.py >> "%~dp0bat_log.txt" 2>&1
echo exit %errorlevel% >> "%~dp0bat_log.txt"
echo Bitti.
pause
