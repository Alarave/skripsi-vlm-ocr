@echo off
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
set EXITCODE=%ERRORLEVEL%
echo.
if %EXITCODE% EQU 0 (
    echo [DONE] Eksekusi selesai. Kirim folder outputs/ (terutama run_summary.json dan outputs/executed/) ke pemilik repo.
) else (
    echo [ERROR] Eksekusi gagal (kode %EXITCODE%). Cek pesan error di atas atau buka repo ini dengan Gemini.
)
pause
exit /b %EXITCODE%
