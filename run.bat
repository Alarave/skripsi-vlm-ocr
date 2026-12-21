@echo off
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
set EXITCODE=%ERRORLEVEL%
echo.
if %EXITCODE% EQU 0 (
    echo [DONE] Eksekusi selesai. Kirim file hasil_skripsi_vlm_ocr_*.zip ke pemilik repo via Google Drive.
) else (
    echo [ERROR] Eksekusi gagal (kode %EXITCODE%). Cek outputs\logs\ dan file hasil_skripsi_vlm_ocr_*.zip.
)
pause
exit /b %EXITCODE%
