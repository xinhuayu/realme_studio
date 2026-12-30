@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
call "%~dp0_env.bat"
if not defined REALME_ENV (
  echo RealMe environment missing. Run 1_Install.bat first.
  pause
  exit /b 1
)
if "%~1"=="" echo Choose 1-19 for one Studio session. For automated short tests use _Run_NUC_Voice_Sweep.bat.
"%REALME_ENV%\python.exe" 03_App\voice_profiles.py %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" if "%~1"=="" pause
exit /b %RC%
