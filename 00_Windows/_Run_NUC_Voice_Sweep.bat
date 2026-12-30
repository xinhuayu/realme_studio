@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
call "%~dp0_env.bat"
if not defined REALME_ENV (
  echo RealMe environment missing. Run 1_Install.bat first.
  pause
  exit /b 1
)
echo Short Studio voice comparisons. Close the Studio server and keep this computer idle.
"%REALME_ENV%\python.exe" -u 03_App\voice_sweep.py %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo FAILED. See the error above and the private results folder.
if "%~1"=="" pause
exit /b %RC%
