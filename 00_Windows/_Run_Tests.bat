@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0.." || exit /b 1
call "%~dp0_env.bat"
if not defined REALME_ENV (
  echo RealMe Python not found. Run 1_Install.bat first.
  pause
  exit /b 1
)
echo Running tests once. Live output is also saved in tests.log.
"%REALME_ENV%\python.exe" 03_App\run_tests.py --log tests.log %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo Review tests.log for failed, skipped or crashed suites.
if "%~1"=="" pause
exit /b %RC%
