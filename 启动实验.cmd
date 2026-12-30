@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || goto badpath
set "PREV_CP="
for /f "tokens=2 delims=:" %%G in ('chcp') do set "PREV_CP=%%G"
chcp 65001 >nul
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto ready
set "PY=py"
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 goto py312
set "PY=python"
python -c "import sys;sys.exit(sys.version_info[:2] < (3,10))" >nul 2>&1
if not errorlevel 1 goto ready
echo Python 3.12 is required. See README.md for installation.
pause
set "RC=1"
goto done
:py312
set "EXTRA=-3.12"
goto launch
:ready
set "EXTRA="
:launch
if not "%~1"=="" goto cli
"%PY%" %EXTRA% -B -X utf8 -u launcher.py
set "RC=%errorlevel%"
if "%RC%"=="0" goto done
echo The menu could not start. Check Python and README.md.
pause
goto done
:cli
"%PY%" %EXTRA% -B -X utf8 -u run.py %*
set "RC=%errorlevel%"
:done
if defined PREV_CP chcp %PREV_CP% >nul
popd
exit /b %RC%
:badpath
echo Cannot open the project directory.
pause
exit /b 1
