@echo off
setlocal
where py >nul 2>&1
if errorlevel 1 goto path_python
py -3 -c "import sys; raise SystemExit(sys.version_info < (3, 11))" >nul 2>&1
if errorlevel 1 goto path_python
py -3 "%~dp0start_zhijuan.py" %*
goto finished

:path_python
python -c "import sys; raise SystemExit(sys.version_info < (3, 11))" >nul 2>&1
if errorlevel 1 goto missing_python
python "%~dp0start_zhijuan.py" %*
goto finished

:missing_python
echo Install Python 3.11 or newer for Windows, then run Start-NovelAGI.cmd again.
cmd /c exit 1

:finished
set "novelagi_exit=%errorlevel%"
if not "%novelagi_exit%"=="0" if not "%novelagi_exit%"=="130" if not defined NOVELAGI_NO_PAUSE pause
exit /b %novelagi_exit%
