@echo off
setlocal
cd /d "%~dp0"

set "DASHBOARD_PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%DASHBOARD_PYTHON%" (
    python -m venv .venv
    if errorlevel 1 goto setup_failed
)

"%DASHBOARD_PYTHON%" -m pip install -r ..\requirement.txt
if errorlevel 1 goto setup_failed

"%DASHBOARD_PYTHON%" -m streamlit run app.py --server.headless false --server.port 8502
if errorlevel 1 goto launch_failed
goto done

:setup_failed
echo.
echo Setup could not finish. Check your internet connection and Python installation,
echo then try opening start_dashboard.bat again.
pause
exit /b 1

:launch_failed
echo.
echo The dashboard could not start. Check the message above and try again.
pause
exit /b 1

:done
endlocal
