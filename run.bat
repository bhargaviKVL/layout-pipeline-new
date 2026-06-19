@echo off
REM Crime Article Filter - drag a file/folder onto this .bat, or run from a terminal.
setlocal
set PY="C:\Users\yesho\OneDrive\Desktop\work\venv_layoutparser\Scripts\python.exe"
cd /d "%~dp0"

if "%~1"=="" (
  set /p INPUT="Enter path to image / folder / PDF: "
) else (
  set INPUT=%~1
)

%PY% crime_filter.py "%INPUT%" --out crime_articles
echo.
echo Done. Results are in: %~dp0crime_articles
pause
