@echo off
setlocal
cd /d "%~dp0"
set "workbench_python=%USERPROFILE%\miniconda3\envs\concrete-yolov10\python.exe"
if not exist "%workbench_python%" (
    echo Python environment concrete-yolov10 was not found.
    pause
    exit /b 1
)
"%workbench_python%" -X utf8 -c "import flask, scipy"
if errorlevel 1 (
    echo Install the workbench dependencies with:
    echo "%workbench_python%" -m pip install -r requirements-workbench.txt
    pause
    exit /b 1
)
"%workbench_python%" -X utf8 -m road_workbench.server %*
if errorlevel 1 pause
