@echo off
rem Same as run.bat but keeps a console open so you can see errors.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" ( ".venv\Scripts\python.exe" -m transcriber & pause & exit /b )
if exist "..\voice\.venv\Scripts\python.exe" ( "..\voice\.venv\Scripts\python.exe" -m transcriber & pause & exit /b )
python -m transcriber
pause
