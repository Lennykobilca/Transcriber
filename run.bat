@echo off
rem Starts Transcriber from source (no console window). Uses .\.venv if it exists, else ..\voice\.venv (VoiceDeck's), else the system Python.
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" ( start "" ".venv\Scripts\pythonw.exe" -m transcriber & exit /b )
if exist "..\voice\.venv\Scripts\pythonw.exe" ( start "" "..\voice\.venv\Scripts\pythonw.exe" -m transcriber & exit /b )
start "" pythonw -m transcriber
