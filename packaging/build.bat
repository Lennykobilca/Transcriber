@echo off
rem Builds the Windows release: dist\Transcriber\Transcriber.exe  and  release\Transcriber-<version>-win64.zip
setlocal
cd /d "%~dp0.."
set PY=.venv\Scripts\python.exe
if not exist %PY% set PY=..\voice\.venv\Scripts\python.exe
if not exist %PY% set PY=python
%PY% packaging\fetch_bundled.py || goto :err
%PY% packaging\make_icon.py || goto :err
%PY% -m PyInstaller packaging\Transcriber.spec --noconfirm --clean --distpath dist --workpath build || goto :err
%PY% packaging\make_release.py || goto :err
echo.
echo Done. See the release folder.
exit /b 0
:err
echo BUILD FAILED
exit /b 1
