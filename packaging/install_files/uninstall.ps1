# Removes Transcriber (the program and its shortcuts). Your recordings, settings and the downloaded speech model are kept;
# Ollama is a separate program - remove it from Windows Settings -> Apps if you no longer want it.
$dest = Join-Path $env:LOCALAPPDATA "Programs\Transcriber"
Get-Process -Name "Transcriber" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
# Transcriber's own Ollama (Settings -> Set up the AI) stops with Transcriber; make sure, in case it was left running
$ai = Join-Path $env:APPDATA "Transcriber\ollama"
Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($ai, [StringComparison]::OrdinalIgnoreCase) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 800
Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "Transcriber" -ErrorAction SilentlyContinue
Remove-Item -Force (Join-Path ([Environment]::GetFolderPath("Desktop")) "Transcriber.lnk") -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force (Join-Path ([Environment]::GetFolderPath("Programs")) "Transcriber") -ErrorAction SilentlyContinue
# the running uninstaller lives inside $dest, so remove the folder from a detached shell after we exit
Start-Process cmd -ArgumentList "/c ping 127.0.0.1 -n 3 >nul & rmdir /s /q `"$dest`"" -WindowStyle Hidden
Write-Host "Transcriber has been removed. Your recordings, settings and Transcriber's own AI engine were kept (delete %APPDATA%\Transcriber to remove them too)."
Write-Host "Ollama, if you installed it, is a separate program: remove it from Windows Settings -> Apps."
Start-Sleep -Seconds 3
