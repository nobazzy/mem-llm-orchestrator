$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir
.\.venv\Scripts\python.exe application\dashboard.py 8089
