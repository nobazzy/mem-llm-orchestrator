$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location (Join-Path $ScriptDir "mem_v3")
.\.venv\Scripts\python.exe application\dashboard.py 8089
