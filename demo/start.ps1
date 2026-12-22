param([string]$Python = "python")
Set-Location $PSScriptRoot
& $Python -B app.py
exit $LASTEXITCODE
