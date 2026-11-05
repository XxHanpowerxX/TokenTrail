# Build dist\tokentrail.exe on Windows (Python 3.11+). Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1
$ErrorActionPreference = "Stop"
if (-not (Test-Path .venv)) { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --quiet --upgrade pip
& $py -m pip install --quiet -r poc/requirements.txt pyinstaller
& $py -m unittest discover -s tests -t .
if ($LASTEXITCODE -ne 0) { throw "tests failed" }
& $py -m PyInstaller --noconfirm --clean tokentrail.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
& .\dist\tokentrail.exe --version
(Get-FileHash .\dist\tokentrail.exe -Algorithm SHA256).Hash
Write-Host "Built dist\tokentrail.exe (double-click it, or run it from Command Prompt)."
