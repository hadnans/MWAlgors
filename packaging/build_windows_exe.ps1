<#
.SYNOPSIS
    Build the standalone Windows desktop executable for mwi_lab using PyInstaller.
#>
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Push-Location $RootDir
try {
    $Python = Join-Path $RootDir ".venv\Scripts\python.exe"
    if (-not (Test-Path $Python)) {
        $Python = "python"
    }
    Write-Host "Checking PyInstaller..."
    & $Python -m pip show pyinstaller | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Installing PyInstaller..."
        & $Python -m pip install pyinstaller
    }
    Write-Host "Building mwi_lab.exe via packaging/mwi_lab.spec..."
    & $Python -m PyInstaller --noconfirm --clean packaging\mwi_lab.spec
    Write-Host "Done! Executable folder located at: $RootDir\dist\mwi_lab\mwi_lab.exe"
}
finally {
    Pop-Location
}
