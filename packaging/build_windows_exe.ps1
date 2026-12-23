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
    Write-Host "Building MWI_Lab.exe via packaging/mwi_lab.spec..."
    & $Python -m PyInstaller --noconfirm --clean packaging\mwi_lab.spec
    Write-Host "Done! Executable located at: $RootDir\dist\MWI_Lab.exe"
}
finally {
    Pop-Location
}
