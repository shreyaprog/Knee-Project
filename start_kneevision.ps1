$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $root '.venv\Scripts\python.exe'
$dedicatedPython = Join-Path $root '.kneevision-venv\Scripts\python.exe'
$pythonExe = $null
if ($env:VIRTUAL_ENV -and (Test-Path (Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe'))) {
    $pythonExe = Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe'
} elseif (Test-Path $venvPython) {
    $pythonExe = $venvPython
} elseif (Test-Path $dedicatedPython) {
    $pythonExe = $dedicatedPython
} else {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) { & py -3.11 -m venv (Join-Path $root '.kneevision-venv'); $pythonExe = $dedicatedPython }
    else { throw 'Python 3.11 is required. Install Python 3.11, then rerun this script.' }
}
if (-not (Test-Path $pythonExe)) { throw 'Could not create the KneeVision Python environment.' }
& $pythonExe -m pip install -r (Join-Path $root 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed. Check the pip error above.' }
$npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $npm) { throw 'Node.js and npm are required for the frontend.' }
if (-not (Test-Path (Join-Path $root 'web\node_modules'))) {
    Push-Location (Join-Path $root 'web')
    try { & npm.cmd install; if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' } }
    finally { Pop-Location }
}
Start-Process -FilePath $pythonExe -ArgumentList @('-m','uvicorn','api:app','--host','127.0.0.1','--port','8000') -WorkingDirectory $root -WindowStyle Hidden
Start-Sleep -Seconds 2
Start-Process -FilePath 'npm.cmd' -ArgumentList @('run','dev') -WorkingDirectory (Join-Path $root 'web') -WindowStyle Hidden
Start-Sleep -Seconds 3
Start-Process 'http://127.0.0.1:5173'
Write-Host 'KneeVision 3D is starting at http://127.0.0.1:5173'
