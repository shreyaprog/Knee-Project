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
$bones = @('femur', 'tibia')
$missingBones = @()
foreach ($bone in $bones) {
    if (-not (Test-Path (Join-Path $root "data\models\${bone}_ssm.npz"))) {
        $missingBones += $bone
    }
}
if ($missingBones.Count -gt 0) {
    foreach ($bone in $missingBones) {
        $candidate = Join-Path $root "outputs\reports\anatomical_ssm\provisional_models\${bone}_ssm_candidate.npz"
        if (-not (Test-Path $candidate)) {
            throw "Cannot restore the $bone SSM: cached candidate is missing at $candidate."
        }
    }
    $processedFiles = @(
        (Join-Path $root 'data\processed\anatomical_variation\femur_registered_shapes.npz'),
        (Join-Path $root 'data\processed\anatomical_variation\femur_subject_metadata.json'),
        (Join-Path $root 'data\processed\anatomical_variation\tibia_registered_shapes.npz'),
        (Join-Path $root 'data\processed\anatomical_variation\tibia_subject_metadata.json')
    )
    $missingProcessed = @($processedFiles | Where-Object { -not (Test-Path $_) })
    if ($missingProcessed.Count -gt 0) {
        $inpDir = Join-Path $root 'data\raw\anatomical_variation\registered_models\INP'
        $metadataDir = Join-Path $root 'data\raw\anatomical_variation\metadata'
        if (-not (Test-Path $inpDir) -or -not (Test-Path $metadataDir)) {
            throw "SSM files are missing and the registered anatomical dataset is not present. Restore the authorized dataset under data\raw\anatomical_variation, then rerun this script."
        }
        Write-Host 'Regenerating processed coordinate datasets from the restored source meshes. This can take several minutes.'
        & $pythonExe (Join-Path $root 'scripts\prepare_anatomical_ssm.py') --stage coordinate-data
        if ($LASTEXITCODE -ne 0) { throw 'Coordinate dataset generation failed. Review the error above.' }
    }
    Write-Host 'Restoring missing coordinate-only SSM files from the cached candidates.'
    & $pythonExe (Join-Path $root 'scripts\finalize_anatomical_ssm.py')
    if ($LASTEXITCODE -ne 0) { throw 'SSM restoration failed. Review the error above.' }
    foreach ($bone in $bones) {
        if (-not (Test-Path (Join-Path $root "data\models\${bone}_ssm.npz"))) {
            throw "SSM restoration completed without creating data\models\${bone}_ssm.npz."
        }
    }
    Write-Host 'SSM files are available. Physical X-ray reconstruction still requires verified coordinates and camera calibration.'
} else {
    Write-Host 'Both local SSM files are present.'
}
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
