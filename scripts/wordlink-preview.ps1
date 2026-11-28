param(
    [string]$Region,
    [ValidateRange(1,65535)][int]$Port = 8765
)
$ErrorActionPreference = 'Stop'
$repoDir = Split-Path $PSScriptRoot -Parent
$stateDir = Join-Path $repoDir '.wordlink-preview'
$previewUrl = "http://127.0.0.1:$Port"
$ocrDir = Join-Path $env:ProgramFiles 'Tesseract-OCR'
if (Test-Path (Join-Path $ocrDir 'tesseract.exe')) { $env:PATH = "$ocrDir;$env:PATH" }
$running = $null
try { $running = Invoke-RestMethod -Uri "$previewUrl/api/status" -TimeoutSec 2 } catch {}
if ($running -and $running.app -ne 'wordlink-preview') {
    throw "Port $Port is occupied by another app. Try -Port 8767."
}
if (-not $running) {
    if (-not $Region -and -not (Test-Path (Join-Path $stateDir 'region.txt'))) {
        throw 'Calibrate first, then run: .\wordlink-preview.cmd -Region "LEFT,TOP,WIDTH,HEIGHT"'
    }
    $venvPython = Join-Path $repoDir '.venv\Scripts\python.exe'
    if (Test-Path $venvPython) { $pythonExe = $venvPython }
    else {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pythonCommand) { throw 'Install Python and the requirements in requirements-wordlink.txt first.' }
        $pythonExe = $pythonCommand.Source
    }
    New-Item -ItemType Directory -Path $stateDir -Force | Out-Null
    $previewArguments = @('-u', '-m', 'wordlink.preview', '--port', $Port, '--state-dir', ('"' + $stateDir + '"'))
    if ($Region) { $previewArguments += @('--region', $Region) }
    $previewProcess = Start-Process -FilePath $pythonExe -ArgumentList $previewArguments -WindowStyle Hidden -WorkingDirectory $repoDir -RedirectStandardOutput (Join-Path $stateDir 'preview.log') -RedirectStandardError (Join-Path $stateDir 'preview-errors.log') -PassThru
    $deadline = (Get-Date).AddSeconds(15)
    do {
        Start-Sleep -Milliseconds 200
        $previewProcess.Refresh()
        if ($previewProcess.HasExited) {
            $errorText = Get-Content (Join-Path $stateDir 'preview-errors.log') -Raw
            throw "Preview failed to start: $errorText"
        }
        try { $running = Invoke-RestMethod -Uri "$previewUrl/api/status" -TimeoutSec 1 } catch {}
    } while (-not $running -and (Get-Date) -lt $deadline)
    if (-not $running) { throw "Preview is still starting. See $stateDir\preview-errors.log" }
}
Start-Process $previewUrl
