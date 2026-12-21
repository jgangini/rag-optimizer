[CmdletBinding()]
param(
    [switch] $NoBrowser
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$composeFile = Join-Path $root 'docker\compose.yaml'

function Test-DockerDaemon {
    & docker info --format '{{.ServerVersion}}' *> $null
    return $LASTEXITCODE -eq 0
}

function Invoke-Docker {
    param([Parameter(Mandatory)] [string[]] $Arguments)

    & docker @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "docker $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw 'Docker CLI is required but is not available on PATH.'
}

if (-not (Test-DockerDaemon)) {
    # ponytail: auto-start only the standard Windows Docker Desktop install; other engines must already be running.
    $dockerDesktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
    if (-not (Test-Path -LiteralPath $dockerDesktop)) {
        throw 'Docker is not running and Docker Desktop was not found in its default location.'
    }

    Write-Host 'Starting Docker Desktop...'
    Start-Process -FilePath $dockerDesktop -WindowStyle Hidden
    $dockerDeadline = (Get-Date).AddMinutes(2)
    while ((Get-Date) -lt $dockerDeadline -and -not (Test-DockerDaemon)) {
        Start-Sleep -Seconds 2
    }
    if (-not (Test-DockerDaemon)) {
        throw 'Docker did not become ready within two minutes.'
    }
}

$compose = @('compose', '--project-name', 'rag-calibrator', '--file', $composeFile)
Invoke-Docker ($compose + @('version'))
Invoke-Docker ($compose + @('up', '--build', '--detach', '--remove-orphans', '--wait', '--wait-timeout', '300'))

$publishedLines = & docker @compose port frontend 80
$portExitCode = $LASTEXITCODE
$published = $publishedLines | Select-Object -First 1
if ($portExitCode -ne 0 -or $published -notmatch ':(\d+)$') {
    throw 'Docker started, but the frontend published port could not be determined.'
}

$url = "http://127.0.0.1:$($Matches[1])"
$webDeadline = (Get-Date).AddMinutes(1)
do {
    try {
        $response = Invoke-WebRequest -UseBasicParsing -Uri "$url/api/health" -TimeoutSec 5
        if ($response.StatusCode -eq 200) {
            break
        }
    }
    catch {
        Start-Sleep -Seconds 2
    }
} while ((Get-Date) -lt $webDeadline)

if (-not $response -or $response.StatusCode -ne 200) {
    throw "RAG Calibrator did not become reachable at $url."
}

Write-Host "RAG Calibrator is ready at $url"
if (-not $NoBrowser) {
    Start-Process -FilePath $url
}
