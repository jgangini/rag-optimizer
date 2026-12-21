[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

function Invoke-NativeStep {
    param(
        [Parameter(Mandatory)] [string] $Command,
        [Parameter(Mandatory)] [string[]] $Arguments
    )

    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Command $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

Push-Location $root
try {
    $graphReport = Join-Path $root 'graphify-out\GRAPH_REPORT.md'
    if (Test-Path -LiteralPath $graphReport) {
        Get-Content -LiteralPath $graphReport -Raw | Out-Null
        Write-Host 'Graphify report loaded.'
    }

    if (-not (Get-Command sentrux -ErrorAction SilentlyContinue)) {
        throw 'sentrux is required for architecture preflight but is not available.'
    }

    Invoke-NativeStep sentrux @('gate', '--save', '.')
    Invoke-NativeStep sentrux @('check', '.')
}
finally {
    Pop-Location
}
