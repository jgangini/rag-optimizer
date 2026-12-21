[CmdletBinding()]
param(
    [ValidateSet('5x50', '500x5000')]
    [string] $Fixture = '5x50',
    [int] $TimeoutSeconds = 900,
    [switch] $SkipBuild
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$baseUrl = 'http://127.0.0.1:8080/api'
$fixtureName = "enterprise-rag-bench-$Fixture.zip"
$fixturePath = Join-Path $root "data\\corpus\\$fixtureName"
$projectName = "EnterpriseRAG Bench $Fixture"

function Test-OpenAiKey {
    if ($env:OPENAI_API_KEY) {
        return $true
    }
    $envFile = Join-Path $root '.env'
    if (-not (Test-Path -LiteralPath $envFile)) {
        return $false
    }
    return [bool](Get-Content -LiteralPath $envFile | Where-Object {
        $_ -match '^\s*OPENAI_API_KEY\s*=\s*\S+'
    } | Select-Object -First 1)
}

function Wait-Job {
    param([Parameter(Mandatory)] [string] $JobId)

    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    do {
        $job = Invoke-RestMethod -Method Get -Uri "$baseUrl/jobs/$JobId"
        if ($job.status -eq 'completed') {
            return
        }
        if ($job.status -in @('failed', 'cancelled', 'incomplete')) {
            throw "Job $JobId ended with $($job.status): $($job.error)"
        }
        Start-Sleep -Seconds 1
    } while ((Get-Date) -lt $deadline)
    throw "Timed out waiting for job $JobId"
}

if (-not (Test-OpenAiKey)) {
    throw 'OPENAI_API_KEY is required for the real OpenAI Browser fixture.'
}
if (-not (Test-Path -LiteralPath $fixturePath)) {
    throw "Fixture not found: $fixturePath. Run scripts/build_sample_zip.py first."
}

Push-Location $root
try {
    if ($SkipBuild) {
        docker compose -f docker/compose.yaml up --detach
    }
    else {
        docker compose -f docker/compose.yaml up --build --detach
    }
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    do {
        try {
            $health = Invoke-RestMethod -Method Get -Uri "$baseUrl/health"
            if ($health.status -eq 'ok') {
                break
            }
        }
        catch {
            Start-Sleep -Seconds 1
        }
    } while ((Get-Date) -lt $deadline)
    if (-not $health -or $health.status -ne 'ok') {
        throw 'The Docker application did not become healthy.'
    }

    $project = Invoke-RestMethod -Method Get -Uri "$baseUrl/projects" |
        Where-Object { $_.name -eq $projectName } |
        Select-Object -First 1
    if (-not $project) {
        $importArgs = @{
            Method = 'Post'
            Uri = "$baseUrl/projects/import?name=$([uri]::EscapeDataString($projectName))"
            ContentType = 'application/zip'
            InFile = $fixturePath
        }
        $imported = Invoke-RestMethod @importArgs
        Wait-Job -JobId $imported.job_id
        $project = Invoke-RestMethod -Method Get -Uri "$baseUrl/projects/$($imported.project.id)"
    }

    if (-not $project.openai_dense_ready) {
        $indexArgs = @{
            Method = 'Post'
            Uri = "$baseUrl/projects/$($project.id)/index"
            ContentType = 'application/json'
            Body = (@{ dense = $false; openai_dense = $true; force = $false } | ConvertTo-Json)
        }
        $index = Invoke-RestMethod @indexArgs
        Wait-Job -JobId $index.job_id
        $project = Invoke-RestMethod -Method Get -Uri "$baseUrl/projects/$($project.id)"
    }
    if (-not $project.openai_dense_ready) {
        throw 'The real OpenAI dense index was not created.'
    }
    [pscustomobject]@{
        ProjectId = $project.id
        ProjectName = $project.name
        Fixture = $fixtureName
        OpenAIDenseReady = $project.openai_dense_ready
    } | Format-List
}
finally {
    Pop-Location
}
