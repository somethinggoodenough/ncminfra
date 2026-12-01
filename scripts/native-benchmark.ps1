param(
    [ValidateSet('Setup', 'Preflight', 'Check', 'Quality', 'E2E', 'Profile', 'Report')]
    [string]$Phase = 'Preflight',
    [ValidateSet('wmt14', 'xsum', 'lm1b-small')]
    [string[]]$Tasks = @('wmt14'),
    [int]$BudgetSeconds = 7200,
    [switch]$WithScorer,
    [string]$Output,
    [string[]]$InputRuns
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
Push-Location $repo
try {
    $python = Join-Path $repo '.venv-native/Scripts/python.exe'
    $env:PYTHONUTF8 = '1'
    $env:TOKENIZERS_PARALLELISM = 'false'
    if ($Phase -eq 'Setup') {
        & git submodule update --init upstream/ncm-native
        if ($LASTEXITCODE -ne 0) { throw 'Official submodule initialization failed' }
        if (!(Test-Path $python)) {
            & py -3.11 -m venv .venv-native
            if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 environment creation failed' }
        }
        & $python -m pip install torch==2.6.0+cu118 --index-url https://download.pytorch.org/whl/cu118
        if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed' }
        & $python -m pip install -r benchmarks/requirements-native.txt
        if ($LASTEXITCODE -ne 0) { throw 'Benchmark dependency installation failed' }
        $prepareArgs = @('-m', 'benchmarks.native', 'prepare', '--tasks', ($Tasks -join ','), '--download')
        if ($WithScorer) { $prepareArgs += '--with-scorer' }
        & $python @prepareArgs
        if ($LASTEXITCODE -ne 0) { throw 'Pinned asset preparation failed' }
        New-Item -ItemType Directory -Force .cache/native-environment | Out-Null
        & $python -m pip freeze | Out-File -Encoding utf8 .cache/native-environment/requirements-frozen.txt
        if ($LASTEXITCODE -ne 0) { throw 'Dependency snapshot failed' }
        Write-Host 'Setup complete. Run Preflight, then Check on this machine.'
        return
    }
    if (!(Test-Path $python)) { throw 'Run -Phase Setup first.' }
    if (!$Output) {
        $Output = Join-Path $repo ('reports/raw/native/' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff') + '-' + $Phase.ToLower())
    }
    if ($Phase -eq 'Report') {
        if (!$InputRuns) { throw 'Report requires -InputRuns (one or more run directories).' }
        & $python -m benchmarks.native report --input @InputRuns --output $Output
        if ($LASTEXITCODE -ne 0) { throw 'Report generation failed' }
        return
    }
    if ($BudgetSeconds -lt 1) { throw 'BudgetSeconds must be positive' }
    New-Item -ItemType Directory -Path $Output -ErrorAction Stop | Out-Null
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    foreach ($task in $Tasks) {
        $remaining = $BudgetSeconds - [int][Math]::Ceiling($clock.Elapsed.TotalSeconds)
        if ($remaining -le 0) { throw 'Run budget exhausted; partial results are preserved.' }
        $taskOut = Join-Path $Output $task
        $runArgs = @('-m', 'benchmarks.native', $Phase.ToLower(), '--task', $task,
                     '--output', $taskOut, '--budget-seconds', "$remaining")
        & $python @runArgs
        if ($LASTEXITCODE -ne 0) { throw "Task $task failed; inspect $taskOut" }
        if ($Phase -eq 'Quality') {
            $matrix = Get-Content -Raw (Join-Path $taskOut 'matrix.json') | ConvertFrom-Json
            foreach ($cell in $matrix.cells) {
                if ($cell.status -ne 'GENERATED') { continue }
                $remaining = $BudgetSeconds - [int][Math]::Ceiling($clock.Elapsed.TotalSeconds)
                if ($remaining -le 0) { throw 'Scoring budget exhausted; generated samples are preserved.' }
                $cellDir = Join-Path $taskOut $cell.directory
                & $python -m benchmarks.native score --input $cellDir --output (Join-Path $cellDir 'score') --budget-seconds $remaining
                if ($LASTEXITCODE -ne 0) { throw "Scoring failed: $cellDir" }
            }
        }
    }
    Write-Host "Completed $Phase in $([int]$clock.Elapsed.TotalSeconds)s. Results: $Output"
} finally {
    Pop-Location
}
