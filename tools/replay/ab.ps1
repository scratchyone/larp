<#
.SYNOPSIS
  Replay A/B (HOME-3144, SCR-1658): one capture, two arms (an engine DLL plus
  env each), N interleaved `larp.exe replay` runs, then `larp replay-diff`
  and tools/replay/abverdict.py.

.DESCRIPTION
  Windows PowerShell 5.1. Run as
    powershell -NoProfile -ExecutionPolicy Bypass -File tools\replay\ab.ps1 -Manifest ab.json

  The manifest (JSON):
    {
      "name": "async-copy",                       // in the output folder's name
      "capture": "C:\\larp\\scratch\\scr1658\\cap1",
      "stub": "C:\\larp\\bin-unified\\larp.exe",   // larp.exe copied into each arm's bin
      "repeats": 5,                               // runs per arm (>= 4 for a verdict at p 0.05)
      "frames": "900:1100",                       // optional: --frames
      "order": "ABAB",                            // ABAB (default) or ABBA
      "timeout_seconds": 300,                     // per run
      "warmup": 1,                                // discarded plays per arm first (caches)
      "out": "C:\\larp\\scratch\\scr1658\\ab",    // optional: parent of <name>-<time>
      "env": { "LARP_GAME_DIR": "...", "LARP_REPLAY_TRIM": "1" },   // both arms
      "files": [ "C:\\larp\\bin-unified\\some.dll" ],               // optional: copied into both bins
      "arms": {
        "A": { "dll": "C:\\...\\larp_engine.dll", "env": {} },
        "B": { "dll": "C:\\...\\larp_engine.dll", "env": { "LARP_OPT_ASYNC_COPY": "1" },
               "files": [] }
      }
    }

  Each arm gets <out>\bin-A, <out>\bin-B: the stub as larp.exe, the arm's DLL
  as larp_engine.dll, its files. Runs go to <out>\runs\<arm>-rNN. Every run
  is its own process (`--repeat 1`); env is the script's own minus secrets,
  plus "env", plus the arm's env (null removes a variable). LARP_SHADER_REPLACE
  defaults to the stub folder's shader-replace\ when that exists. Each arm
  first plays `warmup` times (default 1, not in the verdict) so a changed
  translator or shader set fills the caches before run 1.

  Afterwards (exit codes 0 same, 2 different):
    larp replay-diff runs\A-r01 runs\B-r01          (A vs B)
    larp replay-diff runs\A-r01 runs\A-r02 (B too)  (same-arm determinism)
    larp replay-diff <capture> runs\A-r01 (B too)   (vs the capture's golden/, when it has one)
  then abverdict.py writes summary.md and summary.json (metrics only, no
  game data) into <out>. Pictures and diffs stay in <out> on this machine.

  Stops a run past timeout_seconds, and everything at once if PlayGTAVI.exe
  is running or a run shows a window: by exact PID only.

  Last stdout line: `DONE <out> <verdict>`, or `FAIL <reason>` (a run failed or timed
  out, a stop, bad input). Exit 0 on DONE, 1 on FAIL. A FAIL after the runs still
  writes summary.md and summary.json.
#>
param(
    [Parameter(Mandatory = $true)][string]$Manifest,
    [string]$Out,
    [int]$Repeats = 0,
    [string]$Frames,
    [string]$Python,
    [switch]$NoVerdict
)

Set-StrictMode -Version 2
$ErrorActionPreference = 'Stop'

function Fail([string]$why) {
    Write-Output "FAIL $why"
    exit 1
}

function Get-Field($obj, [string]$name, $default) {
    if ($null -ne $obj -and ($obj.PSObject.Properties.Name -contains $name) -and $null -ne $obj.$name) { return $obj.$name }
    return $default
}

function Get-EnvMap($obj) {
    $map = [ordered]@{}
    if ($null -eq $obj) { return $map }
    foreach ($p in $obj.PSObject.Properties) { $map[$p.Name] = $p.Value }
    return $map
}

function Get-Sha256([string]$path) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant()
}

function Test-Stop {
    # Rachel is playing, or a run shows a window: stop now.
    $game = @(Get-Process -Name 'PlayGTAVI' -ErrorAction SilentlyContinue)
    if ($game.Count -gt 0) { return 'PlayGTAVI.exe is running' }
    return $null
}

# Secrets never reach a run.
$SecretPattern = '(?i)(_API_KEY|_TOKEN|_SECRET|_PASSWORD|SSH_KEY)$'

try {
    $m = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
} catch {
    Fail "manifest $Manifest is not readable JSON: $($_.Exception.Message)"
}

$name = [string](Get-Field $m 'name' 'ab')
$capture = [string](Get-Field $m 'capture' '')
$capture = $capture.TrimEnd('\', '/')
$stub = [string](Get-Field $m 'stub' '')
if ($Repeats -le 0) { $Repeats = [int](Get-Field $m 'repeats' 5) }
if (-not $Frames) { $Frames = [string](Get-Field $m 'frames' '') }
$order = ([string](Get-Field $m 'order' 'ABAB')).ToUpperInvariant()
$timeout = [int](Get-Field $m 'timeout_seconds' 300)
$warmup = [int](Get-Field $m 'warmup' 1)
$common = Get-EnvMap (Get-Field $m 'env' $null)
$commonFiles = @(Get-Field $m 'files' @())
$arms = Get-Field $m 'arms' $null

if (-not $capture -or -not (Test-Path -LiteralPath $capture -PathType Container)) { Fail "capture folder '$capture' not found" }
if (-not $stub -or -not (Test-Path -LiteralPath $stub -PathType Leaf)) { Fail "stub larp.exe '$stub' not found" }
if ($null -eq $arms -or -not ($arms.PSObject.Properties.Name -contains 'A') -or -not ($arms.PSObject.Properties.Name -contains 'B')) { Fail 'manifest needs arms A and B' }
if ($order -ne 'ABAB' -and $order -ne 'ABBA') { Fail "order is ABAB or ABBA, not $order" }
if ($Repeats -lt 1) { Fail 'repeats must be >= 1' }
$why = Test-Stop
if ($why) { Fail $why }

if (-not $Out) {
    $parent = [string](Get-Field $m 'out' 'C:\larp\scratch\scr1658\ab')
    $Out = Join-Path $parent ('{0}-{1}' -f $name, (Get-Date -Format 'yyyyMMdd-HHmmss'))
}
New-Item -ItemType Directory -Force -Path $Out | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Out 'runs') | Out-Null
Copy-Item -LiteralPath $Manifest -Destination (Join-Path $Out 'ab-manifest.json') -Force

# Each arm's bin.
$armInfo = [ordered]@{}
foreach ($arm in 'A', 'B') {
    $a = $arms.$arm
    $dll = [string](Get-Field $a 'dll' '')
    if (-not $dll -or -not (Test-Path -LiteralPath $dll -PathType Leaf)) { Fail "arm $arm`: dll '$dll' not found" }
    $bin = Join-Path $Out "bin-$arm"
    New-Item -ItemType Directory -Force -Path $bin | Out-Null
    Copy-Item -LiteralPath $stub -Destination (Join-Path $bin 'larp.exe') -Force
    Copy-Item -LiteralPath $dll -Destination (Join-Path $bin 'larp_engine.dll') -Force
    $files = @($commonFiles) + @(Get-Field $a 'files' @())
    foreach ($f in $files) {
        if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { Fail "arm $arm`: file '$f' not found" }
        Copy-Item -LiteralPath $f -Destination $bin -Force
    }
    $runEnv = [ordered]@{}
    foreach ($k in $common.Keys) { $runEnv[$k] = $common[$k] }
    $armEnv = Get-EnvMap (Get-Field $a 'env' $null)
    foreach ($k in $armEnv.Keys) { $runEnv[$k] = $armEnv[$k] }
    # Without LARP_SHADER_REPLACE the engine looks beside larp.exe, which in
    # this bin is empty: point it where the stub's own run would look.
    if (-not $runEnv.Contains('LARP_SHADER_REPLACE')) {
        $beside = Join-Path (Split-Path -Parent $stub) 'shader-replace'
        if (Test-Path -LiteralPath $beside -PathType Container) { $runEnv['LARP_SHADER_REPLACE'] = $beside }
    }
    if ($runEnv.Contains('LARP_ENGINE_DLL')) { Fail "arm $arm`: LARP_ENGINE_DLL would bypass the arm's bin; give the DLL as 'dll'" }
    $armInfo[$arm] = [ordered]@{
        bin = $bin
        dll = $dll
        dll_sha256 = Get-Sha256 (Join-Path $bin 'larp_engine.dll')
        stub_sha256 = Get-Sha256 (Join-Path $bin 'larp.exe')
        env = $runEnv
    }
}

# Every variable either arm sets: a run sets its own and removes the rest.
$touched = @($armInfo['A'].env.Keys) + @($armInfo['B'].env.Keys) | Sort-Object -Unique
foreach ($k in @([Environment]::GetEnvironmentVariables('Process').Keys)) {
    if ($k -match $SecretPattern) { [Environment]::SetEnvironmentVariable($k, $null, 'Process') }
}
[Environment]::SetEnvironmentVariable('LARP_ENGINE_DLL', $null, 'Process')

$golden = Join-Path $capture 'golden'
$hasGolden = Test-Path -LiteralPath (Join-Path $golden 'oracle.tsv') -PathType Leaf

# The order: A B A B ..., or A B B A A B B A ...
$plan = @()
for ($i = 1; $i -le $Repeats; $i++) {
    if ($order -eq 'ABBA' -and ($i % 2) -eq 0) { $plan += , @('B', $i); $plan += , @('A', $i) }
    else { $plan += , @('A', $i); $plan += , @('B', $i) }
}

# Warm-up plays first (one per arm, not in the verdict): a changed translator
# or shader set fills the shader and pipeline caches there, not in run 1.
$warm = @()
for ($i = 1; $i -le $warmup; $i++) { $warm += , @('A', $i, 'warm'); $warm += , @('B', $i, 'warm') }
$plan = $warm + $plan

$runs = @()
$warmed = @()
$stopAll = $null

function Start-Larp([string]$bin, [string[]]$arguments, [string]$log) {
    $exe = Join-Path $bin 'larp.exe'
    $quoted = $arguments | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }
    $sp = @{ FilePath = $exe; ArgumentList = $quoted; WorkingDirectory = $bin; PassThru = $true
              RedirectStandardOutput = "$log.out.txt"; RedirectStandardError = "$log.err.txt" }
    if ($PSVersionTable.PSEdition -ne 'Core' -or $IsWindows) { $sp.WindowStyle = 'Hidden' }  # (Linux: its own tests)
    $p = Start-Process @sp
    $null = $p.Handle  # keeps the exit code readable in 5.1
    return $p
}

function Wait-Larp($p, [int]$seconds) {
    # 'exit', 'timeout' or the reason everything stops.
    $deadline = (Get-Date).AddSeconds($seconds)
    while (-not $p.WaitForExit(1000)) {
        $why = Test-Stop
        if (-not $why) {
            $p.Refresh()
            if ($p.MainWindowHandle -ne [IntPtr]::Zero) { $why = "run PID $($p.Id) showed a window" }
        }
        if ($why) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
            $p.WaitForExit(10000) | Out-Null
            return $why
        }
        if ((Get-Date) -gt $deadline) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
            $p.WaitForExit(10000) | Out-Null
            return 'timeout'
        }
    }
    $p.WaitForExit()
    return 'exit'
}

foreach ($step in $plan) {
    $arm = $step[0]; $i = $step[1]
    $isWarm = $step.Count -gt 2
    $id = '{0}-r{1:D2}' -f $arm, $i
    if ($isWarm) { $id = '{0}-warm{1}' -f $arm, $i }
    $dir = Join-Path (Join-Path $Out 'runs') $id
    if (Test-Path -LiteralPath $dir) { Remove-Item -LiteralPath $dir -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $info = $armInfo[$arm]
    foreach ($k in $touched) {
        $v = $null
        if ($info.env.Contains($k) -and $null -ne $info.env[$k]) { $v = [string]$info.env[$k] }
        [Environment]::SetEnvironmentVariable($k, $v, 'Process')
    }
    $arguments = @('replay', $capture, "--out=$dir", '--repeat=1')
    if ($Frames) { $arguments += "--frames=$Frames" }
    $started = Get-Date
    $p = Start-Larp $info.bin $arguments (Join-Path $dir 'larp')
    $how = Wait-Larp $p $timeout
    $wall = ((Get-Date) - $started).TotalSeconds
    $code = $null
    if ($how -eq 'exit') { $code = $p.ExitCode }
    $run = [ordered]@{ id = $id; arm = $arm; repeat = $i; dir = $dir; pid = $p.Id; exit = $code; ended = $how; wall_s = [math]::Round($wall, 2) }
    if ($isWarm) { $warmed += , $run } else { $runs += , $run }
    Write-Output ('run {0}: {1} exit={2} {3:N1}s pid={4}' -f $id, $how, $code, $wall, $p.Id)
    if ($how -ne 'exit' -and $how -ne 'timeout') { $stopAll = $how; break }
}
foreach ($k in $touched) { [Environment]::SetEnvironmentVariable($k, $null, 'Process') }

$meta = [ordered]@{
    name = $name
    capture = $capture
    golden = $(if ($hasGolden) { $golden } else { $null })
    frames = $Frames
    repeats = $Repeats
    order = $order
    timeout_seconds = $timeout
    warmup_per_arm = $warmup
    arms = $armInfo
    warmup = $warmed
    runs = $runs
    started_by = 'tools/replay/ab.ps1'
}
$meta | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $Out 'ab-runs.json') -Encoding UTF8
if ($stopAll) { Fail "$stopAll (stopped after $($runs.Count) runs; $Out)" }

# Output equality through larp replay-diff.
$diffs = @()
$diffDir = Join-Path $Out 'diff'
New-Item -ItemType Directory -Force -Path $diffDir | Out-Null
$okA = @($runs | Where-Object { $_.arm -eq 'A' -and $_.exit -eq 0 })
$okB = @($runs | Where-Object { $_.arm -eq 'B' -and $_.exit -eq 0 })
$pairs = @()
if ($okA.Count -ge 1 -and $okB.Count -ge 1) { $pairs += , @('A-vs-B', $okA[0].dir, $okB[0].dir) }
if ($okA.Count -ge 2) { $pairs += , @('A-vs-A', $okA[0].dir, $okA[1].dir) }
if ($okB.Count -ge 2) { $pairs += , @('B-vs-B', $okB[0].dir, $okB[1].dir) }
if ($hasGolden -and $okA.Count -ge 1) { $pairs += , @('golden-vs-A', $capture, $okA[0].dir) }
if ($hasGolden -and $okB.Count -ge 1) { $pairs += , @('golden-vs-B', $capture, $okB[0].dir) }
foreach ($pair in $pairs) {
    $dname, $da, $db = $pair
    $dout = Join-Path $diffDir $dname
    $why = Test-Stop
    if ($why) { Fail "$why (during replay-diff; $Out)" }
    $p = Start-Larp $armInfo['A'].bin @('replay-diff', $da, $db, "--out=$dout") (Join-Path $diffDir $dname)
    $how = Wait-Larp $p $timeout
    $code = $null
    if ($how -eq 'exit') { $code = $p.ExitCode }
    $diffs += , ([ordered]@{ name = $dname; a = $da; b = $db; exit = $code; ended = $how; report = (Join-Path $dout 'report.txt') })
    Write-Output ('diff {0}: {1} exit={2}' -f $dname, $how, $code)
    if ($how -ne 'exit' -and $how -ne 'timeout') { Fail "$how (during replay-diff; $Out)" }
}
ConvertTo-Json -InputObject @($diffs) -Depth 4 | Set-Content -LiteralPath (Join-Path $Out 'ab-diffs.json') -Encoding UTF8

$failed = @($runs | Where-Object { $_.exit -ne 0 }).Count
if ($NoVerdict) {
    Write-Output "DONE $Out runs=$($runs.Count) failed=$failed verdict=skipped"
    exit 0
}

# The verdict: python next to this script; Windows python, else WSL's.
$verdictPy = Join-Path $PSScriptRoot 'abverdict.py'
$cmd = $null
if ($Python) { $cmd = @($Python) }
elseif (Get-Command py -ErrorAction SilentlyContinue) { $cmd = @('py', '-3') }
elseif (Get-Command python -ErrorAction SilentlyContinue) { $cmd = @('python') }
elseif (Get-Command python3 -ErrorAction SilentlyContinue) { $cmd = @('python3') }
function To-Wsl([string]$p) { $full = [IO.Path]::GetFullPath($p); return '/mnt/' + $full.Substring(0, 1).ToLowerInvariant() + ($full.Substring(2) -replace '\\', '/') }
if ($cmd) {
    $vargs = @($verdictPy, $Out)
} elseif (Get-Command wsl -ErrorAction SilentlyContinue) {
    $cmd = @('wsl', '-e', 'python3')
    $vargs = @((To-Wsl $verdictPy), (To-Wsl $Out))
} else {
    Write-Output "DONE $Out runs=$($runs.Count) failed=$failed verdict=none (no python; run abverdict.py $Out)"
    exit 0
}
$exe = $cmd[0]
$rest = @($cmd | Select-Object -Skip 1) + $vargs
$ErrorActionPreference = 'Continue'  # 5.1 turns a native program's stderr into errors
$vout = & $exe @rest 2>&1
$vcode = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
$vout | ForEach-Object { Write-Output "$_" }
if ($vcode -ne 0) { Fail "abverdict exited $vcode ($Out)" }
$line = @($vout | Where-Object { "$_" -like 'abverdict:*' } | Select-Object -Last 1)
$summary = if ($line) { ("$($line[0])" -replace '^abverdict:\s*', '' -replace ';.*$', '') } else { '?' }
if ($failed -gt 0) { Fail "$failed of $($runs.Count) runs failed; $Out $summary" }
Write-Output "DONE $Out runs=$($runs.Count) failed=0 $summary"
exit 0
