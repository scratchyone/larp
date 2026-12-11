<#
.SYNOPSIS
  Scene library suite (HOME-3153, SCR-1746): the in-game integration run of a
  batch of library scenes in one boot, or a lean replay capture of each scene
  (one boot per scene) with its trimmed, verified replay.

.DESCRIPTION
  Windows PowerShell 5.1, on windy, from the batch runner only (HOME-1557):
    powershell -NoProfile -ExecutionPolicy Bypass -File tools\scenelib\suite.ps1 -Mode integration -Boot boot.json [-Batch 1]
    powershell -NoProfile -ExecutionPolicy Bypass -File tools\scenelib\suite.ps1 -Mode capture -Boot boot.json [-Scenes city_day,marina_water] [-OneBoot]

  boot.json says how this machine boots the game (the runner's normal batch
  boot; the DLL under test is the larp_engine.dll beside the exe):
    {
      "exe":  "C:\\larp\\bin-unified\\larp.exe",
      "args": [],                                   // optional
      "cwd":  "C:\\larp\\bin-unified",              // optional (default: the exe's folder)
      "env":  { "LARP_GAME_DIR": "...", ... },      // the normal boot's env: skip-movies, save, ...
      "root": "D:\\larp-scratch\\scenelib"                   // captures, runs and the index live here
    }

  Scenes come from scenes.json beside this script (-Manifest to change),
  their places from library.ini (copied into each run, which points
  LARP_BENCH_SCENE_FILE at its copy). Every run sets LARP_BENCH_SEED, the
  benchmark's warm-up and length, and removes LARP_BENCH_ROUTE and every
  LARP_REPLAY_* it does not set itself; secrets never reach a run.

  integration: LARP_BENCHMARK=<scene>,<scene>,... (a playlist in one boot),
    LARP_BENCHMARK_SHOTS and LARP_CAPTURE=<run>\shots. Waits for
    `benchmark: playlist done` (or `benchmark: done` for one scene), stops
    the boot by its exact PID, copies the benchmark's JSON/CSV into
    <run>\bench, then scenelib.py writes summary.json/summary.md
    (with -Baseline <run dir>|last: drift against that run). -Accept makes a
    PASS run the baseline for `last`.
  capture: per scene, LARP_BENCHMARK=<scene> plus LARP_REPLAY_CAPTURE,
    LARP_REPLAY_LEAN=1, LARP_REPLAY_WINDOW=route:<capture_at_s>,
    LARP_REPLAY_AFTER=<capture_frames>, LARP_REPLAY_ORACLE=<oracle>; stops
    the boot at `replay capture: done`, then (unless -NoReplay) plays it
    trimmed with LARP_REPLAY_VERIFY=1 from <root>\bin (a copy of the exe and
    the DLL) and scenelib.py judges it. With -OneBoot every scene is a
    window of one capture boot (LARP_REPLAY_WINDOWS=<n>, each armed by the
    next scene's route start; card-<n>.pack) and each window is played on
    its own (LARP_REPLAY_WINDOW_INDEX). A PASS becomes the scene's current
    capture; a capture folder's payload is deleted once no current scene
    is in it (logs and summaries stay).

  Early stops (exact PID only): a log line matching log_checks.stop, a scene
  over its time (limits), the capture over limits.capture_bytes or its
  drive under limits.drive_free_floor_bytes, PlayGTAVI.exe running.
  Before a capture, the library is pruned to limits.library_bytes (oldest
  non-current first) and refused if still over.

  -DryRun prints the plan and each boot's env without booting.
  Last stdout line: `DONE <run dir> <verdict>` or `FAIL <reason>`. Exit 0/1.
#>
param(
    [Parameter(Mandatory = $true)][ValidateSet('integration', 'capture')][string]$Mode,
    [Parameter(Mandatory = $true)][string]$Boot,
    [string]$Manifest,
    [int]$Batch = 1,
    [string[]]$Scenes,
    [string]$Root,
    [string]$Baseline,
    [switch]$Accept,
    [switch]$NoReplay,
    [switch]$OneBoot,
    [switch]$DryRun,
    [string]$Python
)

Set-StrictMode -Version 2
$ErrorActionPreference = 'Stop'
if (-not $Manifest) { $Manifest = Join-Path $PSScriptRoot 'scenes.json' }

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

function Get-Sha256([string]$path) { return (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant() }

function Test-Stop {
    $game = @(Get-Process -Name 'PlayGTAVI' -ErrorAction SilentlyContinue)
    if ($game.Count -gt 0) { return 'PlayGTAVI.exe is running' }
    return $null
}

function Say([string]$msg) { [Console]::Out.WriteLine($msg) }

function Get-Stamp { return (Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss') }

function Get-DirBytes([string]$dir) {
    if (-not (Test-Path -LiteralPath $dir)) { return [int64]0 }
    $sum = [int64]0
    foreach ($f in Get-ChildItem -LiteralPath $dir -Recurse -File -Force -ErrorAction SilentlyContinue) { $sum += $f.Length }
    return $sum
}

function Get-FreeBytes([string]$path) {
    $drive = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($path))
    return [int64](New-Object IO.DriveInfo($drive)).AvailableFreeSpace
}

$SecretPattern = '(?i)(_API_KEY|_TOKEN|_SECRET|_PASSWORD|SSH_KEY)$'

# ---------------------------------------------------------------- inputs

try { $m = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json } catch { Fail "manifest $Manifest is not readable JSON: $($_.Exception.Message)" }
try { $b = Get-Content -LiteralPath $Boot -Raw | ConvertFrom-Json } catch { Fail "boot $Boot is not readable JSON: $($_.Exception.Message)" }

$exe = [string](Get-Field $b 'exe' '')
if (-not $exe -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) { Fail "boot exe '$exe' not found" }
$exeDir = Split-Path -Parent $exe
$cwd = [string](Get-Field $b 'cwd' $exeDir)
$bootArgs = @(Get-Field $b 'args' @())
$bootEnv = Get-EnvMap (Get-Field $b 'env' $null)
if (-not $Root) { $Root = [string](Get-Field $b 'root' '') }
if (-not $Root) { Fail 'no library root (-Root or boot.json root)' }
$dll = Join-Path $exeDir 'larp_engine.dll'
if (-not (Test-Path -LiteralPath $dll -PathType Leaf)) { Fail "no larp_engine.dll beside $exe" }
$sceneFile = Join-Path (Split-Path -Parent $Manifest) ([string](Get-Field $m 'scene_file' 'library.ini'))
if (-not (Test-Path -LiteralPath $sceneFile -PathType Leaf)) { Fail "scene file '$sceneFile' not found" }

$d = Get-Field $m 'defaults' $null
$limits = Get-Field $m 'limits' $null
$checks = Get-Field $m 'log_checks' $null
$seed = [string](Get-Field $d 'seed' 1)
$warmup = [double](Get-Field $d 'warmup_s' 10)
$measure = [double](Get-Field $d 'measure_s' 30)
$shots = @(Get-Field $d 'shots_s' @())
$captureAt = [double](Get-Field $d 'capture_at_s' 12)
$captureFrames = [int](Get-Field $d 'capture_frames' 90)
$oracle = [string](Get-Field $d 'oracle' 'window')
$defaultEnv = Get-EnvMap (Get-Field $d 'env' $null)
$bootToWorld = [int](Get-Field $limits 'boot_to_world_s' 300)
$sceneLimit = [int](Get-Field $limits 'scene_s' 180)
$captureBytes = [int64](Get-Field $limits 'capture_bytes' 32GB)
$libraryBytes = [int64](Get-Field $limits 'library_bytes' 150GB)
$freeFloor = [int64](Get-Field $limits 'drive_free_floor_bytes' 40GB)
$replayLimit = [int](Get-Field $limits 'replay_s' 300)
$sharedRoot = [string](Get-Field $limits 'shared_root' '')
$sharedCap = [int64](Get-Field $limits 'shared_cap_bytes' 150GB)
$stopPatterns = @(Get-Field $checks 'stop' @(
        '(?i)device[ _-]?removed|DXGI_ERROR_DEVICE|0x887A000[567]', 'panicked at', 'bench route: stopped',
        'bench route: off', 'benchmark: off', 'benchmark: playlist broken off',
        'replay capture: the stream could not be written', "card's state could not be taken"))

$all = @(Get-Field $m 'scenes' @())
if ($Scenes) {
    $names = @($Scenes | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    foreach ($n in $names) { if (-not ($all | Where-Object { $_.name -eq $n })) { Fail "scene '$n' is not in $Manifest" } }
} else {
    $names = @($all | Where-Object { [int](Get-Field $_ 'batch' 0) -eq $Batch } | ForEach-Object { $_.name })
}
if ($names.Count -eq 0) { Fail "no scenes (batch $Batch)" }

$why = Test-Stop
if ($why) { Fail $why }

New-Item -ItemType Directory -Force -Path $Root | Out-Null
$indexPath = Join-Path $Root 'index.json'
function Read-Index {
    if (Test-Path -LiteralPath $indexPath) { return (Get-Content -LiteralPath $indexPath -Raw | ConvertFrom-Json) }
    return [pscustomobject]@{ schema = 'scenelib-index-1'; baseline = $null; captures = @() }
}
function Write-Index($ix) { $ix | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $indexPath -Encoding UTF8 }

# ---------------------------------------------------------------- one boot

foreach ($k in @([Environment]::GetEnvironmentVariables('Process').Keys)) {
    if ($k -match $SecretPattern) { [Environment]::SetEnvironmentVariable($k, $null, 'Process') }
}

function Get-RunEnv($extra) {
    $envMap = [ordered]@{}
    foreach ($k in $bootEnv.Keys) { $envMap[$k] = $bootEnv[$k] }
    foreach ($k in $defaultEnv.Keys) { $envMap[$k] = $defaultEnv[$k] }
    foreach ($k in $extra.Keys) { $envMap[$k] = $extra[$k] }
    return $envMap
}

function Set-RunEnv($envMap) {
    # The run's variables, and none of the bench/replay ones it does not set.
    foreach ($k in @([Environment]::GetEnvironmentVariables('Process').Keys)) {
        if (($k -like 'LARP_REPLAY_*' -or $k -like 'LARP_BENCH*' -or $k -eq 'LARP_CAPTURE' -or $k -eq 'LARP_ENGINE_DLL') -and -not $envMap.Contains($k)) {
            [Environment]::SetEnvironmentVariable($k, $null, 'Process')
        }
    }
    foreach ($k in $envMap.Keys) { [Environment]::SetEnvironmentVariable($k, [string]$envMap[$k], 'Process') }
}

function Open-Tail([string[]]$paths) { return @{ paths = $paths; pos = @{}; base = @{}; chosen = $null; partial = '' } }

function Read-Tail($t) {
    # New whole lines of whichever candidate log grows; a log that shrinks
    # (rewritten at the start) is read from its beginning.
    $lines = @()
    foreach ($p in $t.paths) {
        if ($t.chosen -and $t.chosen -ne $p) { continue }
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { continue }
        $len = (Get-Item -LiteralPath $p).Length
        $pos = if ($t.pos.ContainsKey($p)) { $t.pos[$p] } else { $t.base[$p] }
        if ($null -eq $pos) { $pos = 0 }
        if ($len -lt $pos) { $pos = 0 }
        if ($len -eq $pos) { continue }
        $t.chosen = $p
        $share = [IO.FileShare]([int][IO.FileShare]::ReadWrite -bor [int][IO.FileShare]::Delete)
        $fs = New-Object IO.FileStream -ArgumentList $p, ([IO.FileMode]::Open), ([IO.FileAccess]::Read), $share
        try {
            $null = $fs.Seek($pos, [IO.SeekOrigin]::Begin)
            $buf = New-Object byte[] ($len - $pos)
            $n = $fs.Read($buf, 0, $buf.Length)
        } finally { $fs.Dispose() }
        $t.pos[$p] = $pos + $n
        $text = $t.partial + [Text.Encoding]::UTF8.GetString($buf, 0, $n)
        $parts = $text -split "`r?`n"
        $t.partial = $parts[-1]
        if ($parts.Count -gt 1) { $lines += $parts[0..($parts.Count - 2)] }
    }
    return , $lines
}

function Invoke-Boot([string]$runDir, $envMap, [scriptblock]$onLine, [scriptblock]$onTick, [int]$firstDeadline) {
    # Boots the game with $envMap, feeds each new log line to $onLine
    # (returns 'done', a stop reason, or $null), calls $onTick each second
    # (a stop reason or $null). Returns @{ ended; wall_s; log }.
    $out = Join-Path $runDir 'play.out.txt'
    # The game's log: logs\play.log where the exe writes one, else its stdout.
    $candidates = @((Join-Path $cwd 'logs\play.log'), (Join-Path $exeDir 'logs\play.log'), (Join-Path (Split-Path -Parent $exeDir) 'logs\play.log'), $out) | Select-Object -Unique
    $tail = Open-Tail $candidates
    foreach ($p in $candidates) { if (Test-Path -LiteralPath $p -PathType Leaf) { $tail.base[$p] = (Get-Item -LiteralPath $p).Length } }
    Set-RunEnv $envMap
    $quoted = $bootArgs | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }
    $sp = @{ FilePath = $exe; WorkingDirectory = $cwd; PassThru = $true
             RedirectStandardOutput = $out; RedirectStandardError = (Join-Path $runDir 'play.err.txt') }
    if ($quoted) { $sp.ArgumentList = $quoted }
    $started = Get-Date
    $p = Start-Process @sp
    $null = $p.Handle
    Say ("boot PID {0} at {1:HH:mm:ss}" -f $p.Id, $started)
    $script:deadline = $started.AddSeconds($firstDeadline)
    $ended = $null
    $log = New-Object System.Collections.Generic.List[string]
    while (-not $ended) {
        $exited = $p.WaitForExit(1000)
        foreach ($line in (Read-Tail $tail)) {
            $log.Add($line)
            foreach ($rx in $stopPatterns) { if ($line -match $rx) { $ended = "stop: $($line.Trim())"; break } }
            if ($ended) { break }
            $r = & $onLine $line
            if ($r) { $ended = $r; break }
        }
        if ($ended) { break }
        if ($exited) { $ended = "exited $($p.ExitCode)"; break }
        $why = Test-Stop
        if (-not $why) { $why = & $onTick }
        if ($why) { $ended = $why; break }
        if ((Get-Date) -gt $script:deadline) { $ended = 'timeout'; break }
    }
    if (-not $p.HasExited) {
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        $p.WaitForExit(15000) | Out-Null
    }
    Start-Sleep -Milliseconds 500
    foreach ($line in (Read-Tail $tail)) { $log.Add($line) }
    [IO.File]::WriteAllLines((Join-Path $runDir 'play.log'), $log)
    $wall = [math]::Round(((Get-Date) - $started).TotalSeconds, 1)
    Say ("boot PID {0} stopped: {1} after {2} s" -f $p.Id, $ended, $wall)
    return @{ ended = $ended; wall_s = $wall; log = $log; pid = $p.Id }
}

function Invoke-Scenelib([string[]]$scArgs) {
    $py = Join-Path $PSScriptRoot 'scenelib.py'
    $cmd = $null
    if ($Python) { $cmd = @($Python) }
    elseif (Get-Command py -ErrorAction SilentlyContinue) { $cmd = @('py', '-3') }
    elseif (Get-Command python -ErrorAction SilentlyContinue) { $cmd = @('python') }
    $toWsl = { param($x) if ($x -match '^[A-Za-z]:\\') { $f = [IO.Path]::GetFullPath($x); '/mnt/' + $f.Substring(0, 1).ToLowerInvariant() + ($f.Substring(2) -replace '\\', '/') } else { $x } }
    if ($cmd) { $argv = @($py) + $scArgs }
    elseif (Get-Command wsl -ErrorAction SilentlyContinue) { $cmd = @('wsl', '-e', 'python3'); $argv = @(& $toWsl $py) + @($scArgs | ForEach-Object { & $toWsl $_ }) }
    else { return @{ code = 3; last = 'scenelib: no python (run scenelib.py by hand)' } }
    $ErrorActionPreference = 'Continue'
    $o = & $cmd[0] @(@($cmd | Select-Object -Skip 1) + $argv) 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $o | ForEach-Object { Say "$_" }
    $last = @($o | Where-Object { "$_" -like 'scenelib:*' } | Select-Object -Last 1)
    return @{ code = $code; last = $(if ($last) { "$($last[0])" } else { 'scenelib: ?' }) }
}

function Remove-Payload([string]$dir) {
    # Keeps a run's or capture's logs and summaries; drops the rest.
    Get-ChildItem -LiteralPath $dir -Recurse -File -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension -notin '.log', '.txt', '.json', '.md', '.tsv' } |
        Remove-Item -Force -ErrorAction SilentlyContinue
}

$dllSha = Get-Sha256 $dll
$common = [ordered]@{
    LARP_BENCH_SEED = $seed
    LARP_BENCHMARK_WARMUP_S = [string]$warmup
    LARP_BENCHMARK_SECONDS = [string]$measure
}

# ---------------------------------------------------------------- integration

if ($Mode -eq 'integration') {
    $runDir = Join-Path $Root ('runs\integration-{0}' -f (Get-Stamp))
    New-Item -ItemType Directory -Force -Path (Join-Path $runDir 'shots'), (Join-Path $runDir 'bench') | Out-Null
    Copy-Item -LiteralPath $sceneFile -Destination (Join-Path $runDir 'library.ini')
    Copy-Item -LiteralPath $Manifest -Destination (Join-Path $runDir 'scenes.json')
    $extra = [ordered]@{}
    foreach ($k in $common.Keys) { $extra[$k] = $common[$k] }
    $extra['LARP_BENCH_SCENE_FILE'] = Join-Path $runDir 'library.ini'
    $extra['LARP_BENCHMARK'] = ($names -join ',')
    if ($shots.Count) { $extra['LARP_BENCHMARK_SHOTS'] = (($shots | ForEach-Object { [string]$_ }) -join ',') }
    $extra['LARP_CAPTURE'] = Join-Path $runDir 'shots'
    $envMap = Get-RunEnv $extra
    if ($Baseline -eq 'last') {
        $ix = Read-Index
        $Baseline = [string](Get-Field $ix 'baseline' '')
        if (-not $Baseline) { Write-Output 'no accepted baseline yet: running without one' }
    }
    Write-Output ("integration: {0} scenes in one boot: {1}; dll {2}" -f $names.Count, ($names -join ', '), $dllSha.Substring(0, 12))
    if ($DryRun) {
        $envMap.Keys | ForEach-Object { if ($_ -notmatch $SecretPattern) { Write-Output ("  {0}={1}" -f $_, $envMap[$_]) } }
        Write-Output "DONE $runDir dry-run"
        exit 0
    }
    $script:progress = @{ started = 0; results = 0; done = $false; doneAt = $null }
    $onLine = {
        param($line)
        if ($line -match 'bench route: [\w-]+: start \(') { $script:progress.started++; $script:deadline = (Get-Date).AddSeconds($sceneLimit) }
        if ($line -match 'bench result: ') { $script:progress.results++ }
        if ($line -match 'benchmark: playlist done' -or ($names.Count -eq 1 -and $line -match 'benchmark: done; ')) {
            $script:progress.done = $true; $script:progress.doneAt = Get-Date
        }
        if ($script:progress.done -and $script:progress.results -ge $names.Count) { return 'done' }
        return $null
    }
    $onTick = {
        # The last result line is written on a thread of its own: give it 20 s.
        if ($script:progress.done -and ((Get-Date) - $script:progress.doneAt).TotalSeconds -gt 20) { return 'done' }
        return $null
    }
    $r = Invoke-Boot $runDir $envMap $onLine $onTick ($bootToWorld + $sceneLimit)
    # The benchmark's files, by the paths its result lines give.
    foreach ($line in $r.log) {
        if ($line -match 'bench result: .*written (?<p>.+\.json)\s*$') {
            foreach ($f in @($Matches.p, ($Matches.p -replace '\.json$', '.csv'))) {
                if (Test-Path -LiteralPath $f -PathType Leaf) { Copy-Item -LiteralPath $f -Destination (Join-Path $runDir 'bench') -Force }
            }
        }
    }
    $meta = [ordered]@{
        mode = 'integration'; scenes = $names; seed = $seed; warmup_s = $warmup; measure_s = $measure; shots_s = $shots
        ended = $r.ended; wall_s = $r.wall_s; pid = $r.pid; dll = $dll; dll_sha256 = $dllSha; exe = $exe
        env = $envMap; log_checks = $checks; baseline = $Baseline; started_by = 'tools/scenelib/suite.ps1'
    }
    $meta | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $runDir 'run.json') -Encoding UTF8
    $scArgs = @('integration', $runDir)
    if ($Baseline) { $scArgs += @('--baseline', $Baseline) }
    $v = Invoke-Scenelib $scArgs
    if ($Accept -and $v.last -like 'scenelib: PASS*') {
        $ix = Read-Index
        $ix.baseline = $runDir
        Write-Index $ix
        Write-Output "accepted as the baseline: $runDir"
    }
    # Finished runs keep their summaries; only this run and the baseline keep pictures and frames.
    $keep = @($runDir, [string](Get-Field (Read-Index) 'baseline' ''), $Baseline) | Where-Object { $_ }
    foreach ($old in @(Get-ChildItem -LiteralPath (Join-Path $Root 'runs') -Directory -ErrorAction SilentlyContinue)) {
        if ($keep -notcontains $old.FullName) { Remove-Payload $old.FullName }
    }
    if ($r.ended -ne 'done') { Fail "boot ended: $($r.ended); $runDir $($v.last)" }
    if ($v.code -eq 1) { Fail "$runDir $($v.last)" }
    Write-Output "DONE $runDir $($v.last -replace '^scenelib:\s*', '')"
    exit 0
}

# ---------------------------------------------------------------- capture

function Remove-Unused($ix) {
    # A capture folder's payload goes once no scene's current capture is in it.
    foreach ($c in @($ix.captures | Where-Object { -not $_.current -and -not (Get-Field $_ 'pruned' $false) })) {
        $inUse = @($ix.captures | Where-Object { $_.current -and $_.dir -eq $c.dir }).Count
        if ($inUse -eq 0) {
            Remove-Payload $c.dir
            Say "pruned $($c.dir)"
        }
        $c | Add-Member -NotePropertyName pruned -NotePropertyValue ($inUse -eq 0) -Force
    }
}

function Test-Room([int64]$need) {
    $lib = Get-DirBytes (Join-Path $Root 'captures')
    if ($lib + $need -gt $libraryBytes) { return "library over budget ($lib + $need > $libraryBytes bytes)" }
    if ((Get-FreeBytes $Root) - $need -lt $freeFloor) { return 'drive free under the floor with one more capture' }
    if ($sharedRoot -and (Test-Path -LiteralPath $sharedRoot)) {
        $shared = Get-DirBytes $sharedRoot
        if ($shared + $need -gt $sharedCap) { return "$sharedRoot over its shared cap ($shared + $need > $sharedCap bytes)" }
    }
    return $null
}

function Invoke-Replay([string]$capDir, [string]$repDir, $index) {
    # The trimmed, verified play of one window, from <root>\bin.
    New-Item -ItemType Directory -Force -Path $replayBin, $repDir | Out-Null
    $binDll = Join-Path $replayBin 'larp_engine.dll'
    if (-not (Test-Path -LiteralPath $binDll) -or (Get-Sha256 $binDll) -ne $dllSha) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $replayBin 'larp.exe') -Force
        Copy-Item -LiteralPath $dll -Destination $binDll -Force
    }
    $renv = [ordered]@{}
    foreach ($k in $bootEnv.Keys) { $renv[$k] = $bootEnv[$k] }
    $renv['LARP_REPLAY_TRIM'] = '1'
    $renv['LARP_REPLAY_VERIFY'] = '1'
    if ($null -ne $index) { $renv['LARP_REPLAY_WINDOW_INDEX'] = [string]$index }
    $renv['LARP_CAPTURE'] = Join-Path $repDir 'png'
    if (-not $renv.Contains('LARP_SHADER_REPLACE') -and (Test-Path -LiteralPath (Join-Path $exeDir 'shader-replace'))) { $renv['LARP_SHADER_REPLACE'] = Join-Path $exeDir 'shader-replace' }
    Set-RunEnv $renv
    $t0 = Get-Date
    $rsp = @{ FilePath = (Join-Path $replayBin 'larp.exe'); ArgumentList = @('replay', ('"{0}"' -f $capDir), '--out', ('"{0}"' -f $repDir))
              WorkingDirectory = $replayBin; PassThru = $true
              RedirectStandardOutput = (Join-Path $repDir 'replay.log'); RedirectStandardError = (Join-Path $repDir 'replay.err.log') }
    if ($PSVersionTable.PSEdition -ne 'Core' -or $IsWindows) { $rsp.WindowStyle = 'Hidden' }  # (Linux: its own tests)
    $rp = Start-Process @rsp
    $null = $rp.Handle
    $how = 'exit'
    while (-not $rp.WaitForExit(1000)) {
        $why = Test-Stop
        $rp.Refresh()
        if (-not $why -and $rp.MainWindowHandle -ne [IntPtr]::Zero) { $why = 'the replay showed a window' }
        if (-not $why -and ((Get-Date) - $t0).TotalSeconds -gt $replayLimit) { $why = 'timeout' }
        if ($why) { Stop-Process -Id $rp.Id -Force -ErrorAction SilentlyContinue; $rp.WaitForExit(10000) | Out-Null; $how = $why; break }
    }
    $ended = if ($how -eq 'exit') { "exit $($rp.ExitCode)" } else { $how }
    $wall = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    Say ("replay {0}{1}: {2} after {3} s" -f (Split-Path -Leaf $capDir), $(if ($null -ne $index) { " window $index" } else { '' }), $ended, $wall)
    return @{ ended = $ended; wall_s = $wall }
}

# One capture boot: every scene of the run when -OneBoot (a window per
# scene, LARP_REPLAY_WINDOWS), else one scene a boot.
$replayBin = Join-Path $Root 'bin'
$groups = New-Object System.Collections.Generic.List[object]
if ($OneBoot) { $groups.Add([string[]]$names) } else { foreach ($n in $names) { $groups.Add([string[]]@($n)) } }
$need = $captureBytes
$results = @()
foreach ($group in $groups) {
    $why = Test-Stop
    if ($why) { Fail $why }
    $label = if ($OneBoot) { 'batch' } else { $group[0] }
    $capDir = Join-Path $Root ('captures\{0}\{1}' -f $label, (Get-Stamp))
    Write-Output ("capture {0}: {1}" -f ($group -join ','), $capDir)
    if (-not $DryRun) {
        $why = Test-Room $need
        if ($why) { Fail "capture refused: $why" }
        New-Item -ItemType Directory -Force -Path $capDir | Out-Null
        Copy-Item -LiteralPath $sceneFile -Destination (Join-Path $capDir 'library.ini')
    }
    $extra = [ordered]@{}
    foreach ($k in $common.Keys) { $extra[$k] = $common[$k] }
    $extra['LARP_BENCH_SCENE_FILE'] = Join-Path $capDir 'library.ini'
    $extra['LARP_BENCHMARK'] = ($group -join ',')
    $extra['LARP_REPLAY_CAPTURE'] = $capDir
    $extra['LARP_REPLAY_LEAN'] = '1'
    $extra['LARP_REPLAY_WINDOW'] = 'route:{0}' -f $captureAt
    $extra['LARP_REPLAY_AFTER'] = [string]$captureFrames
    if ($OneBoot) { $extra['LARP_REPLAY_WINDOWS'] = [string]$group.Count }
    if ($oracle) { $extra['LARP_REPLAY_ORACLE'] = $oracle }
    $envMap = Get-RunEnv $extra
    if ($DryRun) {
        $envMap.Keys | ForEach-Object { if ($_ -notmatch $SecretPattern) { Write-Output ("  {0}={1}" -f $_, $envMap[$_]) } }
        continue
    }
    $onLine = {
        param($line)
        if ($line -match 'bench route: [\w-]+: start \(') { $script:deadline = (Get-Date).AddSeconds($sceneLimit) }
        if ($line -match 'replay capture: done') { return 'done' }
        return $null
    }
    $script:lastDiskCheck = Get-Date
    $onTick = {
        if (((Get-Date) - $script:lastDiskCheck).TotalSeconds -lt 3) { return $null }
        $script:lastDiskCheck = Get-Date
        $size = Get-DirBytes $capDir
        if ($size -gt $captureBytes * $group.Count) { return "disk: capture $size bytes over $($captureBytes * $group.Count)" }
        if ((Get-FreeBytes $capDir) -lt $freeFloor) { return 'disk: drive free under the floor' }
        return $null
    }
    $r = Invoke-Boot $capDir $envMap $onLine $onTick ($bootToWorld + $sceneLimit)
    $capBytes = Get-DirBytes $capDir
    $ix = Read-Index
    for ($i = 0; $i -lt $group.Count; $i++) {
        $scene = $group[$i]
        $index = if ($OneBoot) { $i } else { $null }
        $meta = [ordered]@{
            mode = 'capture'; scenes = @($scene); window = $index; capture = $capDir; seed = $seed; capture_at_s = $captureAt
            capture_frames = $captureFrames; oracle = $oracle; ended = $r.ended; wall_s = $r.wall_s; pid = $r.pid
            dll = $dll; dll_sha256 = $dllSha; env = $envMap; log_checks = $checks; replay = $false
            capture_bytes = $capBytes; started_by = 'tools/scenelib/suite.ps1'
        }
        $repName = if ($OneBoot) { "replay-$i" } else { 'replay' }
        if ($r.ended -eq 'done' -and -not $NoReplay) {
            $rr = Invoke-Replay $capDir (Join-Path $capDir $repName) $index
            $meta['replay'] = $true
            $meta['replay_ended'] = $rr.ended
            $meta['replay_wall_s'] = $rr.wall_s
        }
        $runJson = if ($OneBoot) { "run-$scene.json" } else { 'run.json' }
        $meta | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $capDir $runJson) -Encoding UTF8
        $scArgs = @('capture', $capDir, '--run-json', $runJson, '--replay-dir', $repName)
        if ($null -ne $index) { $scArgs += @('--window', [string]$index) }
        $v = Invoke-Scenelib $scArgs
        # The replay's pictures are output: its summary is saved, they go.
        $repPng = Join-Path (Join-Path $capDir $repName) 'png'
        if (Test-Path -LiteralPath $repPng) { Remove-Item -LiteralPath $repPng -Recurse -Force -ErrorAction SilentlyContinue }
        $pass = $r.ended -eq 'done' -and $v.code -eq 0 -and ($NoReplay -or $meta['replay_ended'] -eq 'exit 0')
        if ($pass) {
            # Superseded: the scene's earlier capture is no longer current.
            foreach ($c in @($ix.captures | Where-Object { $_.scene -eq $scene -and $_.current })) {
                $c.current = $false
                Say "superseded $($c.dir) ($scene)"
            }
        }
        $ix.captures = @($ix.captures) + @([pscustomobject]@{ scene = $scene; dir = $capDir; window = $index; stamp = (Split-Path -Leaf $capDir)
                dll_sha256 = $dllSha; bytes = $capBytes; verdict = $(if ($pass) { 'PASS' } else { 'FAIL' }); current = $pass; pruned = $false })
        $results += , ([ordered]@{ scene = $scene; pass = $pass; ended = $r.ended; verdict = $v.last })
        Write-Output ("capture {0}: {1} ({2}; {3})" -f $scene, $(if ($pass) { 'PASS' } else { 'FAIL' }), $r.ended, $v.last)
    }
    Remove-Unused $ix
    Write-Index $ix
}
if ($DryRun) { Write-Output "DONE $Root dry-run"; exit 0 }
$failed = @($results | Where-Object { -not $_.pass })
if ($failed.Count) { Fail ("{0} of {1} captures failed: {2}" -f $failed.Count, $results.Count, (($failed | ForEach-Object { $_.scene }) -join ', ')) }
Write-Output ("DONE {0} captures={1} all PASS" -f (Join-Path $Root 'captures'), $results.Count)
exit 0
