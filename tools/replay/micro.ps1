<#
.SYNOPSIS
  Replay micro-bench validation and per-pipeline benches (HOME-3151,
  SCR-1744): `larp replay --micro` on one capture, then
  `larp replay-micro-diff`.

.DESCRIPTION
  Windows PowerShell 5.1:
    powershell -NoProfile -ExecutionPolicy Bypass -File micro.ps1 -Bin <dir> -Capture <cap> -Out <dir>

  <Bin> holds larp.exe and larp_engine.dll (the micro build). Every run is
  its own process, hidden, killed by its own PID after -TimeoutSec or if
  PlayGTAVI.exe starts. Secrets are stripped from the env.

  Steps (each skipped when its inputs are missing):
   1. list:    --micro list --frames <Frames>        -> list\calls.tsv
   2. pick:    the -Top pipelines with the most calls in frames -First..-Last,
               each by its first call (frame=F,nth=N)  -> selectors.tsv
               (or -Selectors "sel;sel" to give them)
   3. time:    all selectors in one process, twice (A1, A2: the same build
               twice, the spread), then the first -Single one by one (S-i:
               against the multi-target run, which the earlier repeats can
               disturb)
   4. compare: the first -Compare selectors: pre, run, run again (with
               --micro-base pre) -> diff-i.txt (run vs run2 must be SAME)
   5. swap:    when -ReplaceDir holds <hash>.<stage>.dxil for a program the
               frames call: A = the folder minus that program (its
               translation), B = its replacement given as --micro-variant (made
               in the same process). pre, run A, run B, run with the whole
               folder (B made at start: must equal run B) -> swap-diff.txt;
               time A/B interleaved in one process, and time with the whole
               folder -> swap-timing.txt
   6. in-frame: -InFrameTiming (a replay's timing.csv), its rows of frames
               -First..-Last, copied as inframe-timing.csv

  Bring back: summary.txt (every micro.txt and diff, in order), runs.tsv,
  selectors.tsv, list\calls.tsv, inframe-timing.csv, every *.tsv under A1
  A2 S-* (micro.tsv, micro-samples.tsv). They hold program hashes, call
  indices and times, no game data.
#>
param(
    [Parameter(Mandatory = $true)][string]$Bin,
    [Parameter(Mandatory = $true)][string]$Capture,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Frames = '0:5',
    [int]$First = 1,
    [int]$Last = 4,
    [int]$Top = 12,
    [int]$Reps = 1000,
    [int]$Single = 3,
    [int]$Compare = 3,
    [string]$Selectors = '',
    [string]$ReplaceDir = '',
    [string]$InFrameTiming = '',
    [int]$TimeoutSec = 300
)

$ErrorActionPreference = 'Stop'
$SecretPattern = '(?i)(_API_KEY|_TOKEN|_SECRET|_PASSWORD|SSH_KEY)$'
foreach ($k in @([Environment]::GetEnvironmentVariables('Process').Keys)) {
    if ($k -match $SecretPattern) { [Environment]::SetEnvironmentVariable($k, $null, 'Process') }
}
[Environment]::SetEnvironmentVariable('LARP_ENGINE_DLL', $null, 'Process')
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$summary = Join-Path $Out 'summary.txt'
$runsTsv = Join-Path $Out 'runs.tsv'
Set-Content -LiteralPath $summary -Value "micro-bench $(Get-Date -Format o) capture $Capture bin $Bin"
Set-Content -LiteralPath $runsTsv -Value "name`texit`tseconds`targs"
$exe = Join-Path $Bin 'larp.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw "no larp.exe in $Bin" }
if (-not $ReplaceDir -and $env:LARP_SHADER_REPLACE) { $ReplaceDir = $env:LARP_SHADER_REPLACE }

function Note([string]$text) { Add-Content -LiteralPath $summary -Value $text }

function Test-Stop {
    $game = @(Get-Process -Name 'PlayGTAVI' -ErrorAction SilentlyContinue)
    if ($game.Count -gt 0) { return 'PlayGTAVI.exe is running' }
    return $null
}

$script:stopAll = $null
function Invoke-Larp([string]$name, [string[]]$arguments, [hashtable]$envs = @{}) {
    if ($script:stopAll) { return 'stopped' }
    $log = Join-Path $Out $name
    $quoted = $arguments | ForEach-Object { if ($_ -match '[\s";]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }
    $saved = @{}
    foreach ($k in $envs.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k, 'Process'); [Environment]::SetEnvironmentVariable($k, $envs[$k], 'Process') }
    $t0 = Get-Date
    $p = Start-Process -FilePath $exe -ArgumentList $quoted -WorkingDirectory $Bin -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput "$log.out.txt" -RedirectStandardError "$log.err.txt"
    $null = $p.Handle
    foreach ($k in $envs.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process') }
    $how = 'exit'
    $deadline = $t0.AddSeconds($TimeoutSec)
    while (-not $p.WaitForExit(1000)) {
        $why = Test-Stop
        if (-not $why) { $p.Refresh(); if ($p.MainWindowHandle -ne [IntPtr]::Zero) { $why = "PID $($p.Id) showed a window" } }
        if (-not $why -and (Get-Date) -gt $deadline) { $why = 'timeout' }
        if ($why) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
            $p.WaitForExit(10000) | Out-Null
            $how = $why
            if ($why -ne 'timeout') { $script:stopAll = $why }
            break
        }
    }
    $code = if ($how -eq 'exit') { $p.ExitCode } else { $how }
    $secs = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    Add-Content -LiteralPath $runsTsv -Value "$name`t$code`t$secs`t$($quoted -join ' ')"
    Note "`n== $name (exit $code, $secs s)"
    $mt = Join-Path (Join-Path $Out $name) 'micro.txt'
    if (Test-Path -LiteralPath $mt) { Note (Get-Content -LiteralPath $mt -Raw) }
    elseif (Test-Path -LiteralPath "$log.out.txt") { Note ((Get-Content -LiteralPath "$log.out.txt" | Select-Object -Last 15) -join "`n") }
    if (Test-Path -LiteralPath "$log.err.txt") {
        $bad = Get-Content -LiteralPath "$log.err.txt" | Where-Object { $_ -match 'replay: fault|ERROR|panicked|replay micro' } | Select-Object -First 12
        if ($bad) { Note ($bad -join "`n") }
    }
    return $code
}

function Invoke-Diff([string]$name, [string[]]$dirs) {
    $file = Join-Path $Out "$name.txt"
    $full = $dirs | ForEach-Object { Join-Path $Out $_ }
    $ErrorActionPreference = 'Continue'
    & $exe replay-micro-diff @full --out $file *> (Join-Path $Out "$name.log.txt")
    $ErrorActionPreference = 'Stop'
    Note "`n== $name (exit $LASTEXITCODE)"
    if (Test-Path -LiteralPath $file) { Note (Get-Content -LiteralPath $file -Raw) }
}

# 1. list
$calls = Join-Path $Out 'list\calls.tsv'
if (-not $Selectors) {
    $null = Invoke-Larp 'list' @('replay', $Capture, '--micro', 'list', '--frames', $Frames, '--out', (Join-Path $Out 'list'))
}

# 2. pick
$picked = @()
if ($Selectors) {
    $picked = @($Selectors.Split(';') | Where-Object { $_.Trim() } | ForEach-Object { [pscustomobject]@{ selector = $_.Trim(); programs = ''; calls = ''; kind = ''; args = '' } })
} elseif (Test-Path -LiteralPath $calls) {
    $rows = Import-Csv -LiteralPath $calls -Delimiter "`t" | Where-Object { [int]$_.frame -ge $First -and [int]$_.frame -le $Last }
    Note "`n== list: $(@($rows).Count) calls in frames $First..$Last"
    $groups = $rows | Group-Object programs | Sort-Object Count -Descending | Select-Object -First $Top
    foreach ($g in $groups) {
        $r = $g.Group | Sort-Object { [int]$_.frame }, { [int]$_.nth } | Select-Object -First 1
        $picked += [pscustomobject]@{ selector = "frame=$($r.frame),nth=$($r.nth)"; programs = $g.Name; calls = $g.Count; kind = $r.kind; args = $r.args }
    }
}
$picked | Export-Csv -LiteralPath (Join-Path $Out 'selectors.tsv') -Delimiter "`t" -NoTypeInformation
Note "`n== selectors`n$(($picked | ForEach-Object { "$($_.selector)  $($_.kind) $($_.args)  x$($_.calls)  $($_.programs)" }) -join "`n")"
if ($picked.Count -eq 0) { Note 'no selectors: stop'; exit 1 }
$all = ($picked | ForEach-Object { $_.selector }) -join ';'

# 3. time
foreach ($a in @('A1', 'A2')) {
    $null = Invoke-Larp $a @('replay', $Capture, '--micro', $all, '--micro-reps', "$Reps", '--out', (Join-Path $Out $a))
}
$singles = @()
for ($i = 0; $i -lt [math]::Min($Single, $picked.Count); $i++) {
    $null = Invoke-Larp "S-$i" @('replay', $Capture, '--micro', $picked[$i].selector, '--micro-reps', "$Reps", '--out', (Join-Path $Out "S-$i"))
    $singles += "S-$i"
}
Invoke-Diff 'time-aa' (@('A1', 'A2') + $singles)

# 4. compare
for ($i = 0; $i -lt [math]::Min($Compare, $picked.Count); $i++) {
    $s = $picked[$i].selector
    $null = Invoke-Larp "pre-$i" @('replay', $Capture, '--micro', $s, '--micro-arm', 'pre', '--out', (Join-Path $Out "pre-$i"))
    foreach ($r in @("run-$i", "run2-$i")) {
        $null = Invoke-Larp $r @('replay', $Capture, '--micro', $s, '--micro-arm', 'run', '--micro-base', (Join-Path $Out "pre-$i"), '--out', (Join-Path $Out $r))
    }
    Invoke-Diff "diff-$i" @("pre-$i", "run-$i", "run2-$i")
}

# 5. swap
if ($ReplaceDir -and (Test-Path -LiteralPath $ReplaceDir) -and (Test-Path -LiteralPath $calls)) {
    $have = @{}
    Get-ChildItem -LiteralPath $ReplaceDir -Filter '*.dxil' | ForEach-Object { $have[$_.Name.Split('.')[0].ToLowerInvariant()] = $_.Name }
    # Its first call of all (an earlier call of it would run B before the bench in the folder arm).
    $rows = Import-Csv -LiteralPath $calls -Delimiter "`t" | Where-Object { [int]$_.frame -le $Last }
    $hit = $null
    foreach ($r in $rows) {
        foreach ($p in $r.programs.Split('+')) {
            $h = ($p.Trim() -split ' ')[-1]
            if ($have.ContainsKey($h)) { $hit = @($r, $h); break }
        }
        if ($hit) { break }
    }
    if ($hit) {
        $r = $hit[0]; $h = $hit[1]
        $s = "frame=$($r.frame),nth=$($r.nth)"
        $without = Join-Path $Out 'replace-without'
        $variant = Join-Path $Out "variant-$h"
        foreach ($d in @($without, $variant)) { if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force } }
        Copy-Item -LiteralPath $ReplaceDir -Destination $without -Recurse
        New-Item -ItemType Directory -Force -Path $variant | Out-Null
        Get-ChildItem -LiteralPath $without -Recurse -File -Filter "$h.*" | ForEach-Object {
            $rel = $_.FullName.Substring($without.Length).TrimStart('\')
            $dest = Join-Path $variant $rel
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dest) | Out-Null
            Move-Item -LiteralPath $_.FullName -Destination $dest
        }
        Note "`n== swap: program $h ($s). A = the translation (LARP_SHADER_REPLACE=$without), B = its replacement from $ReplaceDir (--micro-variant $variant, made in the same process)"
        $wo = @{ LARP_SHADER_REPLACE = $without }
        $with = @{ LARP_SHADER_REPLACE = $ReplaceDir }
        $null = Invoke-Larp 'swap-pre' @('replay', $Capture, '--micro', $s, '--micro-arm', 'pre', '--out', (Join-Path $Out 'swap-pre')) $wo
        $null = Invoke-Larp 'swap-a' @('replay', $Capture, '--micro', $s, '--micro-arm', 'run', '--micro-base', (Join-Path $Out 'swap-pre'), '--out', (Join-Path $Out 'swap-a')) $wo
        $null = Invoke-Larp 'swap-b' @('replay', $Capture, '--micro', $s, '--micro-arm', 'run', '--micro-variant', $variant, '--micro-base', (Join-Path $Out 'swap-pre'), '--out', (Join-Path $Out 'swap-b')) $wo
        $null = Invoke-Larp 'swap-b-folder' @('replay', $Capture, '--micro', $s, '--micro-arm', 'run', '--micro-base', (Join-Path $Out 'swap-pre'), '--out', (Join-Path $Out 'swap-b-folder')) $with
        Invoke-Diff 'swap-diff' @('swap-pre', 'swap-a', 'swap-b', 'swap-b-folder')
        $null = Invoke-Larp 'swap-time' @('replay', $Capture, '--micro', $s, '--micro-variant', $variant, '--micro-reps', "$Reps", '--out', (Join-Path $Out 'swap-time')) $wo
        $null = Invoke-Larp 'swap-time-folder' @('replay', $Capture, '--micro', $s, '--micro-reps', "$Reps", '--out', (Join-Path $Out 'swap-time-folder')) $with
        Invoke-Diff 'swap-timing' @('swap-time', 'swap-time-folder')
    } else {
        Note "`n== swap: no replacement in $ReplaceDir is for a program of frames $First..$Last"
    }
}

# 6. in-frame
if ($InFrameTiming -and (Test-Path -LiteralPath $InFrameTiming)) {
    $lines = Get-Content -LiteralPath $InFrameTiming
    $keep = @($lines[0]) + @($lines | Select-Object -Skip 1 | Where-Object { $f = [int]($_.Split(',')[0]); $f -ge $First -and $f -le $Last })
    Set-Content -LiteralPath (Join-Path $Out 'inframe-timing.csv') -Value $keep
}
if ($script:stopAll) { Note "`nSTOPPED: $script:stopAll" }
Note "`ndone $(Get-Date -Format o)"
