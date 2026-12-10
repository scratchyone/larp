<#
.SYNOPSIS
  Replay regression oracle (HOME-3152, SCR-1745): a candidate build replays every capture of a
  library; each replay is diffed against the base build's replay (the golden, kept per base build),
  the capture's live golden oracle and live PNGs; a differing frame is bisected to its first
  differing submission and draw; tools/replay/oracle.py gives the verdict under the exactness tiers.

.DESCRIPTION
  Windows PowerShell 5.1. One command, unattended:
    powershell -NoProfile -ExecutionPolicy Bypass -File tools\replay\oracle.ps1 -Manifest oracle.json

  The manifest (JSON):
    {
      "name": "cndmask-2095",
      "library": "C:\\larp\\scratch\\oracle\\library",  // every sub-folder holding calls.bin is a capture
      "captures": [],                                    // optional: capture folders (or {"path","frames","env","trim"})
      "golden": "C:\\larp\\scratch\\oracle\\golden",      // optional: the base plays' cache (default <library>\.golden)
      "stub": "C:\\larp\\bin-unified\\larp.exe",
      "tier": "fix",                                     // exact | perceptual | fix (see oracle.py)
      "frames": "",                                      // optional --frames for every capture
      "timeout_seconds": 300,                            // per play
      "env": { "LARP_GAME_DIR": "..." },                 // both builds
      "files": [],                                       // copied into both bins
      "base":      { "dll": "C:\\...\\base.dll", "env": {} },
      "candidate": { "dll": "C:\\...\\cand.dll", "env": { "LARP_PERCEPTUAL": "1022" } },
      "bisect": true,             // probe + draw-level bisect of each capture's first differing frame
      "bisect_max_steps": 16,     // cut plays per arm at most
      "checkpoint_keys": "all",   // all | differing (hash only the frame's differing pieces at checkpoints)
      "maps": true,               // heatmaps beside the verdict (game-derived: stays on windy)
      "out": "C:\\larp\\scratch\\oracle\\runs"
    }
  A capture's own "frames", "env" and "trim" (LARP_REPLAY_TRIM=1) come from its "captures" entry, else
  from oracle.json in its folder.

  Per capture: the base plays twice (determinism) unless the golden cache already holds those two
  plays for this base DLL + env + frames (<library>\.golden\<capture>\<key>); the candidate plays
  once. Equal everywhere: done. Otherwise both builds play again with LARP_REPLAY_CHECKPOINTS at the
  first differing frame (and the differing pieces dumped), then cut plays bisect that frame's first
  differing submission to the work call. Every play is hidden, stopped past its timeout, and
  everything stops if PlayGTAVI.exe runs or a play shows a window (exact PIDs only).

  Last stdout line: `DONE <out> <verdict> ...` or `FAIL <reason>`. <out>\summary.md|json and each
  <capture>\verdict\verdict.md|json|frames.csv hold metrics only; plays, dumps and maps stay on windy.
#>
param(
    [Parameter(Mandatory = $true)][string]$Manifest,
    [string]$Out,
    [string]$Python
)

Set-StrictMode -Version 2
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'replaylib.ps1')

try { $m = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json } catch { Fail "manifest $Manifest is not readable JSON: $($_.Exception.Message)" }

$name = [string](Get-Field $m 'name' 'oracle')
$library = ([string](Get-Field $m 'library' '')).TrimEnd('\', '/')
$stub = [string](Get-Field $m 'stub' '')
$tier = [string](Get-Field $m 'tier' 'exact')
$framesAll = [string](Get-Field $m 'frames' '')
$timeout = [int](Get-Field $m 'timeout_seconds' 300)
$common = Get-EnvMap (Get-Field $m 'env' $null)
$commonFiles = @(Get-Field $m 'files' @())
$doBisect = [bool](Get-Field $m 'bisect' $true)
$maxSteps = [int](Get-Field $m 'bisect_max_steps' 16)
$cpKeys = [string](Get-Field $m 'checkpoint_keys' 'all')
$maps = [bool](Get-Field $m 'maps' $true)

if ($tier -notin @('exact', 'perceptual', 'fix')) { Fail "tier is exact, perceptual or fix, not '$tier'" }
if (-not $stub -or -not (Test-Path -LiteralPath $stub -PathType Leaf)) { Fail "stub larp.exe '$stub' not found" }
$captures = @()
$capCfg = @{}
if ($library) {
    if (-not (Test-Path -LiteralPath $library -PathType Container)) { Fail "library '$library' not found" }
    $captures += @(Get-ChildItem -LiteralPath $library -Directory | Where-Object { $_.Name -ne '.golden' -and (Test-Path -LiteralPath (Join-Path $_.FullName 'calls.bin')) } | ForEach-Object { $_.FullName })
}
foreach ($c in @(Get-Field $m 'captures' @())) {
    $cfgEntry = $null
    if ($c -isnot [string]) { $cfgEntry = $c; $c = [string](Get-Field $c 'path' '') }
    $c = ([string]$c).TrimEnd('\', '/')
    if (-not (Test-Path -LiteralPath (Join-Path $c 'calls.bin') -PathType Leaf)) { Fail "capture '$c' has no calls.bin" }
    $captures += $c
    if ($cfgEntry) { $capCfg[$c] = $cfgEntry }
}
$captures = @($captures | Sort-Object -Unique)
$goldenRoot = [string](Get-Field $m 'golden' '')
if ($captures.Count -eq 0) { Fail 'no captures (library sub-folders with calls.bin, or "captures")' }
$why = Test-Stop
if ($why) { Fail $why }
$py = Find-Python $Python
if (-not $py) { Fail 'no python (Windows python, or WSL python3) for oracle.py' }
$oraclePy = Join-Path $PSScriptRoot 'oracle.py'

if (-not $Out) {
    $parent = [string](Get-Field $m 'out' 'C:\larp\scratch\oracle\runs')
    $Out = Join-Path $parent ('{0}-{1}' -f $name, (Get-Date -Format 'yyyyMMdd-HHmmss'))
}
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Copy-Item -LiteralPath $Manifest -Destination (Join-Path $Out 'oracle-manifest.json') -Force
$started = Get-Date

# The two builds' bins.
$builds = [ordered]@{}
foreach ($b in 'base', 'candidate') {
    $a = Get-Field $m $b $null
    $dll = [string](Get-Field $a 'dll' '')
    if (-not $dll -or -not (Test-Path -LiteralPath $dll -PathType Leaf)) { Fail "$b`: dll '$dll' not found" }
    $bin = Join-Path $Out "bin-$b"
    New-Item -ItemType Directory -Force -Path $bin | Out-Null
    Copy-Item -LiteralPath $stub -Destination (Join-Path $bin 'larp.exe') -Force
    Copy-Item -LiteralPath $dll -Destination (Join-Path $bin 'larp_engine.dll') -Force
    foreach ($f in @($commonFiles) + @(Get-Field $a 'files' @())) {
        if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { Fail "$b`: file '$f' not found" }
        Copy-Item -LiteralPath $f -Destination $bin -Force
    }
    $runEnv = [ordered]@{}
    foreach ($k in $common.Keys) { $runEnv[$k] = $common[$k] }
    $own = Get-EnvMap (Get-Field $a 'env' $null)
    foreach ($k in $own.Keys) { $runEnv[$k] = $own[$k] }
    if (-not $runEnv.Contains('LARP_SHADER_REPLACE')) {
        $beside = Join-Path (Split-Path -Parent $stub) 'shader-replace'
        if (Test-Path -LiteralPath $beside -PathType Container) { $runEnv['LARP_SHADER_REPLACE'] = $beside }
    }
    if ($runEnv.Contains('LARP_ENGINE_DLL')) { Fail "$b`: LARP_ENGINE_DLL would bypass the bin; give the DLL as 'dll'" }
    $builds[$b] = [ordered]@{ bin = $bin; dll = $dll; dll_sha256 = (Get-Sha256 (Join-Path $bin 'larp_engine.dll')); env = $runEnv }
}
Clear-Secrets
$probeVars = @('LARP_REPLAY_CHECKPOINTS', 'LARP_REPLAY_CHECKPOINT_KEYS', 'LARP_REPLAY_DUMP', 'LARP_REPLAY_CUT', 'LARP_CAPTURE', 'LARP_REPLAY_TRIM')
$touched = @($builds['base'].env.Keys) + @($builds['candidate'].env.Keys) + $probeVars | Sort-Object -Unique

$plays = @()
function Invoke-Play([string]$build, [string]$capture, [string]$dir, [string]$frames, $extra) {
    # One hidden `larp replay` of $capture by $build into $dir; $extra: more env for this play.
    $why = Test-Stop
    if ($why) { Fail "$why (before a play; $Out)" }
    if (Test-Path -LiteralPath $dir) { Remove-Item -LiteralPath $dir -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $info = $builds[$build]
    $e = [ordered]@{}
    foreach ($k in $info.env.Keys) { $e[$k] = $info.env[$k] }
    foreach ($k in $extra.Keys) { $e[$k] = $extra[$k] }
    Set-RunEnv $script:touched $e
    $arguments = @('replay', $capture, "--out=$dir", '--repeat=1')
    if ($frames) { $arguments += "--frames=$frames" }
    $t0 = Get-Date
    $p = Start-Larp $info.bin $arguments (Join-Path $dir 'larp')
    $how = Wait-Larp $p $script:timeout
    $code = $null
    if ($how -eq 'exit') { $code = $p.ExitCode }
    $wall = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    $script:plays += , ([ordered]@{ build = $build; capture = $capture; dir = $dir; pid = $p.Id; exit = $code; ended = $how; wall_s = $wall; env = $extra })
    Write-Host ("play {0} {1}: {2} exit={3} {4}s pid={5}" -f $build, $dir, $how, $code, $wall, $p.Id)
    if ($how -ne 'exit' -and $how -ne 'timeout') { Fail "$how ($Out)" }
    return ($how -eq 'exit' -and $code -eq 0)
}

function Invoke-Oracle([object[]]$arguments) {
    $r = Invoke-Python $script:py $script:oraclePy $arguments
    $r.out | ForEach-Object { Write-Output "  $_" } | Out-Host
    return $r
}

$results = [ordered]@{}
foreach ($capture in $captures) {
    $cname = Split-Path -Leaf $capture
    $cout = Join-Path $Out $cname
    New-Item -ItemType Directory -Force -Path $cout | Out-Null
    $cm = $null
    $cfg = Join-Path $capture 'oracle.json'
    if ($capCfg.ContainsKey($capture)) { $cm = $capCfg[$capture] }
    elseif (Test-Path -LiteralPath $cfg) { $cm = Get-Content -LiteralPath $cfg -Raw | ConvertFrom-Json }
    $frames = [string](Get-Field $cm 'frames' $framesAll)
    $capEnv = Get-EnvMap (Get-Field $cm 'env' $null)
    if ([bool](Get-Field $cm 'trim' $false)) { $capEnv['LARP_REPLAY_TRIM'] = '1' }
    foreach ($k in $capEnv.Keys) { if ($k -notin $touched) { $script:touched += $k } }
    $res = [ordered]@{ capture = $capture; frames = $frames; verdict = $null; notes = @() }

    # The golden: the base build's two plays, kept per base DLL + env + frames.
    $pairs = @($builds['base'].env.GetEnumerator()) + @($capEnv.GetEnumerator()) | ForEach-Object { "$($_.Key)=$($_.Value)" }
    $keyText = $builds['base'].dll_sha256 + '|' + ($pairs -join ';') + '|' + $frames
    $key = ([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($keyText))) -replace '-', '').Substring(0, 16).ToLowerInvariant()
    $groot = $goldenRoot
    if (-not $groot) { $groot = Join-Path (Split-Path -Parent $capture) '.golden' }
    $gold = Join-Path (Join-Path $groot $cname) $key
    $g1, $g2 = (Join-Path $gold 'r1'), (Join-Path $gold 'r2')
    if ((Test-Path -LiteralPath (Join-Path $gold 'done')) -and (Test-Path -LiteralPath $g1) -and (Test-Path -LiteralPath $g2)) {
        Write-Host "golden ${cname}: kept ($gold)"
        $res.notes += "golden reused: $gold"
    } else {
        $ok = $true
        foreach ($g in $g1, $g2) {
            $e = [ordered]@{}
            foreach ($k in $capEnv.Keys) { $e[$k] = $capEnv[$k] }
            $e['LARP_CAPTURE'] = Join-Path $g 'png'
            $ok = (Invoke-Play 'base' $capture $g $frames $e) -and $ok
        }
        if (-not $ok) { $res.verdict = 'FAIL'; $res.notes += 'a base play failed'; $results[$cname] = $res; continue }
        Set-Content -LiteralPath (Join-Path $gold 'done') -Value $builds['base'].dll_sha256
    }

    # The candidate.
    $cand = Join-Path $cout 'cand'
    $e = [ordered]@{}
    foreach ($k in $capEnv.Keys) { $e[$k] = $capEnv[$k] }
    $e['LARP_CAPTURE'] = Join-Path $cand 'png'
    if (-not (Invoke-Play 'candidate' $capture $cand $frames $e)) {
        $res.verdict = 'FAIL'; $res.notes += 'the candidate play failed (see its larp.err.txt)'; $results[$cname] = $res; continue
    }
    $keys = Join-Path $cout 'differing-keys.tsv'
    $c = Invoke-Oracle @('compare', "@$g1", "@$cand", '--out', "@$(Join-Path $cout 'compare.json')", '--keys-out', "@$keys")
    $det = Invoke-Oracle @('compare', "@$g1", "@$g2")
    $nondet = @((@($det.out | Where-Object { $_ -like 'DIFFERING *' })[0] -replace '^DIFFERING\s*', '') -split ',' | Where-Object { $_ })
    $diffs = @((@($c.out | Where-Object { $_ -like 'DIFFERING *' })[0] -replace '^DIFFERING\s*', '') -split ',' | Where-Object { $_ -and $_ -notin $nondet })

    $vargs = @('verdict', '--capture', "@$capture", '--base', "@$g1", '--base2', "@$g2", '--cand', "@$cand", '--tier', $tier, '--out', "@$(Join-Path $cout 'verdict')")
    if ($maps) { $vargs += '--maps' }
    if ($diffs.Count -gt 0 -and $doBisect) {
        $f = [int]$diffs[0]
        $pa, $pb = (Join-Path $cout 'probe-base'), (Join-Path $cout 'probe-cand')
        $pframes = $frames
        if (-not $pframes) { $pframes = "0:$($f + 1)" }
        foreach ($pair in @(@('base', $pa), @('candidate', $pb))) {
            $e = [ordered]@{}
            foreach ($k in $capEnv.Keys) { $e[$k] = $capEnv[$k] }
            $e['LARP_REPLAY_CHECKPOINTS'] = "$f"
            $e['LARP_REPLAY_DUMP'] = $keys
            if ($cpKeys -eq 'differing') { $e['LARP_REPLAY_CHECKPOINT_KEYS'] = $keys }
            [void](Invoke-Play $pair[0] $capture $pair[1] $pframes $e)
        }
        $state = Join-Path $cout 'bisect.json'
        $step = Invoke-Oracle @('bisect', 'init', "@$pa", "@$pb", '--frame', "$f", '--state', "@$state")
        $next = @($step.out | Where-Object { $_ -like 'CUT *' -or $_ -like 'DONE *' })[-1]
        $n = 0
        while ($next -like 'CUT *' -and $n -lt $maxSteps) {
            $n++
            $spec = $next.Substring(4)
            $ca, $cb = (Join-Path $cout "cut-base-$n"), (Join-Path $cout "cut-cand-$n")
            foreach ($pair in @(@('base', $ca), @('candidate', $cb))) {
                $e = [ordered]@{}
                foreach ($k in $capEnv.Keys) { $e[$k] = $capEnv[$k] }
                $e['LARP_REPLAY_CUT'] = $spec
                if ($cpKeys -eq 'differing') { $e['LARP_REPLAY_CHECKPOINT_KEYS'] = $keys }
                [void](Invoke-Play $pair[0] $capture $pair[1] $pframes $e)
            }
            $step = Invoke-Oracle @('bisect', 'step', "@$state", "@$ca", "@$cb")
            $next = @($step.out | Where-Object { $_ -like 'CUT *' -or $_ -like 'DONE *' })[-1]
        }
        if ($next -like 'CUT *') { $res.notes += "bisect stopped after $maxSteps steps" }
        $res.first_difference = $next
        $vargs += @('--probe-a', "@$pa", '--probe-b', "@$pb", '--bisect', "@$state")
    }
    $v = Invoke-Oracle $vargs
    $vl = @($v.out | Where-Object { $_ -like 'oracle verdict:*' })
    $res.verdict = if ($v.code -eq 0 -and $vl.Count) { $vl[-1] -replace '^oracle verdict:\s*', '' } else { "error($($v.code))" }
    $res.differing_frames = $diffs
    $res.base_nondeterministic_frames = $nondet
    $results[$cname] = $res
    Write-Host "capture ${cname}: $($res.verdict) ($($diffs.Count) frames differ)"
}
Set-RunEnv $touched ([ordered]@{})

$meta = [ordered]@{ name = $name; tier = $tier; builds = $builds; captures = $results; plays = $plays
                    wall_s = [math]::Round(((Get-Date) - $started).TotalSeconds, 1); started_by = 'tools/replay/oracle.ps1' }
$meta | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $Out 'oracle-runs.json') -Encoding UTF8
$s = Invoke-Oracle @('summary', "@$Out")
$sl = @($s.out | Where-Object { $_ -like 'oracle summary:*' })
$overall = if ($sl.Count) { $sl[-1] -replace '^oracle summary:\s*', '' } else { '?' }
$errors = @($results.Values | Where-Object { $_.verdict -like 'error*' -or @($_.notes | Where-Object { $_ -like '*play failed*' }).Count -gt 0 })
if ($errors.Count) { Fail "$($errors.Count) captures could not be judged; $Out $overall" }
Write-Output ("DONE $Out $overall in {0}s" -f $meta.wall_s)
exit 0
