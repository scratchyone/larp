<#
.SYNOPSIS
  Hot A/B driver: flips one change inside one running game session and flies
  the same stretch of a bench route again and again (laps), A and B in turn.

.DESCRIPTION
  The game runs with LARP_HOTAB_DIR=<Dir> (the run's own scratch folder),
  LARP_BENCH_ROUTE=<route>, LARP_BENCH_FRAME_LOCK=<fps>, LARP_BENCH_SEED=<n>
  and LARP_CARD_TIMES=1 (per-pass card time). This script writes commands to
  <Dir>\hotab.cmd and reads <Dir>\hotab.out (larp_core::hotab's doc).

  Order: -WarmLaps warm-up laps (label W, not measured), then -AALaps A laps
  in a row (the A/A noise check), then -Blocks blocks of A B B A (ABBA, so a
  linear drift cancels). The flip happens between laps, while the camera
  holds at the lap's start; each lap then holds -Settle more frames there
  (traffic and pedestrians cleared and filled again) before it flies.

  Arms are switched one of two ways:
    -Switch NAME -AValue a -BValue b   a registered flip-safe switch (`set`)
    -ReplaceDir <folder> -PackDir <folder>
                                       the shader replacement folder: A is the
                                       folder as it is at the start (empty or a
                                       live set); B copies the pack's files over
                                       it, A puts back what they replaced and
                                       removes the rest; then `reload <arm>`
  The engine refuses a switch that is not flip-safe; the script stops then.

  When done it writes <Dir>\report.txt (hotab-report.ps1) and prints it.

.EXAMPLE
  .\hotab.ps1 -Dir C:\larp\scratch\h3176\run1 -ReplaceDir C:\larp\scratch\c12\replace `
     -PackDir C:\larp\scratch\c12\cs-only -From 0 -Len 20 -Blocks 4
#>
param(
    [Parameter(Mandatory = $true)][string]$Dir,
    [string]$Switch,
    [string]$AValue,
    [string]$BValue,
    [string]$ReplaceDir,
    [string]$PackDir,
    [double]$From = 0,
    [double]$Len = 20,
    [int]$Settle = 90,
    [string]$Shots = '',
    [int]$WarmLaps = 1,
    [int]$AALaps = 2,
    [int]$Blocks = 4,
    [int]$ReadyTimeoutS = 600,
    [int]$LapTimeoutS = 180
)
$ErrorActionPreference = 'Stop'

$cmdFile = Join-Path $Dir 'hotab.cmd'
$outFile = Join-Path $Dir 'hotab.out'
if ($Blocks -gt 0 -and -not $Switch -and -not $ReplaceDir) { throw 'give -Switch (with -AValue/-BValue) or -ReplaceDir with -PackDir (or -Blocks 0 for A/A laps only)' }
if ($ReplaceDir -and -not $PackDir) { throw '-ReplaceDir needs -PackDir' }
foreach ($bad in @('C:\larp\cache', 'C:\larp\data')) {
    if ($Dir.TrimEnd('\').ToLower().StartsWith($bad.ToLower())) { throw "-Dir may not be inside $bad" }
}

$script:seq = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() * 10
$script:outAt = 0
function Send([string]$line) {
    $script:seq++
    $text = "$($script:seq) $line"
    for ($try = 0; ; $try++) {
        try { [System.IO.File]::AppendAllText($cmdFile, "$text`n"); break }
        catch [System.IO.IOException] { if ($try -ge 50) { throw }; Start-Sleep -Milliseconds 20 }
    }
    Write-Host "> $text"
    return $script:seq
}
# Waits for the line answering command $n; returns it.
function Await([long]$n, [int]$timeoutS) {
    $deadline = (Get-Date).AddSeconds($timeoutS)
    while ((Get-Date) -lt $deadline) {
        if (Test-Path $outFile) {
            $lines = @(Get-Content $outFile -ErrorAction SilentlyContinue)
            for ($i = $script:outAt; $i -lt $lines.Count; $i++) {
                if ($lines[$i] -match "^$n (ok|refused|failed) ") {
                    $script:outAt = $i + 1
                    Write-Host "< $($lines[$i])"
                    return $lines[$i]
                }
            }
        }
        Start-Sleep -Milliseconds 100
    }
    throw "no answer to command $n in $timeoutS s"
}

$script:packFiles = @()
if ($ReplaceDir) {
    $root = (Resolve-Path $PackDir).Path.TrimEnd('\')
    $script:packFiles = @(Get-ChildItem -Path $root -Recurse -File | ForEach-Object { $_.FullName.Substring($root.Length + 1) })
    if ($script:packFiles.Count -eq 0) { throw "no files in $PackDir" }
    # A is the folder as it is at the start (empty, or a live set). A pack file
    # that would replace one of A's is kept aside and put back for A.
    $script:backup = Join-Path $Dir 'hotab-a-files'
    foreach ($f in $script:packFiles) {
        $dst = Join-Path $ReplaceDir $f
        if (Test-Path -LiteralPath $dst) {
            $keep = Join-Path $script:backup $f
            New-Item -ItemType Directory -Force -Path (Split-Path $keep) | Out-Null
            Copy-Item -LiteralPath $dst -Destination $keep -Force
        }
    }
    $kept = @(Get-ChildItem -Path $script:backup -Recurse -File -ErrorAction SilentlyContinue).Count
    Write-Host "hotab: pack of $($script:packFiles.Count) files; $kept of them replace A's own (kept aside for A)"
}

$script:arm = 'A'
function Flip([string]$to) {
    if ($to -eq $script:arm) { return }
    if ($Switch) {
        $v = if ($to -eq 'B') { $BValue } else { $AValue }
        $r = Await (Send "set $Switch=$v") 30
    } else {
        foreach ($f in $script:packFiles) {
            $dst = Join-Path $ReplaceDir $f
            if ($to -eq 'B') {
                New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
                Copy-Item -LiteralPath (Join-Path $PackDir $f) -Destination $dst -Force
            } else {
                $keep = Join-Path $script:backup $f
                if (Test-Path -LiteralPath $keep) { Copy-Item -LiteralPath $keep -Destination $dst -Force }
                elseif (Test-Path -LiteralPath $dst) { Remove-Item -LiteralPath $dst -Force }
            }
        }
        $r = Await (Send "reload $to") 300
    }
    if ($r -notmatch ' ok ') { throw "the flip to $to was refused: $r" }
    $script:arm = $to
}

$shotsOpt = ''
if ($Shots) { $shotsOpt = " shots=$Shots" }
$lapOpts = "from=$From len=$Len settle=$Settle$shotsOpt"

# The first lap waits for the route to be flying (refused until then).
function Lap([string]$label) {
    $deadline = (Get-Date).AddSeconds($ReadyTimeoutS)
    while ($true) {
        $r = Await (Send "lap $label $lapOpts") $LapTimeoutS
        if ($r -match ' ok lap ') { return }
        if ($r -match 'no frame-locked path flight' -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 5; continue }
        throw "lap $label failed: $r"
    }
}

$order = @()
for ($i = 1; $i -le $WarmLaps; $i++) { $order += , @('A', "W$i") }
for ($i = 1; $i -le $AALaps; $i++) { $order += , @('A', "AA$i") }
$na = 0; $nb = 0
for ($b = 1; $b -le $Blocks; $b++) {
    foreach ($arm in @('A', 'B', 'B', 'A')) {
        if ($arm -eq 'A') { $na++; $order += , @('A', "A$na") } else { $nb++; $order += , @('B', "B$nb") }
    }
}
Write-Host "hotab: $($order.Count) laps of $Len s from $From s, settle $Settle frames"
$began = Get-Date
foreach ($step in $order) {
    Flip $step[0]
    Lap $step[1]
}
Flip 'A'
Send "mark done" | Out-Null
Write-Host ("hotab: all laps flown in {0:N0} s" -f ((Get-Date) - $began).TotalSeconds)
Start-Sleep -Seconds 3

$report = Join-Path $PSScriptRoot 'hotab-report.ps1'
& $report -Dir $Dir | Tee-Object -FilePath (Join-Path $Dir 'report.txt')
