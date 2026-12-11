<#
.SYNOPSIS
  The hot A/B session's numbers (tools/hotab/hotab.ps1 runs it at the end).

.DESCRIPTION
  Reads <Dir>\frames.csv and <Dir>\passes.csv (larp_core::hotab) and prints:
  - per lap: mean frame time, card busy (frame minus card idle), card time
    per queue (LARP_CARD_TIMES timestamps), draws; screenshot frames left out;
  - the A/A check of the AA laps: are aligned frames the same (route time,
    draws), and how far apart their times are, frame by frame and per lap;
  - the ABBA blocks: per block B minus A (the mean of its two B laps minus
    the mean of its two A laps), their mean, sd, 95% t interval and an exact
    sign-flip permutation p; the within-arm spread of lap means;
  - the passes whose card time moved most (per frame, B minus A).
  Laps are labelled W* (warm-up, skipped), AA* (A/A), A<n>, B<n>.
  Several -Dir (one per route) are reported each and pooled by block.
#>
param([Parameter(Mandatory = $true)][string[]]$Dir)
$ErrorActionPreference = 'Stop'
$inv = [System.Globalization.CultureInfo]::InvariantCulture
function N([string]$s) { return [double]::Parse($s, $inv) }
function F([double]$v, [int]$d = 3) { return $v.ToString("F$d", $inv) }

$T975 = @(0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
    2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
function TQ([int]$df) { if ($df -lt 1) { return [double]::NaN } elseif ($df -le 30) { return $T975[$df] } else { return 1.96 } }
function Mean($xs) { $a = @($xs); if ($a.Count -eq 0) { return [double]::NaN }; return ($a | Measure-Object -Sum).Sum / $a.Count }
function Sd($xs) {
    $a = @($xs); if ($a.Count -lt 2) { return [double]::NaN }
    $m = Mean $a; $s = 0.0; foreach ($x in $a) { $s += ($x - $m) * ($x - $m) }; return [math]::Sqrt($s / ($a.Count - 1))
}
# Exact two-sided sign-flip test of mean(d) = 0 (random flips past 2^16).
function SignFlipP($d) {
    $a = @($d); $n = $a.Count; if ($n -eq 0) { return [double]::NaN }
    $obs = [math]::Abs((Mean $a)); $hit = 0; $tot = 0
    if ($n -le 16) {
        for ($mask = 0; $mask -lt [math]::Pow(2, $n); $mask++) {
            $s = 0.0; for ($i = 0; $i -lt $n; $i++) { if ($mask -band (1 -shl $i)) { $s -= $a[$i] } else { $s += $a[$i] } }
            if ([math]::Abs($s / $n) -ge $obs - 1e-12) { $hit++ }; $tot++
        }
    } else {
        $rng = New-Object System.Random 3176
        for ($r = 0; $r -lt 20000; $r++) {
            $s = 0.0; foreach ($x in $a) { if ($rng.Next(2) -eq 1) { $s -= $x } else { $s += $x } }
            if ([math]::Abs($s / $n) -ge $obs - 1e-12) { $hit++ }; $tot++
        }
    }
    return $hit / $tot
}

$metrics = @('frame_ms', 'busy_ms', 'card_gfx_ms', 'card_compute_ms', 'draws')
$pooled = @{}; foreach ($m in $metrics) { $pooled[$m] = @() }

foreach ($d in $Dir) {
    $rows = @(Import-Csv (Join-Path $d 'frames.csv') | Where-Object { $_.kind -eq 'lap' -and $_.shot -eq '0' })
    $laps = [ordered]@{}
    foreach ($r in $rows) {
        if ($r.label -like 'W*') { continue }
        if (-not $laps.Contains($r.label)) { $laps[$r.label] = New-Object System.Collections.ArrayList }
        [void]$laps[$r.label].Add($r)
    }
    "== $d"
    "per lap (means per frame):"
    "  lap      frames  frame_ms  busy_ms  card_gfx  card_cmp  draws"
    $lapMean = @{}
    foreach ($l in $laps.Keys) {
        $rs = $laps[$l]; $mm = @{}
        foreach ($m in $metrics) { $mm[$m] = Mean ($rs | ForEach-Object { N $_.$m }) }
        $lapMean[$l] = $mm
        "  {0,-8} {1,6}  {2,8}  {3,7}  {4,8}  {5,8}  {6,6}" -f $l, $rs.Count, (F $mm.frame_ms), (F $mm.busy_ms), (F $mm.card_gfx_ms), (F $mm.card_compute_ms), (F $mm.draws 0)
    }

    # The A/A check: aligned frames of AA1 and AA2.
    if ($laps.Contains('AA1') -and $laps.Contains('AA2')) {
        # Aligned by the route's time (its game frame), not the session's frame k:
        # the route steps on the script thread and presents count on another, so
        # k can be a frame off.
        $a1 = @{}; foreach ($r in $laps['AA1']) { $a1[$r.route_t] = $r }
        $dd = @(); $same = 0; $n = 0; $dfm = @(); $dgpu = @()
        foreach ($r in $laps['AA2']) {
            if (-not $a1.ContainsKey($r.route_t)) { continue }
            $o = $a1[$r.route_t]; $n++
            $ddraw = (N $r.draws) - (N $o.draws); $dd += [math]::Abs($ddraw); if ($ddraw -eq 0) { $same++ }
            $dfm += (N $r.frame_ms) - (N $o.frame_ms)
            $dgpu += ((N $r.card_gfx_ms) + (N $r.card_compute_ms)) - ((N $o.card_gfx_ms) + (N $o.card_compute_ms))
        }
        "A/A (AA2 vs AA1, $n frames at the same route time):"
        "  draws: the same on {0} of {1} frames, mean |difference| {2}" -f $same, $n, (F (Mean $dd) 1)
        "  frame_ms: mean difference {0}, sd per frame {1}; card ms (both queues): mean {2}, sd per frame {3}" -f (F (Mean $dfm)), (F (Sd $dfm)), (F (Mean $dgpu)), (F (Sd $dgpu))
        $x = @(); $y = @()
        foreach ($r in $laps['AA2']) { if ($a1.ContainsKey($r.route_t)) { $x += N $a1[$r.route_t].frame_ms; $y += N $r.frame_ms } }
        $mx = Mean $x; $my = Mean $y; $sxy = 0.0; $sxx = 0.0; $syy = 0.0
        for ($i = 0; $i -lt $x.Count; $i++) { $sxy += ($x[$i] - $mx) * ($y[$i] - $my); $sxx += ($x[$i] - $mx) * ($x[$i] - $mx); $syy += ($y[$i] - $my) * ($y[$i] - $my) }
        $corr = if ($sxx -gt 0 -and $syy -gt 0) { $sxy / [math]::Sqrt($sxx * $syy) } else { [double]::NaN }
        $sameShare = if ($n -gt 0) { $same / $n } else { 0 }
        $pass = ($sameShare -ge 0.95) -and ($corr -ge 0.9)
        "  frame_ms correlation frame by frame: {0}" -f (F $corr)
        "  A/A {0}: draws identical on {1}% of aligned frames (bar 95%), frame-time correlation {2} (bar 0.9)" -f $(if ($pass) { 'PASS' } else { 'FAIL' }), (F (100 * $sameShare) 1), (F $corr)
    }

    # ABBA blocks: A(4i+1) B(2i+1) B(2i+2) A(4i+2)... labelled A1 B1 B2 A2, A3 B3 B4 A4, ...
    $blocks = @()
    for ($i = 1; $laps.Contains("A$(2*$i-1)") -and $laps.Contains("A$(2*$i)") -and $laps.Contains("B$(2*$i-1)") -and $laps.Contains("B$(2*$i)"); $i++) {
        $blocks += , @("A$(2*$i-1)", "A$(2*$i)", "B$(2*$i-1)", "B$(2*$i)")
    }
    "ABBA: $($blocks.Count) blocks (each B minus A: mean of its two B laps minus its two A laps)"
    "  metric           B-A mean    sd(blocks)  95% CI                 sign-flip p   A spread  B spread"
    foreach ($m in $metrics) {
        $diffs = @(); foreach ($b in $blocks) { $diffs += (($lapMean[$b[2]].$m + $lapMean[$b[3]].$m) - ($lapMean[$b[0]].$m + $lapMean[$b[1]].$m)) / 2 }
        $pooled[$m] += $diffs
        $aS = Sd ($laps.Keys | Where-Object { $_ -match '^A\d+$' } | ForEach-Object { $lapMean[$_].$m })
        $bS = Sd ($laps.Keys | Where-Object { $_ -match '^B\d+$' } | ForEach-Object { $lapMean[$_].$m })
        $mu = Mean $diffs; $sd = Sd $diffs; $h = (TQ ($diffs.Count - 1)) * $sd / [math]::Sqrt([math]::Max(1, $diffs.Count))
        "  {0,-15} {1,9}   {2,9}   [{3,8}, {4,8}]   {5,8}   {6,8}  {7,8}" -f $m, (F $mu), (F $sd), (F ($mu - $h)), (F ($mu + $h)), (F (SignFlipP $diffs) 4), (F $aS), (F $bS)
    }

    # Passes: per frame, B minus A per block, the largest by size.
    $pf = Join-Path $d 'passes.csv'
    if (Test-Path $pf) {
        $pass = @{}
        foreach ($p in (Import-Csv $pf)) { $pass["$($p.label)|$($p.queue)|$($p.name)"] = N $p.ms_per_frame }
        $names = @($pass.Keys | ForEach-Object { $_.Split('|', 2)[1] } | Sort-Object -Unique)
        $moved = @()
        foreach ($nm in $names) {
            $diffs = @()
            foreach ($b in $blocks) {
                $g = { param($l) $k = "$l|$nm"; if ($pass.ContainsKey($k)) { $pass[$k] } else { 0.0 } }
                $diffs += ((& $g $b[2]) + (& $g $b[3]) - (& $g $b[0]) - (& $g $b[1])) / 2
            }
            if ($diffs.Count -gt 0) { $moved += [pscustomobject]@{ name = $nm; mean = (Mean $diffs); sd = (Sd $diffs) } }
        }
        "passes that moved most (card ms per frame, B minus A, mean and sd over blocks):"
        foreach ($x in ($moved | Sort-Object { - [math]::Abs($_.mean) } | Select-Object -First 15)) {
            "  {0,8} ({1,6})  {2}" -f (F $x.mean 4), (F $x.sd 4), $x.name
        }
    }
}

if ($Dir.Count -gt 1) {
    "== pooled over $($Dir.Count) sessions (blocks of all routes)"
    foreach ($m in $metrics) {
        $diffs = $pooled[$m]; $mu = Mean $diffs; $sd = Sd $diffs; $h = (TQ ($diffs.Count - 1)) * $sd / [math]::Sqrt([math]::Max(1, $diffs.Count))
        "  {0,-15} B-A {1} (sd {2}, 95% CI [{3}, {4}], sign-flip p {5}, {6} blocks)" -f $m, (F $mu), (F $sd), (F ($mu - $h)), (F ($mu + $h)), (F (SignFlipP $diffs) 4), $diffs.Count
    }
}
