<#
# WITHDRAWN 2026-12-10: device-wide GPU-metrics sampling coincided with a GPU hang (0x887A0006) on a live larp.exe. Do not run it against larp; use gpuprof counters mode instead.
.SYNOPSIS
  One speed-of-light sample: Nsight Systems GPU Metrics (gb20x-top) around one
  larp gpuprof capture. Rides on a boot that is already in the world: no
  extra boot, nothing injected into larp.exe, no window.

.DESCRIPTION
  1. Makes sure the Nsight Systems CLI is unpacked under -NsysRoot (an
     administrative extract of NVIDIA's public MSI: nothing is installed
     system-wide). Skipped when nsys.exe is already there.
  2. Starts a device-wide GPU-metrics session for -Seconds (needs an elevated
     shell: GPU performance counters are admin-only on GeForce by default).
  3. -ArmDelay seconds in, arms larp's one-frame capture by creating
     gpuprof.arm in larp's logs folder (builds with the scriptable arm), or
     waits for someone to press the profile key (-Arm key).
  4. Exports the report to SQLite and copies it, plus the newest
     gpu-profile-*.json and .txt, into -OutDir\<stamp>\.

  Output holds only counters, timestamps and program hashes. Early stop: the
  script ends as soon as both files exist.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File run-windy-sol.ps1 -LogsDir C:\larp\bin-unified\logs
#>
param(
    [Parameter(Mandatory = $true)][string]$LogsDir,
    [string]$NsysRoot = 'C:\larp\tools\nsys',
    [string]$OutDir = 'C:\larp\sol',
    [int]$Seconds = 4,
    [double]$ArmDelay = 1.5,
    [int]$FrequencyHz = 100000,
    [string]$MetricSet = 'gb20x-top',
    [ValidateSet('file', 'key')][string]$Arm = 'file',
    [string]$MsiUrl = 'https://developer.nvidia.com/downloads/assets/tools/secure/nsight-systems/2026_6/nsightsystems-2026.6.1.251-39333969.msi'
)
$ErrorActionPreference = 'Stop'

function Say($m) { Write-Host ("[sol {0:HH:mm:ss.fff}] {1}" -f (Get-Date), $m) }

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { throw 'run elevated: GPU metrics need administrator rights' }
if (-not (Test-Path $LogsDir)) { throw "no logs folder $LogsDir" }
$larp = Get-Process -Name larp -ErrorAction SilentlyContinue
if (-not $larp) { throw 'larp.exe is not running: start this on a boot that is already in the world' }
Say ("larp.exe PID(s): {0}" -f (($larp | ForEach-Object Id) -join ','))

# 1. nsys CLI
$nsys = Get-ChildItem -Path $NsysRoot -Recurse -Filter nsys.exe -ErrorAction SilentlyContinue |
    Where-Object { $_.DirectoryName -like '*target-windows-x64*' } | Select-Object -First 1
if (-not $nsys) {
    New-Item -ItemType Directory -Force -Path $NsysRoot | Out-Null
    $msi = Join-Path $env:TEMP 'nsys-cli.msi'
    Say "downloading Nsight Systems MSI"
    Invoke-WebRequest -Uri $MsiUrl -OutFile $msi -UseBasicParsing
    Say "administrative extract to $NsysRoot"
    $p = Start-Process msiexec.exe -ArgumentList @('/a', "`"$msi`"", '/qn', "TARGETDIR=`"$NsysRoot`"") -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "msiexec /a exit $($p.ExitCode)" }
    Remove-Item $msi -Force
    $nsys = Get-ChildItem -Path $NsysRoot -Recurse -Filter nsys.exe | Where-Object { $_.DirectoryName -like '*target-windows-x64*' } | Select-Object -First 1
    if (-not $nsys) { throw 'nsys.exe not found after extract' }
}
$nsysExe = $nsys.FullName
Say "nsys: $nsysExe"

# Pick the NVIDIA device and check the metric set exists on it.
$devs = & $nsysExe profile --gpu-metrics-devices=help 2>&1 | Out-String
Say ("devices:`n" + $devs.Trim())
$m = [regex]::Match($devs, '(?m)^\s*(\d+)\s*[:\-].*NVIDIA')
$dev = if ($m.Success) { $m.Groups[1].Value } else { '0' }
$sets = & $nsysExe profile --gpu-metrics-devices=$dev --gpu-metrics-set=help 2>&1 | Out-String
if ($sets -notmatch [regex]::Escape($MetricSet)) { throw "metric set $MetricSet not offered for device $dev`n$sets" }

# 2. GPU metrics session
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$dest = Join-Path $OutDir $stamp
New-Item -ItemType Directory -Force -Path $dest | Out-Null
$rep = Join-Path $dest 'gpumetrics'
$before = Get-Date
$args = @('profile', '--trace=none', '--sample=none', '--cpuctxsw=none',
    "--gpu-metrics-devices=$dev", "--gpu-metrics-set=$MetricSet", "--gpu-metrics-frequency=$FrequencyHz",
    "--duration=$Seconds", '--force-overwrite=true', '-o', $rep,
    'cmd.exe', '/c', "ping -n $($Seconds + 2) 127.0.0.1 >nul")
Say "nsys $($args -join ' ')"
$proc = Start-Process -FilePath $nsysExe -ArgumentList $args -NoNewWindow -PassThru `
    -RedirectStandardOutput (Join-Path $dest 'nsys.out.txt') -RedirectStandardError (Join-Path $dest 'nsys.err.txt')

# 3. arm the one-frame capture inside the window
Start-Sleep -Milliseconds ([int]($ArmDelay * 1000))
if ($Arm -eq 'file') {
    Set-Content -Path (Join-Path $LogsDir 'gpuprof.arm') -Value $stamp
    Say 'armed via gpuprof.arm'
} else {
    Say 'press the profile key (F11) now'
}

$proc.WaitForExit(($Seconds + 60) * 1000) | Out-Null
if (-not $proc.HasExited) { throw "nsys did not finish (PID $($proc.Id)); stop it by that PID" }
Say "nsys exit $($proc.ExitCode)"

# 4. the capture's files, then the SQLite export
$json = $null
for ($i = 0; $i -lt 40 -and -not $json; $i++) {
    $json = Get-ChildItem -Path $LogsDir -Filter 'gpu-profile-*.json' -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -gt $before -and $_.Name -ne 'gpu-profile-latest.json' } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $json) { Start-Sleep -Milliseconds 250 }
}
if ($json) { Copy-Item $json.FullName $dest } else { Say 'WARNING: no new gpu-profile-*.json (build without the JSON export, or the key was not pressed)' }
$txt = Join-Path $LogsDir 'gpu-profile-latest.txt'
if ((Test-Path $txt) -and ((Get-Item $txt).LastWriteTime -gt $before)) { Copy-Item $txt $dest }

$repFile = Get-ChildItem -Path $dest -Filter 'gpumetrics*.nsys-rep' | Select-Object -First 1
if (-not $repFile) { throw 'no .nsys-rep written' }
& $nsysExe export --type sqlite --force-overwrite true -o (Join-Path $dest 'gpumetrics.sqlite') $repFile.FullName | Out-Null
Say "done: $dest"
Get-ChildItem $dest | ForEach-Object { Say ("  {0,12:N0}  {1}" -f $_.Length, $_.Name) }
