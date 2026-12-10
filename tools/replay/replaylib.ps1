# Shared by tools/replay/ab.ps1 (HOME-3144) and tools/replay/oracle.ps1 (HOME-3152): manifest fields,
# the run's environment, starting `larp.exe` hidden and stopping it by exact PID, and finding python.
# Windows PowerShell 5.1 (and pwsh 7 for the tests). Dot-source it: . (Join-Path $PSScriptRoot 'replaylib.ps1')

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
    # Rachel is playing: stop now.
    $game = @(Get-Process -Name 'PlayGTAVI' -ErrorAction SilentlyContinue)
    if ($game.Count -gt 0) { return 'PlayGTAVI.exe is running' }
    return $null
}

# Secrets never reach a run.
$SecretPattern = '(?i)(_API_KEY|_TOKEN|_SECRET|_PASSWORD|SSH_KEY)$'

function Clear-Secrets {
    foreach ($k in @([Environment]::GetEnvironmentVariables('Process').Keys)) {
        if ($k -match $SecretPattern) { [Environment]::SetEnvironmentVariable($k, $null, 'Process') }
    }
    [Environment]::SetEnvironmentVariable('LARP_ENGINE_DLL', $null, 'Process')
}

function Set-RunEnv($touched, $runEnv) {
    # A run sets its own variables and removes every other one in $touched.
    foreach ($k in $touched) {
        $v = $null
        if ($runEnv.Contains($k) -and $null -ne $runEnv[$k]) { $v = [string]$runEnv[$k] }
        [Environment]::SetEnvironmentVariable($k, $v, 'Process')
    }
}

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

function To-Wsl([string]$p) {
    $full = [IO.Path]::GetFullPath($p)
    return '/mnt/' + $full.Substring(0, 1).ToLowerInvariant() + ($full.Substring(2) -replace '\\', '/')
}

function Find-Python([string]$explicit) {
    # @{ cmd = @(exe, args...); wsl = $true when paths must be given as /mnt/c/... }, or $null.
    if ($explicit) {
        if ($explicit -like 'wsl*') { return @{ cmd = @($explicit -split '\s+'); wsl = $true } }
        return @{ cmd = @($explicit); wsl = $false }
    }
    if (Get-Command py -ErrorAction SilentlyContinue) { return @{ cmd = @('py', '-3'); wsl = $false } }
    if (Get-Command python -ErrorAction SilentlyContinue) { return @{ cmd = @('python'); wsl = $false } }
    if (Get-Command python3 -ErrorAction SilentlyContinue) { return @{ cmd = @('python3'); wsl = $false } }
    if (Get-Command wsl -ErrorAction SilentlyContinue) { return @{ cmd = @('wsl', '-e', 'python3'); wsl = $true } }
    return $null
}

function Invoke-Python($py, [string]$script, [object[]]$arguments) {
    # Runs `python script args...`; arguments that are paths (FileSystemInfo or strings marked with
    # a leading '@') are translated for WSL. Returns @{ code; out = lines }.
    $conv = {
        param($a)
        if ($a -is [string] -and $a.StartsWith('@')) {
            $path = $a.Substring(1)
            if ($py.wsl) { return (To-Wsl $path) } else { return $path }
        }
        return [string]$a
    }
    $s = $script
    if ($py.wsl) { $s = To-Wsl $script }
    $all = @($py.cmd | Select-Object -Skip 1) + @($s) + @($arguments | ForEach-Object { & $conv $_ })
    $eap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'  # 5.1 turns a native program's stderr into errors
    $out = & $py.cmd[0] @all 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $eap
    return @{ code = $code; out = @($out) }
}
