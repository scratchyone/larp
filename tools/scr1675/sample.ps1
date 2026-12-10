# SCR-1675 passive sampler. Read-only. Run while larp.exe runs (in a Neon slot). Stops itself after $Seconds.
param([int]$Seconds=180,[string]$Out="$env:USERPROFILE\.capy\work\scr1675\run-$(Get-Date -f yyyyMMdd-HHmmss)")
New-Item -ItemType Directory -Force $Out | Out-Null
$q='timestamp,utilization.gpu,utilization.memory,clocks.gr,clocks.sm,clocks.mem,clocks.max.gr,power.draw,power.draw.instant,enforced.power.limit,temperature.gpu,temperature.gpu.tlimit,fan.speed,pstate,pcie.link.gen.gpucurrent,pcie.link.gen.max,pcie.link.width.current,clocks_event_reasons.active,clocks_event_reasons.gpu_idle,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown,clocks_event_reasons.sw_thermal_slowdown,memory.used'
$smi = Start-Process nvidia-smi -ArgumentList "--query-gpu=$q --format=csv -lms 500 -f `"$Out\gpu.csv`"" -WindowStyle Hidden -PassThru
$ctr = '\Processor Information(_Total)\% Processor Performance','\Processor Information(_Total)\% Processor Utility','\Processor Information(_Total)\Processor Frequency','\Processor Information(*)\% Processor Performance','\Processor Information(*)\% Processor Utility','\PhysicalDisk(_Total)\Disk Read Bytes/sec','\PhysicalDisk(_Total)\Disk Write Bytes/sec','\Memory\Available MBytes'
$tp = Start-Process typeperf -ArgumentList (($ctr | % { "`"$_`"" }) -join ' '),'-si','1','-sc',"$Seconds",'-f','CSV','-o',"`"$Out\cpu.csv`"",'-y' -WindowStyle Hidden -PassThru
$pm = $null; $pmExe = "$env:USERPROFILE\.capy\work\scr1675\PresentMon.exe"
if (Test-Path $pmExe) { $pm = Start-Process $pmExe -ArgumentList '--process_name','larp.exe','--output_file',"`"$Out\present.csv`"",'--timed',"$Seconds",'--terminate_after_timed','--no_console_stats','--stop_existing_session','--session_name','scr1675' -WindowStyle Hidden -PassThru }
"pids nvidia-smi=$($smi.Id) typeperf=$($tp.Id) presentmon=$($pm.Id)" | Tee-Object "$Out\pids.txt"
Start-Sleep ($Seconds + 3)
foreach ($p in @($smi,$tp,$pm)) { if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force } }   # exact PIDs we started
"done $Out"
