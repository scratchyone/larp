@echo off
rem costprobe on windy: compute-only, no window. D3D12 (the game's path) then
rem Vulkan statistics (blackwell-probe). Results in out\. Refuses while larp.exe runs.
setlocal
cd /d "%~dp0"
tasklist /FI "IMAGENAME eq larp.exe" 2>nul | find /I "larp.exe" >nul && (echo larp.exe is running: not starting & exit /b 1)
if not exist out mkdir out
if not exist out\vk\ir mkdir out\vk\ir
echo start %DATE% %TIME% > out\times.txt
start "" /belownormal /wait /b costprobe_d3d12.exe manifest.tsv out\d3d12 --adapter nvidia > out\d3d12.log 2>&1
echo d3d12 rc=%ERRORLEVEL% %TIME% >> out\times.txt
tasklist /FI "IMAGENAME eq larp.exe" 2>nul | find /I "larp.exe" >nul && (echo larp.exe started: skipping Vulkan & exit /b 2)
start "" /belownormal /wait /b blackwell-probe.exe measure dxil --json out\vk\measure.json --md out\vk\measure.md --ir-dir out\vk\ir 2> out\vk.log
echo vk rc=%ERRORLEVEL% %TIME% >> out\times.txt
type out\times.txt
