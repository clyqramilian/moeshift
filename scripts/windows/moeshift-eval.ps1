<#
.SYNOPSIS
    Runs the whole MoEShift Windows evaluation from WINDOWS_TEST.md in one command.

.DESCRIPTION
    Automates the runbook in WINDOWS_TEST.md (build, offline checks, smoke test, Qwen3.6 and
    Flash Next baselines, the tiered runs of section 7b) and packs everything into one zip.
    Every command it runs is the runbook's command; the server is started the runbook's way
    (cmd redirection, so the log is plain UTF-8) and stopped with CTRL_BREAK.

    Stages, in order (default: all):
      prereq          Windows 11, HIP_PATH and clang++.exe, VS 2022 x64 tools, CMake >= 3.23,
                      Ninja, Python >= 3.10, Git, free disk, RAM, GPU and driver. Stops on hard
                      failures and prints the fix from docs/windows-build.md.
      build           cmake --preset x64-windows-hip-release, cmake --build ... --target moeshift,
                      moeshift.exe --version. Checks the configure log for "HIP and hipBLAS found".
      pytests         Section 2: .venv, gguf-py, tests\test-moeshift-experts.py and
                      tests\test-moeshift-bench.py.
      smoke           Section 5: small ordinary GGUF, chat request, bench.py correctness.
      qwen-baseline   Section 6: qwen36.json, bench.py perf and correctness.
      qwen-tiered     Section 7b: usage profile (LLAMA_MOE_SWEEP + correctness prompts, then
                      hotness.py) unless -QwenSweepFile is given, qwen36-tiered.json, perf,
                      correctness, bench.py compare against the baseline.
      flash-baseline  Section 7: ctx-size 8192, 20480, 40960 in turn (stops raising after a
                      failure), perf per step, then correctness at the largest working ctx-size.
      flash-tiered    Section 7b for Flash Next, at the ctx-size that worked in flash-baseline.
      collect         summary.md (every stage, speed, TTFT, hit rates, NVMe reads, peak memory),
                      then one zip with results, logs, configs and profiles to send back.

    A failed stage records the last 50 log lines and the script goes on with the next stage that
    does not depend on it. The tiered stages need a passing baseline from this or an earlier run
    with the same -WorkDir.

    Layout under -WorkDir: configs\ (generated JSON), logs\ (server and tool logs), results\
    (bench.py output), profiles\ (sweep dumps and prewarm tables), stages\ (one JSON record per
    stage), summary.md, environment.json and the zip.

    Needs only Windows PowerShell 5.1 (built into Windows 11) and the tools of the runbook.
    Status: not yet run on Windows. It was checked on Linux with PowerShell 7 against a stand-in
    server; the CIM queries, the GPU memory sampler and the CTRL_BREAK stop are Windows-only and
    untested. Report the first step that fails, with summary.md or the zip.

.PARAMETER Root
    Base folder of the runbook layout (default D:\MoEShift). The model and work paths below
    default to WINDOWS_TEST.md section 3 under this folder.

.PARAMETER Stages
    Stages to run, comma separated (see above). Default: all.

.PARAMETER DryRun
    Print every command and write the JSON configs, but run nothing.

.PARAMETER SkipBuild
    Use the existing build-x64-windows-hip-release\bin\moeshift.exe.

.PARAMETER QwenSweepFile
    LLAMA_MOE_SWEEP dump (for example recorded on the Mac with the same GGUF) or a ready
    LLAMA_MOE_PREWARM table for the Qwen3.6 tiered run. Without it, qwen-tiered records one.

.PARAMETER FlashSweepFile
    The same for Flash Next.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\windows\moeshift-eval.ps1
    Everything, with the models in the runbook layout under D:\MoEShift.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\windows\moeshift-eval.ps1 -Root E:\MoEShift -DryRun
    Print every command for a run under E:\MoEShift without running anything.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\windows\moeshift-eval.ps1 -SkipBuild -Stages smoke,qwen-baseline,collect
    Only the smoke test and the Qwen3.6 baseline with an existing build, then the summary and zip.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\windows\moeshift-eval.ps1 -SkipBuild -Stages qwen-tiered,collect -QwenSweepFile D:\MoEShift\profiles\mac-sweep.txt -TieredVramExpertMiB 8000
    Repeat only the tiered Qwen3.6 run with a Mac profile and a lower VRAM budget.
#>
[CmdletBinding()]
param(
    [string]$Root = 'D:\MoEShift',
    [string]$SmokeModel,
    [string]$QwenModel,
    [string]$QwenExperts,
    [string]$FlashModel,
    [string]$FlashExperts,
    [string]$WorkDir,
    [string[]]$Stages = @('all'),
    [switch]$DryRun,
    [switch]$SkipBuild,
    [string]$QwenSweepFile,
    [string]$FlashSweepFile,
    # ctx-size steps of section 7; add 65536 for the optional step 4.
    [string[]]$FlashCtxSizes = @('8192', '20480', '40960'),
    # "threads" in the configs; the runbook uses 8 and says to set the physical core count.
    [int]$Threads = 8,
    [int]$TieredVramExpertMiB = 9000,
    [int]$TieredRamCacheMiB = 16384,
    # Warn when dedicated GPU memory (as Task Manager shows it, GiB) goes above this.
    [double]$VramWarnGiB = 14.5,
    [int]$Port = 8080,
    [int]$HealthTimeoutSec = 180,
    # Python interpreter; default: .venv\Scripts\python.exe, then the py launcher, then python.
    [string]$Python,
    # moeshift.exe to run; default: the build output.
    [string]$MoeshiftExe
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$script:AllStages = @('prereq', 'build', 'pytests', 'smoke', 'qwen-baseline', 'qwen-tiered',
                      'flash-baseline', 'flash-tiered', 'collect')
$script:OnWindows = [Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT
$script:Inv = [Globalization.CultureInfo]::InvariantCulture
$script:Utf8 = New-Object System.Text.UTF8Encoding $false
$script:GiB = 1073741824.0
$script:Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$script:PresetBuildDir = 'build-x64-windows-hip-release'
$script:ManualBuildDir = 'build-hip'

$QwenAlias = 'qwen-3.6-35b-a3b-q6-xl'
$FlashAlias = 'qwen-3.8-flash-next-rco-gsq-iq3-xxs'

# ---------------------------------------------------------------------------------------------
# Output and small helpers

function Write-Banner([string]$Text) {
    Write-Host ''
    Write-Host ('=' * 78) -ForegroundColor DarkCyan
    Write-Host "  $Text" -ForegroundColor Cyan
    Write-Host ('=' * 78) -ForegroundColor DarkCyan
}

function Write-Loud([string]$Text, [string]$Color = 'Red') {
    Write-Host ''
    Write-Host ('!' * 78) -ForegroundColor $Color
    Write-Host "  $Text" -ForegroundColor $Color
    Write-Host ('!' * 78) -ForegroundColor $Color
}

function Format-Num($Value, [int]$Digits = 1, [double]$Scale = 1.0, [string]$Unit = '') {
    if ($null -eq $Value -or $Value -is [string]) { return 'n/a' }
    $number = [double]$Value
    if ([double]::IsNaN($number) -or [double]::IsInfinity($number)) { return 'n/a' }
    return ($number / $Scale).ToString('F' + $Digits, $script:Inv) + $Unit
}

function Get-Prop($Object, [string]$Name) {
    # Property or key, $null when absent (JSON fields are optional).
    if ($null -eq $Object) { return $null }
    if ($Object -is [System.Collections.IDictionary]) { return $Object[$Name] }
    $prop = $Object.PSObject.Properties[$Name]
    if ($null -eq $prop) { return $null }
    return $prop.Value
}

function Write-Utf8File([string]$Path, [string]$Text) {
    $dir = Split-Path -Parent $Path
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    [IO.File]::WriteAllText($Path, $Text, $script:Utf8)
}

function Read-SharedText([string]$Path) {
    # The server keeps its log open for writing; open it with full sharing.
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return '' }
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $stream = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
    try {
        $reader = New-Object IO.StreamReader($stream, $script:Utf8, $true)
        return $reader.ReadToEnd()
    } finally {
        $stream.Dispose()
    }
}

function Get-LogTail([string]$Path, [int]$Lines = 50) {
    $text = Read-SharedText $Path
    if (-not $text) { return @() }
    $all = $text -split "`r?`n"
    if ($all.Count -gt 0 -and $all[-1] -eq '') { $all = $all[0..($all.Count - 2)] }
    $start = [Math]::Max(0, $all.Count - $Lines)
    return @($all[$start..($all.Count - 1)] | ForEach-Object { [string]$_ })
}

function ConvertTo-JsonPath([string]$Path) {
    # JSON configs use forward slashes (WINDOWS_TEST.md section 4).
    return $Path -replace '\\', '/'
}

function Join-PathText([string]$Base, [string]$Child) {
    # Unlike Join-Path, this does not require the drive to exist.
    return [IO.Path]::Combine($Base, $Child)
}

function Format-Arg([string]$Arg) {
    if ($Arg -match '[\s;&|<>]' -or $Arg -eq '') { return '"' + $Arg + '"' }
    return $Arg
}

function Format-CommandLine([string]$Exe, [string[]]$Arguments) {
    $parts = @(Format-Arg $Exe) + @($Arguments | ForEach-Object { Format-Arg $_ })
    return ($parts -join ' ')
}

function Initialize-Directory([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { New-Item -ItemType Directory -Path $Path -Force | Out-Null }
}

# Runs a native command, shows its output and appends it to a UTF-8 log. Returns the exit code;
# $script:LastOutput holds the output lines.
function Invoke-Logged([string]$Exe, [string[]]$Arguments, [string]$LogFile) {
    $line = Format-CommandLine $Exe $Arguments
    Write-Host "> $line" -ForegroundColor Cyan
    $script:LastOutput = @()
    if ($DryRun) { return 0 }
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) {
        Write-Host "  not found: $Exe" -ForegroundColor Red
        if ($LogFile) { [IO.File]::AppendAllText($LogFile, "> $line`nnot found: $Exe`n", $script:Utf8) }
        return 127
    }
    $lines = New-Object System.Collections.Generic.List[string]
    $writer = $null
    if ($LogFile) {
        Initialize-Directory (Split-Path -Parent $LogFile)
        $writer = New-Object IO.StreamWriter($LogFile, $true, $script:Utf8)
        $writer.WriteLine("> $line")
    }
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'   # native stderr must not stop the script (PowerShell 5.1)
    try {
        & $Exe @Arguments 2>&1 | ForEach-Object {
            $text = "$_"
            Write-Host $text
            if ($writer) { $writer.WriteLine($text); $writer.Flush() }
            $lines.Add($text)
        }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $saved
        if ($writer) { $writer.Dispose() }
    }
    $script:LastOutput = $lines.ToArray()
    if ($null -eq $code) { $code = 0 }
    return [int]$code
}

function Get-NativeOutput([string]$Exe, [string[]]$Arguments) {
    # Quiet variant for version checks: returns the output text or $null.
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) { return $null }
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $Exe @Arguments 2>&1 | ForEach-Object { "$_" }
        return ($out -join "`n")
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $saved
    }
}

function Get-WrittenFiles([string[]]$Lines, [string]$Extension = '.json') {
    # bench.py prints "wrote <path>" for each result file.
    return @($Lines | Where-Object { $_ -match '^wrote (.+)$' } | ForEach-Object { $Matches[1].Trim() } |
             Where-Object { $_.EndsWith($Extension) })
}

# ---------------------------------------------------------------------------------------------
# Stage records

function New-StageRecord([string]$Name) {
    return [ordered]@{
        Stage = $Name; Status = 'PASS'; Started = (Get-Date).ToString('s'); Ended = $null; DurationSec = 0
        Notes = @(); Warnings = @(); Failures = @(); Runs = @()
    }
}

function Add-Note($Rec, [string]$Text) {
    $Rec.Notes += $Text
    Write-Host "  note: $Text" -ForegroundColor Gray
}

function Add-Warn($Rec, [string]$Text) {
    $Rec.Warnings += $Text
    if ($Rec.Status -eq 'PASS') { $Rec.Status = 'WARN' }
    Write-Host "  WARNING: $Text" -ForegroundColor Yellow
}

function Add-Failure($Rec, [string]$Text, [string]$Log, [switch]$Soft) {
    $tail = @()
    if ($Log) { $tail = @(Get-LogTail $Log 50) }
    $Rec.Failures += [ordered]@{ Message = $Text; Log = $Log; Tail = $tail }
    if ($Soft) {
        if ($Rec.Status -eq 'PASS') { $Rec.Status = 'WARN' }
    } else {
        $Rec.Status = 'FAIL'
    }
    Write-Host "  FAILED: $Text" -ForegroundColor Red
    if ($tail.Count -gt 0) {
        Write-Host "  last $($tail.Count) lines of ${Log}:" -ForegroundColor DarkYellow
        $tail | ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray }
    }
}

function Save-StageRecord($Rec) {
    if ($DryRun) { return }
    $path = Join-PathText (Join-PathText $script:Work 'stages') ($Rec.Stage + '.json')
    Write-Utf8File $path ($Rec | ConvertTo-Json -Depth 10)
}

function Get-StageRecord([string]$Name) {
    if ($script:Records.Contains($Name)) { return $script:Records[$Name] }
    $path = Join-PathText (Join-PathText $script:Work 'stages') ($Name + '.json')
    if (Test-Path -LiteralPath $path) { return (Read-SharedText $path | ConvertFrom-Json) }
    return $null
}

function Invoke-Stage([string]$Name, [scriptblock]$Body) {
    $rec = New-StageRecord $Name
    Write-Banner "Stage: $Name$(if ($DryRun) { ' (dry run)' })"
    $clock = [Diagnostics.Stopwatch]::StartNew()
    try {
        $null = & $Body $rec
    } catch {
        Add-Failure $rec ("unexpected error: " + $_.Exception.Message + " " + $_.InvocationInfo.PositionMessage)
    }
    $rec.Ended = (Get-Date).ToString('s')
    $rec.DurationSec = [int]$clock.Elapsed.TotalSeconds
    $color = @{ PASS = 'Green'; WARN = 'Yellow'; FAIL = 'Red'; SKIP = 'DarkGray' }[$rec.Status]
    Write-Host "Stage $Name -> $($rec.Status) ($($rec.DurationSec) s)" -ForegroundColor $color
    $script:Records[$Name] = $rec
    Save-StageRecord $rec
}

# ---------------------------------------------------------------------------------------------
# Environment information (also recorded by bench.py in each result file)

function Get-Cim([string]$Class) {
    if (-not $script:OnWindows) { return @() }
    try { return @(Get-CimInstance $Class -ErrorAction Stop) } catch { return @() }
}

function Get-HipVersion([string]$HipPath) {
    if (-not $HipPath) { return $null }
    $found = [regex]::Matches($HipPath, '(\d+\.\d+(?:\.\d+)?)')
    if ($found.Count -gt 0) { return $found[$found.Count - 1].Value }
    return $null
}

function Get-EnvironmentInfo {
    $os = Get-Cim 'Win32_OperatingSystem' | Select-Object -First 1
    $cs = Get-Cim 'Win32_ComputerSystem' | Select-Object -First 1
    $cpus = Get-Cim 'Win32_Processor'
    $gpus = @(Get-Cim 'Win32_VideoController' | ForEach-Object {
        [ordered]@{ Name = $_.Name; DriverVersion = $_.DriverVersion; DriverDate = "$($_.DriverDate)" }
    })
    $amd = $null
    if ($script:OnWindows) {
        $amd = Get-ItemProperty 'HKLM:\SOFTWARE\AMD\CN' -ErrorAction SilentlyContinue |
               Select-Object RadeonSoftwareVersion, RadeonSoftwareEdition, DriverVersion
    }
    $hip = $env:HIP_PATH
    $clangLine = $null
    if ($hip -and (Test-Path -LiteralPath (Join-PathText $hip 'bin\clang++.exe'))) {
        $out = Get-NativeOutput (Join-PathText $hip 'bin\clang++.exe') @('--version')
        if ($out) { $clangLine = ($out -split "`n")[0] }
    }
    $hipconfig = $null
    foreach ($name in @('hipconfig.exe', 'hipconfig.bat')) {
        if ($hip -and (Test-Path -LiteralPath (Join-PathText (Join-PathText $hip 'bin') $name))) {
            $out = Get-NativeOutput (Join-PathText (Join-PathText $hip 'bin') $name) @('--version')
            if ($out) { $hipconfig = ($out -split "`n")[0].Trim(); break }
        }
    }
    $commit = Get-NativeOutput 'git' @('-C', $script:Repo, 'rev-parse', 'HEAD')
    $branch = Get-NativeOutput 'git' @('-C', $script:Repo, 'rev-parse', '--abbrev-ref', 'HEAD')
    $status = Get-NativeOutput 'git' @('-C', $script:Repo, 'status', '--porcelain', '--untracked-files=no')
    $ram = $null
    if ($cs) { $ram = [double]$cs.TotalPhysicalMemory }
    return [ordered]@{
        Created = (Get-Date).ToString('s')
        CreatedUtc = (Get-Date).ToUniversalTime().ToString('s') + 'Z'
        Commit = $(if ($commit) { $commit.Trim() } else { $null })
        Branch = $(if ($branch) { $branch.Trim() } else { $null })
        Modified = $(if ($null -ne $status) { [bool]$status.Trim() } else { $null })
        Windows = $(if ($os) { "$($os.Caption) $($os.Version)" } else { [Environment]::OSVersion.VersionString })
        Cpu = $(if ($cpus.Count) { $cpus[0].Name.Trim() } else { $null })
        PhysicalCores = $(if ($cpus.Count) { ($cpus | Measure-Object -Property NumberOfCores -Sum).Sum } else { $null })
        LogicalProcessors = [Environment]::ProcessorCount
        RamBytes = $ram
        Gpus = $gpus
        AdrenalinVersion = $(if ($amd) { $amd.RadeonSoftwareVersion } else { $null })
        AdrenalinEdition = $(if ($amd) { $amd.RadeonSoftwareEdition } else { $null })
        HipPath = $hip
        HipSdkVersion = Get-HipVersion $hip
        HipConfigVersion = $hipconfig
        HipClang = $clangLine
        PowerShell = $PSVersionTable.PSVersion.ToString()
        Parameters = [ordered]@{
            Root = $Root; WorkDir = $script:Work; Stages = ($script:Selected -join ','); SkipBuild = [bool]$SkipBuild
            Threads = $Threads; TieredVramExpertMiB = $TieredVramExpertMiB; TieredRamCacheMiB = $TieredRamCacheMiB
            FlashCtxSizes = ($script:FlashCtx -join ','); QwenSweepFile = $QwenSweepFile; FlashSweepFile = $FlashSweepFile
            Port = $Port; Exe = $script:Exe; Python = (Format-CommandLine $script:PyExe $script:PyPrefix)
        }
    }
}

# ---------------------------------------------------------------------------------------------
# Python

function Get-VenvPython {
    if ($script:OnWindows) { return Join-PathText $script:Repo '.venv\Scripts\python.exe' }
    return Join-PathText (Join-PathText (Join-PathText $script:Repo '.venv') 'bin') 'python'
}

function Resolve-Python {
    $script:PyPrefix = @()
    if ($Python) { $script:PyExe = $Python; return }
    $venv = Get-VenvPython
    if (Test-Path -LiteralPath $venv) { $script:PyExe = $venv; return }
    if (Get-Command 'py' -ErrorAction SilentlyContinue) { $script:PyExe = 'py'; $script:PyPrefix = @('-3'); return }
    foreach ($name in @('python', 'python3')) {
        if (Get-Command $name -ErrorAction SilentlyContinue) { $script:PyExe = $name; return }
    }
    $script:PyExe = 'python'
}

function Invoke-Python([string[]]$Arguments, [string]$LogFile) {
    return Invoke-Logged $script:PyExe (@($script:PyPrefix) + $Arguments) $LogFile
}

function Get-Tool([string]$Relative) {
    return Join-PathText $script:Repo ($Relative -replace '\\', [IO.Path]::DirectorySeparatorChar)
}

# ---------------------------------------------------------------------------------------------
# JSON configurations (WINDOWS_TEST.md sections 5, 6, 7 and 7b)

function New-SmokeConfig {
    return [ordered]@{
        host = '127.0.0.1'
        port = $Port
        models = [ordered]@{
            smoke = [ordered]@{
                args = [ordered]@{
                    model = (ConvertTo-JsonPath $SmokeModel)
                    alias = 'smoke'
                    'ctx-size' = 8192
                    'n-gpu-layers' = 99
                }
            }
        }
    }
}

# Section 6 (qwen36.json). Flash Next (section 7) changes alias, paths, ctx-size and the prefill
# bank. $EnvOverrides adds or replaces env keys (sweep and tiered variants of section 7b).
function New-SsdConfig([string]$Alias, [string]$Model, [string]$Experts, [int]$CtxSize, [int]$PrefillBank,
                       [System.Collections.IDictionary]$EnvOverrides) {
    $envBlock = [ordered]@{
        LLAMA_MOE_QUIET = 0
        LLAMA_GPU_KEEPALIVE = 0
        LLAMA_MOE_DECODE_WINDOW = 12
        LLAMA_MOE_LOOKAHEAD_PREFETCH = 1
        LLAMA_MOE_PREFETCH_READ = 2
        LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH = 3
        LLAMA_MOE_PREFILL_PIPELINE = 1
        LLAMA_MOE_PROTECTED_SLOTS = 24
        LLAMA_MOE_RAM_CACHE_MIB = 8192
        LLAMA_MOE_IO_THREADS = 4
    }
    if ($EnvOverrides) { foreach ($key in $EnvOverrides.Keys) { $envBlock[$key] = $EnvOverrides[$key] } }
    $modelProfile = [ordered]@{
        args = [ordered]@{
            model = (ConvertTo-JsonPath $Model)
            'moe-experts' = (ConvertTo-JsonPath $Experts)
            'ctx-size' = $CtxSize
            'ctx-checkpoints' = 1
            'prefill-max-tokens' = 3072
            'moe-prefill-bank' = $PrefillBank
            'moe-decode-bank' = 0
            'n-gpu-layers' = 99
            'flash-attn' = 'on'
            'cache-type-k' = 'q8_0'
            'cache-type-v' = 'q8_0'
            'cache-ram' = 2048
            threads = $Threads
            'no-mmap' = $true
            alias = $Alias
        }
        env = $envBlock
    }
    return [ordered]@{
        host = '127.0.0.1'
        port = $Port
        timeout = 1800
        models = [ordered]@{ $Alias = $modelProfile }
    }
}

function Write-Config([string]$Name, $Config) {
    $path = Join-PathText (Join-PathText $script:Work 'configs') ($Name + '.json')
    $json = $Config | ConvertTo-Json -Depth 10
    Write-Utf8File $path $json
    Write-Host "wrote config $path" -ForegroundColor DarkCyan
    if ($DryRun) { Write-Host $json -ForegroundColor DarkGray }
    return $path
}

# ---------------------------------------------------------------------------------------------
# Server process: start with cmd redirection in a new process group, stop with CTRL_BREAK

$script:NativeSource = @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;
namespace MoeShiftEval {
public static class Native {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct STARTUPINFO {
        public int cb; public string lpReserved; public string lpDesktop; public string lpTitle;
        public int dwX; public int dwY; public int dwXSize; public int dwYSize;
        public int dwXCountChars; public int dwYCountChars; public int dwFillAttribute; public int dwFlags;
        public short wShowWindow; public short cbReserved2; public IntPtr lpReserved2;
        public IntPtr hStdInput; public IntPtr hStdOutput; public IntPtr hStdError;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct PROCESS_INFORMATION { public IntPtr hProcess; public IntPtr hThread; public int dwProcessId; public int dwThreadId; }
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode, EntryPoint = "CreateProcessW")]
    static extern bool CreateProcess(string app, StringBuilder cmd, IntPtr pa, IntPtr ta, bool inherit, uint flags,
                                     IntPtr env, string dir, ref STARTUPINFO si, out PROCESS_INFORMATION pi);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool CloseHandle(IntPtr handle);
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool GenerateConsoleCtrlEvent(uint ctrlEvent, uint processGroupId);
    // CREATE_NEW_PROCESS_GROUP: CTRL_BREAK can then reach this group without touching the script.
    public static int StartInNewGroup(string commandLine, string directory) {
        STARTUPINFO si = new STARTUPINFO();
        si.cb = Marshal.SizeOf(typeof(STARTUPINFO));
        PROCESS_INFORMATION pi;
        if (!CreateProcess(null, new StringBuilder(commandLine), IntPtr.Zero, IntPtr.Zero, false, 0x00000200,
                           IntPtr.Zero, directory, ref si, out pi)) {
            throw new Win32Exception(Marshal.GetLastWin32Error());
        }
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return pi.dwProcessId;
    }
}
}
'@

function Initialize-Native {
    if ($null -ne $script:NativeReady) { return $script:NativeReady }
    $script:NativeReady = $false
    if (-not $script:OnWindows) { return $false }
    try {
        if (-not ('MoeShiftEval.Native' -as [type])) { Add-Type -TypeDefinition $script:NativeSource -Language CSharp }
        $script:NativeReady = $true
    } catch {
        Write-Host "  CTRL_BREAK helper unavailable ($($_.Exception.Message)); the server will be stopped with Stop-Process." -ForegroundColor Yellow
    }
    return $script:NativeReady
}

function Test-PortBusy {
    $client = New-Object Net.Sockets.TcpClient
    try {
        $async = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
        if ($async.AsyncWaitHandle.WaitOne(500) -and $client.Connected) { return $true }
        return $false
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Get-ChildPids([int]$ParentId) {
    if (-not $script:OnWindows) { return @() }
    $result = @()
    foreach ($child in (Get-Cim 'Win32_Process' | Where-Object { $_.ParentProcessId -eq $ParentId })) {
        $result += [int]$child.ProcessId
        $result += Get-ChildPids ([int]$child.ProcessId)
    }
    return $result
}

function Test-Alive([int]$Id) {
    return [bool](Get-Process -Id $Id -ErrorAction SilentlyContinue)
}

function Start-MoeServer([string]$Config, [string]$Log) {
    $stdout = [IO.Path]::ChangeExtension($Log, '.stdout.log')
    if ($script:OnWindows) {
        # WINDOWS_TEST.md section 4: cmd /c "moeshift.exe --config CONFIG.json 2> RUN.log".
        $inner = '"' + $script:Exe + '" --config "' + $Config + '" > "' + $stdout + '" 2> "' + $Log + '"'
        Write-Host ('> cmd /d /s /c "' + $inner + '"') -ForegroundColor Cyan
        if ($DryRun) { return $null }
        $commandLine = '"' + $env:ComSpec + '" /d /s /c "' + $inner + '"'
        if (Initialize-Native) {
            $id = [MoeShiftEval.Native]::StartInNewGroup($commandLine, $script:Repo)
        } else {
            $id = (Start-Process -FilePath $env:ComSpec -ArgumentList ('/d /s /c "' + $inner + '"') -NoNewWindow -PassThru).Id
        }
    } else {
        # Only for checking this script on Linux or macOS with a stand-in server.
        $inner = "exec '" + $script:Exe + "' --config '" + $Config + "' > '" + $stdout + "' 2> '" + $Log + "'"
        Write-Host "> sh -c `"$inner`"" -ForegroundColor Cyan
        if ($DryRun) { return $null }
        $id = (Start-Process -FilePath '/bin/sh' -ArgumentList @('-c', "`"$inner`"") -PassThru).Id
    }
    return [ordered]@{ Id = $id; Log = $Log; Stdout = $stdout }
}

function Stop-MoeServer($Server) {
    if ($null -eq $Server) { return 'not started' }
    Write-Host "> stop server (CTRL_BREAK, then Stop-Process)" -ForegroundColor Cyan
    $ids = @([int]$Server.Id) + @(Get-ChildPids ([int]$Server.Id))
    $method = 'already exited'
    if (@($ids | Where-Object { Test-Alive $_ }).Count -gt 0) {
        $method = 'Stop-Process'
        if ($script:OnWindows -and (Initialize-Native)) {
            if ([MoeShiftEval.Native]::GenerateConsoleCtrlEvent(1, [uint32]$Server.Id)) { $method = 'CTRL_BREAK' }
        }
        # The router gives its worker 10 s after CTRL_BREAK before terminating it.
        $deadline = (Get-Date).AddSeconds($(if ($method -eq 'CTRL_BREAK') { 30 } else { 0 }))
        while ((Get-Date) -lt $deadline -and @($ids | Where-Object { Test-Alive $_ }).Count -gt 0) {
            Start-Sleep -Milliseconds 500
        }
        $left = @($ids | Where-Object { Test-Alive $_ })
        if ($left.Count -gt 0) {
            if ($method -eq 'CTRL_BREAK') { $method = 'CTRL_BREAK did not stop it; Stop-Process' }
            [array]::Reverse($left)
            foreach ($id in $left) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
            Start-Sleep -Seconds 2
        }
    }
    # A worker that outlives its router is a bug to report (WINDOWS_TEST.md section 4).
    if ($script:OnWindows) {
        $stray = @(Get-Process -Name 'moeshift' -ErrorAction SilentlyContinue)
        if ($stray.Count -gt 0) {
            $method += "; $($stray.Count) moeshift process(es) stayed behind and were terminated"
            $stray | Stop-Process -Force -ErrorAction SilentlyContinue
        }
    }
    return $method
}

function Invoke-Http([string]$Method, [string]$Url, [string]$Body, [int]$TimeoutSec) {
    $request = [System.Net.HttpWebRequest][System.Net.WebRequest]::Create($Url)
    $request.Method = $Method
    $request.Proxy = $null
    $request.Timeout = $TimeoutSec * 1000
    $request.ReadWriteTimeout = $TimeoutSec * 1000
    if ($Body) {
        $bytes = $script:Utf8.GetBytes($Body)
        $request.ContentType = 'application/json'
        $request.ContentLength = $bytes.Length
        $stream = $request.GetRequestStream()
        $stream.Write($bytes, 0, $bytes.Length)
        $stream.Close()
    }
    try {
        $response = $request.GetResponse()
    } catch {
        $ex = $_.Exception
        while ($ex -and -not ($ex -is [System.Net.WebException])) { $ex = $ex.InnerException }
        if ($ex -and $ex.Response) { $response = $ex.Response } else { throw }
    }
    try {
        $reader = New-Object IO.StreamReader($response.GetResponseStream(), $script:Utf8)
        return [ordered]@{ Status = [int]$response.StatusCode; Body = $reader.ReadToEnd() }
    } finally {
        $response.Close()
    }
}

function Wait-Health($Server) {
    $url = "http://127.0.0.1:$Port/health"
    Write-Host "> wait for $url (up to $HealthTimeoutSec s)" -ForegroundColor Cyan
    $deadline = (Get-Date).AddSeconds($HealthTimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (-not (Test-Alive ([int]$Server.Id))) { return 'the server exited before /health answered' }
        try {
            $reply = Invoke-Http 'GET' $url $null 3
            if ($reply.Status -eq 200) { return $null }
        } catch {
            Write-Verbose "health: $($_.Exception.Message)"
        }
        Start-Sleep -Seconds 1
    }
    return "/health did not answer within $HealthTimeoutSec s"
}

# The curl request of WINDOWS_TEST.md section 4. The first request starts the worker and loads the model.
function Invoke-ChatCheck([string]$Alias, [string]$SaveTo) {
    $body = '{"model":"' + $Alias + '","messages":[{"role":"user","content":"Say hello in Swedish."}],"max_tokens":32,"temperature":0}'
    Write-Host "> POST http://127.0.0.1:$Port/v1/chat/completions $body" -ForegroundColor Cyan
    if ($DryRun) { return 'dry run' }
    $reply = Invoke-Http 'POST' "http://127.0.0.1:$Port/v1/chat/completions" $body 1800
    Write-Utf8File $SaveTo $reply.Body
    if ($reply.Status -ne 200) { throw "chat request returned HTTP $($reply.Status): $($reply.Body)" }
    $data = $reply.Body | ConvertFrom-Json
    $message = (Get-Prop $data 'choices')[0].message
    $text = "$(Get-Prop $message 'content')".Trim()
    if (-not $text) { $text = "$(Get-Prop $message 'reasoning_content')".Trim() }
    if (-not $text) { throw "chat request returned an empty answer: $($reply.Body)" }
    Write-Host "  reply: $text" -ForegroundColor Green
    return $text
}

# ---------------------------------------------------------------------------------------------
# Memory sampler: dedicated GPU memory (the CIM form of \GPU Process Memory(*)\Dedicated Usage,
# whose names are not localized), moeshift working set and system memory, every 3 s.

$script:SamplerScript = {
    param($State, $CsvPath)
    $writer = New-Object IO.StreamWriter($CsvPath, $false, (New-Object System.Text.UTF8Encoding $false))
    $writer.WriteLine('time,moeshift_dedicated_bytes,adapter_dedicated_bytes,moeshift_working_set_bytes,system_memory_used_pct')
    try {
        while (-not $State.Stop) {
            try {
                $procs = @(Get-Process -Name 'moeshift' -ErrorAction SilentlyContinue)
                $ids = @($procs | ForEach-Object { $_.Id })
                $dedicated = 0.0
                Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction SilentlyContinue |
                    ForEach-Object { if ($_.Name -match '^pid_(\d+)_' -and $ids -contains [int]$Matches[1]) { $dedicated += [double]$_.DedicatedUsage } }
                $adapter = 0.0
                Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -ErrorAction SilentlyContinue |
                    ForEach-Object { $adapter = [Math]::Max($adapter, [double]$_.DedicatedUsage) }
                $ws = 0.0
                $procs | ForEach-Object { $ws += [double]$_.WorkingSet64 }
                $os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
                $pct = 0.0
                if ($os -and $os.TotalVisibleMemorySize) { $pct = 100.0 * (1 - $os.FreePhysicalMemory / $os.TotalVisibleMemorySize) }
                $State.PeakProcessVram = [Math]::Max($State.PeakProcessVram, $dedicated)
                $State.PeakAdapterVram = [Math]::Max($State.PeakAdapterVram, $adapter)
                $State.PeakWorkingSet = [Math]::Max($State.PeakWorkingSet, $ws)
                $State.PeakMemoryPct = [Math]::Max($State.PeakMemoryPct, $pct)
                $State.Samples++
                $writer.WriteLine([string]::Format([Globalization.CultureInfo]::InvariantCulture, '{0:s},{1:F0},{2:F0},{3:F0},{4:F1}',
                                                   (Get-Date), $dedicated, $adapter, $ws, $pct))
                $writer.Flush()
                $vram = [Math]::Max($dedicated, $adapter)
                if ($vram -gt $State.LimitBytes -and -not $State.WarnedVram) {
                    $State.WarnedVram = $true
                    [Console]::WriteLine('')
                    [Console]::WriteLine('!!!!! VRAM WARNING: dedicated GPU memory ' + ($vram / 1GB).ToString('F2', [Globalization.CultureInfo]::InvariantCulture) +
                                         ' GiB is above ' + ($State.LimitBytes / 1GB).ToString('F1', [Globalization.CultureInfo]::InvariantCulture) +
                                         ' GiB. See WINDOWS_TEST.md 7b "Tuning". !!!!!')
                }
                if ($pct -gt 90 -and -not $State.WarnedRam) {
                    $State.WarnedRam = $true
                    [Console]::WriteLine('')
                    [Console]::WriteLine('!!!!! RAM WARNING: system memory ' + $pct.ToString('F0', [Globalization.CultureInfo]::InvariantCulture) +
                                         '% in use. See WINDOWS_TEST.md 7b "Tuning". !!!!!')
                }
            } catch {
                $State.Errors++
            }
            for ($i = 0; $i -lt 10 -and -not $State.Stop; $i++) { Start-Sleep -Milliseconds 300 }
        }
    } finally {
        $writer.Dispose()
    }
}

function Start-Sampler([string]$CsvPath) {
    if (-not $script:OnWindows -or $DryRun) { return $null }
    $state = [hashtable]::Synchronized(@{
        Stop = $false; PeakProcessVram = 0.0; PeakAdapterVram = 0.0; PeakWorkingSet = 0.0; PeakMemoryPct = 0.0
        Samples = 0; Errors = 0; WarnedVram = $false; WarnedRam = $false; LimitBytes = $VramWarnGiB * $script:GiB
    })
    $shell = [powershell]::Create()
    [void]$shell.AddScript($script:SamplerScript).AddArgument($state).AddArgument($CsvPath)
    return @{ Shell = $shell; Handle = $shell.BeginInvoke(); State = $state; Csv = $CsvPath }
}

function Stop-Sampler($Sampler) {
    if ($null -eq $Sampler) { return $null }
    $Sampler.State.Stop = $true
    try { [void]$Sampler.Shell.EndInvoke($Sampler.Handle) } catch { Write-Verbose $_.Exception.Message }
    $Sampler.Shell.Dispose()
    $s = $Sampler.State
    return [ordered]@{
        Samples = $s.Samples; Errors = $s.Errors; Csv = $Sampler.Csv
        PeakProcessVramBytes = $s.PeakProcessVram; PeakAdapterVramBytes = $s.PeakAdapterVram
        PeakWorkingSetBytes = $s.PeakWorkingSet; PeakSystemMemoryPct = $s.PeakMemoryPct
    }
}

# ---------------------------------------------------------------------------------------------
# One server run: config, start, /health, chat request, bench.py perf and correctness, stop

$script:CommonChecks = @(
    @{ Pattern = 'expert streaming requires a GPU backend'; IfPresent = 'fail'; Message = 'expert streaming requires a GPU backend: the build has no HIP or n-gpu-layers is not 99 (WINDOWS_TEST.md section 5)' },
    @{ Pattern = 'Worker failed to load model'; IfPresent = 'fail'; Message = 'the worker failed to load the model; the log lines above it give the cause' }
)
$script:SmokeChecks = @(
    @{ Pattern = 'found [1-9]\d* ROCm devices'; IfMissing = 'fail'; Message = 'no ROCm device in the log: check the HIP SDK and driver versions and that the build enabled HIP (WINDOWS_TEST.md section 5)' },
    @{ Pattern = 'gfx1201'; IfMissing = 'warn'; Message = 'gfx1201 not mentioned in the log' },
    @{ Pattern = 'offloaded (\d+)/\1 layers'; IfMissing = 'warn'; Message = 'no "offloaded N/N layers to GPU" line: not every layer is on the GPU' }
)
$script:SsdChecks = @(
    @{ Pattern = 'found [1-9]\d* ROCm devices'; IfMissing = 'warn'; Message = 'no ROCm device line in the log' },
    @{ Pattern = 'offloaded (\d+)/\1 layers'; IfMissing = 'warn'; Message = 'no "offloaded N/N layers to GPU" line: expert streaming needs every layer on the GPU' },
    @{ Pattern = '\[moeshift\] decode #'; IfMissing = 'warn'; Quiet = $true; Message = 'no [moeshift] decode lines in the log; bench.py cannot report hit rate or NVMe reads (report this)' },
    @{ Pattern = '\[moeshift\] total\[decode\]:.*decode_steps='; IfMissing = 'warn'; Quiet = $true; Message = 'no total[decode] counters in the log; hit rates are sampled indicators only' }
)
$script:TieredChecks = @(
    @{ Pattern = 'apply_vram_budget: LLAMA_MOE_VRAM_EXPERT_MIB=\d+: \d+ protected slots'; IfMissing = 'warn'; Message = 'no apply_vram_budget line: the VRAM budget was not applied' },
    @{ Pattern = 'RAM tier \d+ entries'; IfMissing = 'warn'; Message = 'no "device slots on ...: RAM tier" line' },
    @{ Pattern = 'prewarm: VRAM windows'; IfMissing = 'warn'; Message = 'no "prewarm:" line: the prewarm table was not used' },
    @{ Pattern = 'only \d+ of \d+ MiB free on'; IfPresent = 'warn'; Message = 'less than 1 GiB VRAM left: lower -TieredVramExpertMiB by 1000 (WINDOWS_TEST.md 7b)' },
    @{ Pattern = 'pinning failed'; IfPresent = 'warn'; Message = 'pinning the upload staging buffers failed' }
)

function Test-LogChecks($Rec, $Run, [string]$Log, $Checks) {
    $text = Read-SharedText $Log
    $keyLines = @()
    # After a failure the log tail is already recorded and missing lines are expected.
    $failedBefore = -not $Run.Ok
    if ($failedBefore) { $Log = $null }
    foreach ($check in $Checks) {
        $match = [regex]::Match($text, '(?m)^.*' + $check.Pattern + '.*$')
        if ($match.Success -and -not $check.Quiet) { $keyLines += $match.Value.Trim().Substring(0, [Math]::Min(200, $match.Value.Trim().Length)) }
        $level = $null
        if ($check.IfMissing -and -not $match.Success) { $level = $check.IfMissing }
        if ($check.IfPresent -and $match.Success) { $level = $check.IfPresent }
        if ($level -eq 'fail') { $Run.Ok = $false; Add-Failure $Rec "$($Run.Name): $($check.Message)" $Log }
        elseif ($level -eq 'warn' -and -not $failedBefore) { Add-Warn $Rec "$($Run.Name): $($check.Message)" }
    }
    $Run.KeyLines = $keyLines
}

function Test-PerfMemory($Rec, $Run, [string]$JsonPath) {
    # bench.py samples per-process and whole-GPU dedicated memory during perf.
    $report = Read-SharedText $JsonPath | ConvertFrom-Json
    $limit = $VramWarnGiB * $script:GiB
    foreach ($item in @($report.results)) {
        $mem = $item.memory
        $vram = [Math]::Max([double](Get-Prop $mem 'peak_vram_process_bytes'), [double](Get-Prop $mem 'peak_vram_adapter_bytes'))
        if ($vram -gt $limit) {
            $msg = "$($Run.Name): dedicated GPU memory peaked at $(Format-Num $vram 2 $script:GiB) GiB at $($item.target_tokens) prompt tokens (limit $VramWarnGiB GiB). Lower LLAMA_MOE_PROTECTED_SLOTS / -TieredVramExpertMiB (WINDOWS_TEST.md 6 and 7b)."
            Write-Loud "VRAM WARNING: $msg"
            Add-Warn $Rec $msg
        }
    }
}

function Invoke-ModelRun {
    param($Rec, [string]$Name, $Config, [string]$Alias, [string]$LogName, [switch]$Perf, [string]$PerfLabel,
          [string]$PerfSizes, [string]$CorrectnessLabel, $Checks)
    if (-not $LogName) { $LogName = $Name }
    $configPath = Write-Config $Name $Config
    $log = Join-PathText (Join-PathText $script:Work 'logs') ($LogName + '.log')
    $toolLog = Join-PathText (Join-PathText $script:Work 'logs') ($LogName + '-bench.log')
    $results = Join-PathText $script:Work 'results'
    $run = [ordered]@{
        Name = $LogName; Config = $configPath; Log = $log; Ok = $true; ChatReply = $null; StopMethod = $null
        PerfLabel = $PerfLabel; PerfJson = @(); CorrectnessLabel = $CorrectnessLabel; CorrectnessJson = $null
        Memory = $null; KeyLines = @()
    }
    $Rec.Runs += $run
    Write-Host ''
    Write-Host "--- run $LogName ---" -ForegroundColor Cyan

    if (-not $DryRun) {
        if (-not (Test-Path -LiteralPath $script:Exe)) {
            $run.Ok = $false
            Add-Failure $Rec "$($LogName): moeshift.exe not found at $($script:Exe); run the build stage or pass -MoeshiftExe"
            return $run
        }
        if (Test-PortBusy) {
            $run.Ok = $false
            Add-Failure $Rec "$($LogName): port $Port is already in use; stop the other server (Get-Process moeshift | Stop-Process) and retry"
            return $run
        }
        Initialize-Directory (Split-Path -Parent $log)
        if (Test-Path -LiteralPath $log) { Remove-Item -LiteralPath $log -Force }
    }

    $server = $null
    $sampler = $null
    try {
        $server = Start-MoeServer $configPath $log
        $sampler = Start-Sampler (Join-PathText (Join-PathText $script:Work 'logs') ($LogName + '-memory.csv'))
        if (-not $DryRun) {
            $problem = Wait-Health $server
            if ($problem) { throw $problem }
        }
        $run.ChatReply = Invoke-ChatCheck $Alias (Join-PathText (Join-PathText $script:Work 'logs') ($LogName + '-chat.json'))

        $common = @('--backend', 'hip', '--out-dir', $results)
        if ($Port -ne 8080) { $common += @('--base-url', "http://127.0.0.1:$Port/v1") }
        if ($Perf) {
            $arguments = @((Get-Tool 'tools\moe\bench.py'), 'perf', '--config', $configPath, '--server-log', $log) + $common + @('--label', $PerfLabel)
            if ($PerfSizes) { $arguments += @('--sizes', $PerfSizes) }
            $code = Invoke-Python $arguments $toolLog
            $run.PerfJson = @(Get-WrittenFiles $script:LastOutput)
            if ($code -ne 0) {
                $run.Ok = $false
                Add-Failure $Rec "$($LogName): bench.py perf exited with $code (see $toolLog)" $log
            }
            foreach ($file in $run.PerfJson) { Test-PerfMemory $Rec $run $file }
        }
        if ($CorrectnessLabel) {
            if (-not $DryRun -and -not (Test-Alive ([int]$server.Id))) { throw 'the server is no longer running' }
            $arguments = @((Get-Tool 'tools\moe\bench.py'), 'correctness') + $common + @('--label', $CorrectnessLabel)
            $code = Invoke-Python $arguments $toolLog
            $written = @(Get-WrittenFiles $script:LastOutput)
            if ($written.Count) { $run.CorrectnessJson = $written[0] }
            if ($code -ne 0) {
                $run.Ok = $false
                Add-Failure $Rec "$($LogName): bench.py correctness exited with $code (see $toolLog)" $log
            }
        }
    } catch {
        $run.Ok = $false
        Add-Failure $Rec "$($LogName): $($_.Exception.Message)" $log
    } finally {
        if (-not $DryRun) {
            $run.StopMethod = Stop-MoeServer $server
            Write-Host "  server stopped: $($run.StopMethod)" -ForegroundColor Gray
            if ($run.StopMethod -match 'stayed behind|did not stop') { Add-Warn $Rec "$($LogName): $($run.StopMethod)" }
        }
        $run.Memory = Stop-Sampler $sampler
    }
    if (-not $DryRun) {
        Test-LogChecks $Rec $run $log ($script:CommonChecks + @($Checks))
        $mem = $run.Memory
        if ($mem) {
            $vram = [Math]::Max($mem.PeakProcessVramBytes, $mem.PeakAdapterVramBytes)
            if ($vram -gt $VramWarnGiB * $script:GiB) {
                Write-Loud "VRAM WARNING: $($LogName) peaked at $(Format-Num $vram 2 $script:GiB) GiB dedicated GPU memory (limit $VramWarnGiB GiB)"
                Add-Warn $Rec "$($LogName): dedicated GPU memory peaked at $(Format-Num $vram 2 $script:GiB) GiB (script sampler)"
            }
            if ($mem.PeakSystemMemoryPct -gt 90) {
                Add-Warn $Rec "$($LogName): system memory reached $(Format-Num $mem.PeakSystemMemoryPct 0)% in use (WINDOWS_TEST.md 7b: lower LLAMA_MOE_RAM_CACHE_MIB)"
            }
        }
    }
    return $run
}

# ---------------------------------------------------------------------------------------------
# Stages

function Invoke-PrereqStage($Rec) {
    $needBuild = ($script:Selected -contains 'build') -and -not $SkipBuild
    $needRun = @($script:Selected | Where-Object { $_ -in @('smoke', 'qwen-baseline', 'qwen-tiered', 'flash-baseline', 'flash-tiered') }).Count -gt 0
    $needPy = $needRun -or ($script:Selected -contains 'pytests')
    function Add-Row([string]$Check, [string]$Status, [string]$Detail, [string]$Fix) {
        $script:PrereqRows += [ordered]@{ Check = $Check; Status = $Status; Detail = $Detail; Fix = $Fix }
    }
    $script:PrereqRows = @()

    # Windows 11
    $build = [Environment]::OSVersion.Version.Build
    if (-not $script:OnWindows) { Add-Row 'Windows 11' 'FAIL' ([Environment]::OSVersion.VersionString) 'This script runs on Windows 11 x64.' }
    elseif ($build -ge 22000) { Add-Row 'Windows 11' 'PASS' "build $build" '' }
    else { Add-Row 'Windows 11' 'WARN' "build $build (Windows 10?)" 'The runbook targets Windows 11 x64.' }

    # HIP SDK
    $hip = $env:HIP_PATH
    $hipFix = 'Install AMD HIP SDK for Windows 7.2 (it sets HIP_PATH), then open a new PowerShell window.'
    if (-not $hip) {
        Add-Row 'HIP_PATH' $(if ($needBuild -or $needRun) { 'FAIL' } else { 'WARN' }) 'not set' $hipFix
    } else {
        $version = Get-HipVersion $hip
        $status = 'PASS'
        if (-not (Test-Path -LiteralPath $hip)) { $status = 'FAIL' }
        elseif ($version -and -not $version.StartsWith('7.2')) { $status = 'WARN' }
        Add-Row 'HIP_PATH' $status "$hip (version $version)" 'HIP SDK 7.2 is the first release that lists gfx1201; 7.1.x had HIP memory API failures on RX 9070 cards.'
        $clang = Join-PathText $hip 'bin\clang++.exe'
        if (Test-Path -LiteralPath $clang) {
            Add-Row 'clang++.exe' 'PASS' $clang ''
        } else {
            $found = Get-ChildItem -LiteralPath $hip -Recurse -Filter 'clang++.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($found) {
                $script:ClangOverride = $found.FullName
                Add-Row 'clang++.exe' 'WARN' "not in HIP_PATH\bin; found $($found.FullName)" 'The build stage uses the manual configure of docs/windows-build.md with this compiler.'
            } else {
                Add-Row 'clang++.exe' $(if ($needBuild) { 'FAIL' } else { 'WARN' }) "not found under $hip" 'Reinstall AMD HIP SDK for Windows 7.2; docs/windows-build.md "Build".'
            }
        }
    }

    # Visual Studio x64 tools
    $vsFix = 'Install Visual Studio 2022 Build Tools with "Desktop development with C++", or start from Developer PowerShell for VS 2022: & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64'
    if ($env:VSCMD_ARG_TGT_ARCH -eq 'x64') {
        Add-Row 'VS 2022 x64 tools' 'PASS' "developer shell ($env:VSINSTALLDIR)" ''
    } elseif ($env:VSCMD_ARG_TGT_ARCH) {
        Add-Row 'VS 2022 x64 tools' 'WARN' "developer shell targets $env:VSCMD_ARG_TGT_ARCH; the build stage switches to x64" ''
    } else {
        $launcher = Find-VsDevShell
        if ($launcher) { Add-Row 'VS 2022 x64 tools' 'PASS' "not in a developer shell; the build stage runs $launcher" '' }
        else { Add-Row 'VS 2022 x64 tools' $(if ($needBuild) { 'FAIL' } else { 'WARN' }) 'Launch-VsDevShell.ps1 not found' $vsFix }
    }

    # CMake, Ninja, Git
    $cmakeOut = Get-NativeOutput 'cmake' @('--version')
    if ($cmakeOut -and $cmakeOut -match 'cmake version (\d+)\.(\d+)(\.\d+)?') {
        $ok = ([int]$Matches[1] -gt 3) -or ([int]$Matches[1] -eq 3 -and [int]$Matches[2] -ge 23)
        Add-Row 'CMake >= 3.23' $(if ($ok) { 'PASS' } elseif ($needBuild) { 'FAIL' } else { 'WARN' }) ($cmakeOut -split "`n")[0] 'CMake 3.23 or newer is required for CMakePresets.json version 4.'
    } else {
        Add-Row 'CMake >= 3.23' $(if ($needBuild) { 'FAIL' } else { 'WARN' }) 'not found' 'Install CMake 3.23 or newer (Visual Studio Build Tools include one).'
    }
    $ninjaOut = Get-NativeOutput 'ninja' @('--version')
    if ($ninjaOut) { Add-Row 'Ninja' 'PASS' $ninjaOut.Trim() '' }
    else { Add-Row 'Ninja' $(if ($needBuild) { 'FAIL' } else { 'WARN' }) 'not found' 'winget install Ninja-build.Ninja' }
    $gitOut = Get-NativeOutput 'git' @('--version')
    if ($gitOut) { Add-Row 'Git' 'PASS' $gitOut.Trim() '' } else { Add-Row 'Git' 'WARN' 'not found (commit hash is not recorded)' 'Install Git for Windows.' }

    # Python
    $pyOut = Get-NativeOutput $script:PyExe (@($script:PyPrefix) + @('-c', "import sys; print('%d.%d.%d' % sys.version_info[:3])"))
    $pyText = Format-CommandLine $script:PyExe $script:PyPrefix
    if ($pyOut -and $pyOut.Trim() -match '^(\d+)\.(\d+)\.\d+$') {
        $ok = ([int]$Matches[1] -gt 3) -or ([int]$Matches[1] -eq 3 -and [int]$Matches[2] -ge 10)
        Add-Row 'Python >= 3.10' $(if ($ok) { 'PASS' } elseif ($needPy) { 'FAIL' } else { 'WARN' }) "$($pyOut.Trim()) ($pyText)" 'Install Python 3.10 or newer from python.org, with the py launcher.'
    } else {
        Add-Row 'Python >= 3.10' $(if ($needPy) { 'FAIL' } else { 'WARN' }) "not found ($pyText)" 'Install Python 3.10 or newer from python.org, with the py launcher.'
    }

    # Disk, RAM, CPU, GPU
    try {
        $drive = New-Object IO.DriveInfo([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($script:Work)))
        $free = $drive.AvailableFreeSpace
        $status = 'PASS'
        if ($free -lt 5 * $script:GiB) { $status = 'FAIL' } elseif ($free -lt 20 * $script:GiB) { $status = 'WARN' }
        Add-Row 'Free disk (work dir)' $status "$(Format-Num $free 1 $script:GiB) GiB free on $($drive.Name)" 'Free space for logs, results and profiles (keep at least 20 GiB).'
    } catch {
        Add-Row 'Free disk (work dir)' 'WARN' $_.Exception.Message ''
    }
    $info = Get-EnvironmentInfo
    if ($info.RamBytes) {
        $status = $(if ($info.RamBytes -lt 30 * $script:GiB) { 'WARN' } else { 'PASS' })
        Add-Row 'RAM' $status "$(Format-Num $info.RamBytes 1 $script:GiB) GiB" 'The configs assume 32 GB; lower LLAMA_MOE_RAM_CACHE_MIB with less.'
    } else {
        Add-Row 'RAM' 'WARN' 'unknown (CIM query failed)' ''
    }
    if ($info.PhysicalCores) {
        $status = $(if ($info.PhysicalCores -ne $Threads) { 'WARN' } else { 'PASS' })
        Add-Row 'CPU' $status "$($info.Cpu), $($info.PhysicalCores) physical cores; configs use threads=$Threads" "The runbook sets threads to the physical core count: pass -Threads $($info.PhysicalCores)."
    }
    $gpuText = ($info.Gpus | ForEach-Object { "$($_.Name) (driver $($_.DriverVersion))" }) -join '; '
    if (-not $gpuText) { Add-Row 'GPU' 'WARN' 'no Win32_VideoController data' '' }
    elseif ($gpuText -match '9070') { Add-Row 'GPU' 'PASS' "$gpuText; Adrenalin $($info.AdrenalinVersion)" '' }
    else { Add-Row 'GPU' 'WARN' "$gpuText; no RX 9070 found" 'Install the Adrenalin driver listed for HIP SDK 7.2.' }

    # Inputs
    if ($SkipBuild -or $script:Selected -notcontains 'build') {
        if (Test-Path -LiteralPath $script:Exe) { Add-Row 'moeshift.exe' 'PASS' $script:Exe '' }
        else { Add-Row 'moeshift.exe' $(if ($needRun) { 'FAIL' } else { 'WARN' }) "not found: $($script:Exe)" 'Run the build stage (drop -SkipBuild) or pass -MoeshiftExe.' }
    }
    $inputs = @()
    if ($script:Selected -contains 'smoke') { $inputs += @{ Name = 'smoke GGUF'; Path = $SmokeModel } }
    if ($script:Selected -match '^qwen-') {
        $inputs += @{ Name = 'Qwen3.6 GGUF'; Path = $QwenModel }
        $inputs += @{ Name = 'Qwen3.6 experts'; Path = (Join-PathText $QwenExperts 'manifest.json') }
    }
    if ($script:Selected -match '^flash-') {
        $inputs += @{ Name = 'Flash Next GGUF'; Path = $FlashModel }
        $inputs += @{ Name = 'Flash Next shard 2'; Path = ($FlashModel -replace '00001-of-00002', '00002-of-00002') }
        $inputs += @{ Name = 'Flash Next experts'; Path = (Join-PathText $FlashExperts 'manifest.json') }
    }
    foreach ($item in $inputs) {
        if (Test-Path -LiteralPath $item.Path) { Add-Row $item.Name 'PASS' $item.Path '' }
        else { Add-Row $item.Name 'WARN' "missing: $($item.Path)" 'Download and prepare it (WINDOWS_TEST.md sections 3, 6, 7) or pass its path; its stage fails without it.' }
    }
    if ($script:OnWindows -and (Get-Process -Name 'moeshift' -ErrorAction SilentlyContinue)) {
        Add-Row 'No moeshift running' 'WARN' 'a moeshift process is running' 'Stop it first: it would hold port 8080 and skew memory numbers.'
    } elseif (Test-PortBusy) {
        Add-Row "Port $Port free" 'WARN' 'in use' "Stop whatever listens on port $Port."
    }

    # Table
    Write-Host ''
    Write-Host ('{0,-22} {1,-5} {2}' -f 'Check', 'Res.', 'Detail')
    Write-Host ('{0,-22} {1,-5} {2}' -f ('-' * 22), '-----', ('-' * 48))
    foreach ($row in $script:PrereqRows) {
        $color = @{ PASS = 'Green'; WARN = 'Yellow'; FAIL = 'Red' }[$row.Status]
        Write-Host ('{0,-22} {1,-5} {2}' -f $row.Check, $row.Status, $row.Detail) -ForegroundColor $color
    }
    $Rec.Checks = $script:PrereqRows
    Write-Utf8File (Join-PathText $script:Work 'environment.json') ($info | ConvertTo-Json -Depth 6)
    $hard = @($script:PrereqRows | Where-Object { $_.Status -eq 'FAIL' })
    foreach ($row in @($script:PrereqRows | Where-Object { $_.Status -eq 'WARN' })) {
        Add-Warn $Rec "$($row.Check): $($row.Detail)$(if ($row.Fix) { ' -- ' + $row.Fix })"
    }
    if ($hard.Count -gt 0) {
        Write-Host ''
        Write-Host 'Fix these first (docs/windows-build.md):' -ForegroundColor Red
        foreach ($row in $hard) {
            Write-Host "  - $($row.Check): $($row.Fix)" -ForegroundColor Red
            Add-Failure $Rec "$($row.Check): $($row.Detail) -- $($row.Fix)"
        }
    }
}

function Find-VsDevShell {
    $candidates = @()
    if (${env:ProgramFiles(x86)}) {
        $vswhere = Join-PathText ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        if (Test-Path -LiteralPath $vswhere) {
            $path = Get-NativeOutput $vswhere @('-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath')
            if ($path) { $candidates += (Join-PathText $path.Trim() 'Common7\Tools\Launch-VsDevShell.ps1') }
        }
        $candidates += Join-PathText ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Launch-VsDevShell.ps1'
    }
    if ($env:ProgramFiles) {
        foreach ($edition in @('Community', 'Professional', 'Enterprise', 'BuildTools')) {
            $candidates += Join-PathText $env:ProgramFiles "Microsoft Visual Studio\2022\$edition\Common7\Tools\Launch-VsDevShell.ps1"
        }
    }
    return $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}

function Invoke-BuildStage($Rec) {
    if ($SkipBuild) {
        $Rec.Status = 'SKIP'
        Add-Note $Rec "-SkipBuild: using $($script:Exe)"
        return
    }
    $logs = Join-PathText $script:Work 'logs'
    # docs/windows-build.md: Developer PowerShell for VS 2022 with the x64 toolset.
    if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
        $launcher = Find-VsDevShell
        if ($launcher) {
            Write-Host "> & `"$launcher`" -Arch amd64 -HostArch amd64" -ForegroundColor Cyan
            if (-not $DryRun) {
                Push-Location
                try { & $launcher -Arch amd64 -HostArch amd64 | Out-Null } finally { Pop-Location }
            }
        } elseif ($script:OnWindows) {
            Add-Warn $Rec 'not in a VS 2022 x64 developer shell and Launch-VsDevShell.ps1 was not found; the build will probably fail'
        }
    }
    $hip = "$env:HIP_PATH".TrimEnd('\')
    if (-not $hip) {
        Add-Failure $Rec 'HIP_PATH is not set: install AMD HIP SDK for Windows 7.2 (it sets HIP_PATH), then open a new PowerShell window'
        return
    }
    $clang = Join-PathText $hip 'bin\clang++.exe'
    $manual = $false
    if ($script:ClangOverride) { $clang = $script:ClangOverride; $manual = $true }
    elseif (-not $DryRun -and $hip -and -not (Test-Path -LiteralPath $clang)) {
        $found = Get-ChildItem -LiteralPath $hip -Recurse -Filter 'clang++.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) { $clang = $found.FullName; $manual = $true }
    }
    Write-Host "> `$env:Path = `"`$env:HIP_PATH\bin;`$env:Path`"   (done at start)" -ForegroundColor Cyan
    $configureLog = Join-PathText $logs 'build-configure.log'
    $buildLog = Join-PathText $logs 'build.log'
    if (-not $DryRun) {
        foreach ($file in @($configureLog, $buildLog)) { if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file -Force } }
    }
    if ($manual) {
        Add-Note $Rec "clang++.exe is not in HIP_PATH\bin; manual configure with $clang (docs/windows-build.md)"
        $cdir = Split-Path -Parent $clang
        $code = Invoke-Logged 'cmake' @('-S', '.', '-B', $script:ManualBuildDir, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
            '-DGGML_HIP=ON', '-DGPU_TARGETS=gfx1201', "-DCMAKE_PREFIX_PATH=$hip",
            "-DCMAKE_C_COMPILER=$(Join-PathText $cdir 'clang.exe')", "-DCMAKE_CXX_COMPILER=$clang") $configureLog
        $buildDir = $script:ManualBuildDir
    } else {
        $code = Invoke-Logged 'cmake' @('--preset', 'x64-windows-hip-release') $configureLog
        $buildDir = $script:PresetBuildDir
    }
    if ($code -ne 0) { Add-Failure $Rec "cmake configure exited with $code" $configureLog; return }
    if (-not $DryRun) {
        if ((Read-SharedText $configureLog) -notmatch 'HIP and hipBLAS found') {
            Add-Failure $Rec 'configure output lacks "HIP and hipBLAS found": HIP is not enabled (docs/windows-build.md "Troubleshooting")' $configureLog
            return
        }
        Add-Note $Rec 'configure: HIP and hipBLAS found'
    }
    $code = Invoke-Logged 'cmake' @('--build', $buildDir, '--target', 'moeshift') $buildLog
    if ($code -ne 0) { Add-Failure $Rec "cmake --build exited with $code" $buildLog; return }
    if (-not $MoeshiftExe) { $script:Exe = Join-PathText $script:Repo "$buildDir\bin\moeshift.exe" }
    $code = Invoke-Logged $script:Exe @('--version') $buildLog
    if ($DryRun) { return }
    $expected = 'MoEShift ' + (Read-SharedText (Join-PathText $script:Repo 'moeshift-version.txt')).Trim()
    $version = ($script:LastOutput -join ' ').Trim()
    if ($code -ne 0) { Add-Failure $Rec "moeshift.exe --version exited with $code" $buildLog; return }
    if ($version -notlike "$expected*") { Add-Warn $Rec "--version printed '$version', expected '$expected-dev'" }
    else { Add-Note $Rec "built $($script:Exe): $version" }
}

function Invoke-PytestsStage($Rec) {
    $log = Join-PathText (Join-PathText $script:Work 'logs') 'pytests.log'
    if (-not $DryRun -and (Test-Path -LiteralPath $log)) { Remove-Item -LiteralPath $log -Force }
    $venvPython = Get-VenvPython
    if (-not (Test-Path -LiteralPath $venvPython)) {
        $launcher = @(if (Get-Command 'py' -ErrorAction SilentlyContinue) { 'py', '-3' } elseif ($Python) { $Python } else { 'python' })
        $code = Invoke-Logged $launcher[0] (@($launcher | Select-Object -Skip 1) + @('-m', 'venv', (Join-PathText $script:Repo '.venv'))) $log
        if ($code -ne 0) { Add-Failure $Rec "creating .venv exited with $code" $log; return }
    }
    if (-not $Python) { $script:PyExe = $venvPython; $script:PyPrefix = @() }
    $code = Invoke-Logged $venvPython @('-m', 'pip', 'install', (Get-Tool 'gguf-py')) $log
    if ($code -ne 0) { Add-Failure $Rec "pip install gguf-py exited with $code" $log; return }
    foreach ($test in @('tests\test-moeshift-experts.py', 'tests\test-moeshift-bench.py')) {
        $code = Invoke-Logged $venvPython @((Get-Tool $test)) $log
        if ($code -ne 0) { Add-Failure $Rec "$test exited with $code" $log }
        elseif (-not $DryRun) { Add-Note $Rec "$test`: OK" }
    }
}

function Test-Inputs($Rec, [string[]]$Paths, [string]$Hint) {
    $ok = $true
    foreach ($path in $Paths) {
        if (-not $DryRun -and -not (Test-Path -LiteralPath $path)) {
            Add-Failure $Rec "missing: $path. $Hint"
            $ok = $false
        }
    }
    return $ok
}

function Invoke-SmokeStage($Rec) {
    if (-not (Test-Inputs $Rec @($SmokeModel) 'Download a small ordinary GGUF (WINDOWS_TEST.md section 3) or pass -SmokeModel.')) { return }
    [void](Invoke-ModelRun -Rec $Rec -Name 'smoke' -Config (New-SmokeConfig) -Alias 'smoke' `
        -CorrectnessLabel 'win-smoke' -Checks $script:SmokeChecks)
}

function Get-ExpertsHint([string]$Model, [string]$Experts) {
    return "Prepare the experts first: python tools\moe\experts.py extract --model `"$Model`" --out-dir `"$Experts`", then verify (WINDOWS_TEST.md sections 6 and 7)."
}

function Get-ModelSpec([string]$Key) {
    if ($Key -eq 'qwen') {
        return @{ Key = 'qwen'; Base = 'qwen36'; Alias = $QwenAlias; Model = $QwenModel; Experts = $QwenExperts
                  PrefillBank = 256; Baseline = 'qwen-baseline'; SweepFile = $QwenSweepFile }
    }
    return @{ Key = 'flash'; Base = 'flash'; Alias = $FlashAlias; Model = $FlashModel; Experts = $FlashExperts
              PrefillBank = 512; Baseline = 'flash-baseline'; SweepFile = $FlashSweepFile }
}

function Invoke-QwenBaselineStage($Rec) {
    $m = Get-ModelSpec 'qwen'
    if (-not (Test-Inputs $Rec @($m.Model, (Join-PathText $m.Experts 'manifest.json')) (Get-ExpertsHint $m.Model $m.Experts))) { return }
    $config = New-SsdConfig $m.Alias $m.Model $m.Experts 40960 $m.PrefillBank $null
    [void](Invoke-ModelRun -Rec $Rec -Name 'qwen36' -Config $config -Alias $m.Alias -Perf -PerfLabel 'win-qwen36' `
        -CorrectnessLabel 'win-qwen36' -Checks $script:SsdChecks)
    $Rec.CtxSize = 40960
}

function Get-FlashSizes([int]$Ctx) {
    # WINDOWS_TEST.md section 7 steps 1-4. $null means bench.py's default 4096,16384,32768.
    switch ($Ctx) {
        8192 { return '4096' }
        20480 { return '4096,16384' }
        40960 { return $null }
        65536 { return '32768' }
    }
    $sizes = @(4096, 16384, 32768 | Where-Object { 1.02 * $_ + 600 -le $Ctx })
    if ($sizes.Count -eq 0) { return '4096' }
    return ($sizes -join ',')
}

function Get-CtxTag([int]$Ctx) { return [string][int]($Ctx / 1024) + 'k' }

function Invoke-FlashBaselineStage($Rec) {
    $m = Get-ModelSpec 'flash'
    $shard2 = $m.Model -replace '00001-of-00002', '00002-of-00002'
    if (-not (Test-Inputs $Rec @($m.Model, $shard2, (Join-PathText $m.Experts 'manifest.json')) (Get-ExpertsHint $m.Model $m.Experts))) { return }
    $lastGood = 0
    $index = 0
    foreach ($ctx in $script:FlashCtx) {
        $tag = Get-CtxTag $ctx
        $config = New-SsdConfig $m.Alias $m.Model $m.Experts $ctx $m.PrefillBank $null
        $failuresBefore = $Rec.Failures.Count
        $statusBefore = $Rec.Status
        $run = Invoke-ModelRun -Rec $Rec -Name "flash-$tag" -Config $config -Alias $m.Alias -Perf -PerfLabel "win-flash-$tag" `
            -PerfSizes (Get-FlashSizes $ctx) -Checks $script:SsdChecks
        if ($run.Ok) { $lastGood = $ctx; $index++; continue }
        if ($index -gt 0) {
            # A larger ctx-size failing is a result, not a broken stage: keep the earlier steps.
            for ($i = $failuresBefore; $i -lt $Rec.Failures.Count; $i++) { $Rec.Failures[$i].Message = '(soft) ' + $Rec.Failures[$i].Message }
            $Rec.Status = $(if ($statusBefore -eq 'PASS') { 'WARN' } else { $statusBefore })
            Add-Warn $Rec "ctx-size $ctx failed; stopped raising ctx-size (largest working: $lastGood)"
        }
        break
    }
    if ($DryRun) { $lastGood = $script:FlashCtx[-1] }
    $Rec.CtxSize = $lastGood
    if ($lastGood -eq 0) { return }
    # Step 5: correctness at the largest ctx-size that worked; flash-tiered uses the same one.
    $tag = Get-CtxTag $lastGood
    $config = New-SsdConfig $m.Alias $m.Model $m.Experts $lastGood $m.PrefillBank $null
    [void](Invoke-ModelRun -Rec $Rec -Name "flash-$tag" -LogName 'flash-correctness' -Config $config -Alias $m.Alias `
        -CorrectnessLabel 'win-flash' -Checks @())
}

function Get-BaselineCorrectness($Baseline) {
    foreach ($run in @($Baseline.Runs)) {
        $file = Get-Prop $run 'CorrectnessJson'
        if ($file) { return $file }
    }
    return $null
}

function Invoke-TieredStage($Rec, [string]$Key) {
    $m = Get-ModelSpec $Key
    $logs = Join-PathText $script:Work 'logs'
    $profiles = Join-PathText $script:Work 'profiles'
    $baseline = Get-StageRecord $m.Baseline
    $ctx = 40960
    $baselineJson = $null
    if ($DryRun) {
        if ($Key -eq 'flash') { $ctx = $script:FlashCtx[-1] }
        $baselineJson = Join-PathText (Join-PathText $script:Work 'results') "<time>-win-$($m.Base)-correctness.json"
    } else {
        # WINDOWS_TEST.md 7b: only after the baseline stage worked.
        if ($null -eq $baseline -or $baseline.Status -notin @('PASS', 'WARN')) {
            $Rec.Status = 'SKIP'
            Add-Note $Rec "$($m.Baseline) has not passed in $($script:Work); run it first (WINDOWS_TEST.md 7b)"
            return
        }
        if ($Key -eq 'flash') { $ctx = [int](Get-Prop $baseline 'CtxSize') }
        if ($ctx -le 0) { $Rec.Status = 'SKIP'; Add-Note $Rec 'flash-baseline recorded no working ctx-size'; return }
        $baselineJson = Get-BaselineCorrectness $baseline
        if (-not (Test-Inputs $Rec @($m.Model, (Join-PathText $m.Experts 'manifest.json')) (Get-ExpertsHint $m.Model $m.Experts))) { return }
        Initialize-Directory $profiles
    }
    $prewarm = Join-PathText $profiles "$($m.Base)-prewarm.txt"
    $sweep = $m.SweepFile
    $isTable = $false
    if ($sweep) {
        if (-not $DryRun -and -not (Test-Path -LiteralPath $sweep)) { Add-Failure $Rec "sweep file not found: $sweep"; return }
        $first = ''
        if (-not $DryRun) { $first = (Get-Content -LiteralPath $sweep -TotalCount 1) + '' }
        $isTable = $first.StartsWith('# LLAMA_MOE_PREWARM')
        if ($isTable) {
            Write-Host "> Copy-Item `"$sweep`" `"$prewarm`"   (ready prewarm table)" -ForegroundColor Cyan
            if (-not $DryRun) { Copy-Item -LiteralPath $sweep -Destination $prewarm -Force }
            Add-Note $Rec "prewarm table from $sweep"
        } else {
            Add-Note $Rec "usage profile from $sweep"
        }
    } else {
        # 7b step 1: record a usage profile with the correctness prompts, not with perf.
        $sweep = Join-PathText $profiles "$($m.Base)-sweep.txt"
        if (-not $DryRun -and (Test-Path -LiteralPath $sweep)) { Remove-Item -LiteralPath $sweep -Force }
        $config = New-SsdConfig $m.Alias $m.Model $m.Experts $ctx $m.PrefillBank ([ordered]@{ LLAMA_MOE_SWEEP = (ConvertTo-JsonPath $sweep) })
        $run = Invoke-ModelRun -Rec $Rec -Name "$($m.Base)-sweep" -Config $config -Alias $m.Alias `
            -CorrectnessLabel "win-$($m.Base)-sweep" -Checks $script:SsdChecks
        if (-not $run.Ok) { return }
        Add-Note $Rec "usage profile recorded with bench.py correctness: $sweep"
    }
    if (-not $isTable) {
        $code = Invoke-Python @((Get-Tool 'tools\moe\hotness.py'), $sweep, '--out', $prewarm) (Join-PathText $logs "$($m.Base)-hotness.txt")
        if ($code -ne 0) { Add-Failure $Rec "hotness.py exited with $code" (Join-PathText $logs "$($m.Base)-hotness.txt"); return }
    }

    # 7b step 2: the baseline config with the three tiered keys.
    $overrides = [ordered]@{
        LLAMA_MOE_VRAM_EXPERT_MIB = $TieredVramExpertMiB
        LLAMA_MOE_RAM_CACHE_MIB = $TieredRamCacheMiB
        LLAMA_MOE_PREWARM = (ConvertTo-JsonPath $prewarm)
    }
    $config = New-SsdConfig $m.Alias $m.Model $m.Experts $ctx $m.PrefillBank $overrides
    $sizes = $null
    if ($Key -eq 'flash') { $sizes = Get-FlashSizes $ctx }
    $run = Invoke-ModelRun -Rec $Rec -Name "$($m.Base)-tiered" -Config $config -Alias $m.Alias -Perf `
        -PerfLabel "win-$($m.Base)-tiered" -PerfSizes $sizes -CorrectnessLabel "win-$($m.Base)-tiered" `
        -Checks ($script:SsdChecks + $script:TieredChecks)
    $Rec.CtxSize = $ctx

    # 7b step 3.4: the tiers change where experts are read from, not what is computed.
    if (-not $baselineJson) { Add-Warn $Rec "no baseline correctness file in $($m.Baseline); compare skipped"; return }
    if (-not $run.CorrectnessJson -and -not $DryRun) { return }
    $tiered = $(if ($run.CorrectnessJson) { $run.CorrectnessJson } else { Join-PathText (Join-PathText $script:Work 'results') "<time>-win-$($m.Base)-tiered-correctness.json" })
    $compareLog = Join-PathText $logs "$($m.Base)-tiered-compare.txt"
    if (-not $DryRun -and (Test-Path -LiteralPath $compareLog)) { Remove-Item -LiteralPath $compareLog -Force }
    $code = Invoke-Python @((Get-Tool 'tools\moe\bench.py'), 'compare', $baselineJson, $tiered, '-v') $compareLog
    $summary = @($script:LastOutput | Where-Object { $_ -match 'outputs differ' } | Select-Object -Last 1)
    $Rec.Compare = [ordered]@{ Baseline = $baselineJson; Tiered = $tiered; ExitCode = $code; Summary = $(if ($summary) { $summary[0] } else { $null }); Log = $compareLog }
    if ($code -eq 1) {
        Add-Warn $Rec "tiered output differs from the baseline ($($Rec.Compare.Summary)); WINDOWS_TEST.md 7b: rerun without LLAMA_MOE_PREWARM, then with LLAMA_MOE_VRAM_EXPERT_MIB 0, and send all logs"
    } elseif ($code -ne 0) {
        Add-Warn $Rec "bench.py compare exited with $code (see $compareLog)"
    } elseif (-not $DryRun) {
        Add-Note $Rec "correctness identical to the baseline ($($Rec.Compare.Summary))"
    }
}

# ---------------------------------------------------------------------------------------------
# Summary and zip

function Format-Triplet($Values, [int]$Digits = 1, [double]$Scale = 1.0, [string]$Unit = '') {
    return (@($Values | ForEach-Object { Format-Num $_ $Digits $Scale $Unit }) -join ' / ')
}

function ConvertTo-MdCell([string]$Text) {
    return ($Text -replace '\|', '\|' -replace "`r?`n", ' ')
}

function Get-PerfRows($Records) {
    $rows = @()
    foreach ($rec in $Records) {
        foreach ($run in @($rec.Runs)) {
            foreach ($file in @(Get-Prop $run 'PerfJson')) {
                if (-not $file -or -not (Test-Path -LiteralPath $file)) { continue }
                $report = Read-SharedText $file | ConvertFrom-Json
                $results = @($report.results)
                $peakRam = 0.0; $peakVram = 0.0; $vramWhole = $false
                foreach ($item in $results) {
                    $mem = $item.memory
                    $peakRam = [Math]::Max($peakRam, [double](Get-Prop $mem 'peak_ram_bytes'))
                    $proc = [double](Get-Prop $mem 'peak_vram_process_bytes')
                    if ($proc -gt 0) { $peakVram = [Math]::Max($peakVram, $proc) }
                    else {
                        $adapter = [double](Get-Prop $mem 'peak_vram_adapter_bytes')
                        if ($adapter -gt 0) { $peakVram = [Math]::Max($peakVram, $adapter); $vramWhole = $true }
                    }
                }
                $methods = @($results | ForEach-Object { Get-Prop (Get-Prop $_ 'moe_last_run') 'method' } | Where-Object { $_ } | Select-Object -Unique)
                $rows += [ordered]@{
                    Stage = $rec.Stage
                    Label = $report.label
                    File = Split-Path -Leaf $file
                    Sizes = (@($results | ForEach-Object { Get-CtxTag ([int]$_.target_tokens) }) -join ' / ')
                    PromptTokens = Format-Triplet @($results | ForEach-Object { Get-Prop $_.median 'prompt_n' }) 0
                    Decode = Format-Triplet @($results | ForEach-Object { Get-Prop $_.median 'predicted_per_second' }) 2
                    Prompt = Format-Triplet @($results | ForEach-Object { Get-Prop $_.median 'prompt_per_second' }) 1
                    Ttft = Format-Triplet @($results | ForEach-Object { Get-Prop $_.median 'ttft_ms' }) 2 1000
                    VramHit = Format-Triplet @($results | ForEach-Object { Get-Prop (Get-Prop $_ 'moe_last_run') 'hit_rate' }) 1 0.01 '%'
                    RamHit = Format-Triplet @($results | ForEach-Object { Get-Prop (Get-Prop $_ 'moe_last_run') 'ram_tier_hit_rate' }) 1 0.01 '%'
                    Nvme = Format-Triplet @($results | ForEach-Object { Get-Prop (Get-Prop $_ 'moe_last_run') 'read_bytes_per_token' }) 1 1048576
                    PeakRam = $(if ($peakRam -gt 0) { Format-Num $peakRam 2 $script:GiB } else { 'n/a' })
                    PeakVram = $(if ($peakVram -gt 0) { (Format-Num $peakVram 2 $script:GiB) + $(if ($vramWhole) { ' (GPU)' } else { '' }) } else { 'n/a' })
                    PeakVramBytes = $peakVram
                    Method = $(if ($methods) { $methods -join ', ' } else { 'n/a' })
                }
            }
        }
    }
    return $rows
}

function Get-Text($Value) {
    if ($null -eq $Value -or "$Value" -eq '') { return 'n/a' }
    return "$Value"
}

function New-SummaryMarkdown($Info, $Records) {
    $md = New-Object System.Collections.Generic.List[string]
    $md.Add('# MoEShift Windows evaluation')
    $md.Add('')
    $md.Add("- Created: $($Info.Created) (UTC $($Info.CreatedUtc))")
    $md.Add("- Commit: ``$(Get-Text $Info.Commit)`` on $(Get-Text $Info.Branch)$(if ($Info.Modified) { ' (modified working tree)' })")
    $md.Add("- Windows: $(Get-Text $Info.Windows); PowerShell $($Info.PowerShell)")
    $md.Add("- CPU: $(Get-Text $Info.Cpu), $(Get-Text $Info.PhysicalCores) cores / $($Info.LogicalProcessors) threads; RAM: $(Format-Num $Info.RamBytes 1 $script:GiB) GiB")
    $gpus = (@($Info.Gpus) | ForEach-Object { "$(Get-Prop $_ 'Name') (driver $(Get-Prop $_ 'DriverVersion'), $(Get-Prop $_ 'DriverDate'))" }) -join '; '
    $md.Add("- GPU: $(Get-Text $gpus); Adrenalin: $(Get-Text $Info.AdrenalinVersion) $($Info.AdrenalinEdition)")
    $md.Add("- HIP SDK: $(Get-Text $Info.HipSdkVersion) (HIP_PATH ``$(Get-Text $Info.HipPath)``; hipconfig: $(Get-Text $Info.HipConfigVersion); clang: $(Get-Text $Info.HipClang))")
    $p = $Info.Parameters
    $md.Add("- Parameters: stages $(Get-Prop $p 'Stages'); threads $(Get-Prop $p 'Threads'); tiered VRAM $(Get-Prop $p 'TieredVramExpertMiB') MiB, RAM tier $(Get-Prop $p 'TieredRamCacheMiB') MiB; Flash ctx steps $(Get-Prop $p 'FlashCtxSizes')")
    $md.Add('')
    $md.Add('## Stages')
    $md.Add('')
    $md.Add('| Stage | Status | Duration | Notes |')
    $md.Add('|---|---|---:|---|')
    foreach ($rec in $Records) {
        $notes = @(@($rec.Notes) + @($rec.Failures | ForEach-Object { 'FAILED: ' + (Get-Prop $_ 'Message') }) + @($rec.Warnings | ForEach-Object { 'warning: ' + $_ }) | Where-Object { $_ })
        $duration = [TimeSpan]::FromSeconds([int]$rec.DurationSec).ToString()
        $md.Add("| $($rec.Stage) | **$($rec.Status)** | $duration | $(ConvertTo-MdCell ($notes -join '<br>')) |")
    }
    $md.Add('')
    $md.Add('## Speed, expert cache and memory (bench.py perf)')
    $md.Add('')
    $md.Add('Each cell lists the prompt sizes in order (about 4k / 16k / 32k tokens). Medians of 3 runs after 1 warmup; hit rates and NVMe reads from the last run''s `LLAMA_MOE_QUIET=0` log counters. Peak memory is the maximum over all sizes (moeshift processes; "(GPU)" = whole adapter).')
    $md.Add('')
    $md.Add('| Stage | Run | Sizes | Prompt tok | Decode tok/s | Prompt tok/s | TTFT s | VRAM hit | RAM-tier hit | NVMe MiB/token | Peak RAM GiB | Peak VRAM GiB | Stats |')
    $md.Add('|---|---|---|---|---|---|---|---|---|---|---:|---:|---|')
    $perfRows = @(Get-PerfRows $Records)
    foreach ($row in $perfRows) {
        $vram = $row.PeakVram
        if ($row.PeakVramBytes -gt $VramWarnGiB * $script:GiB) { $vram = "**$vram (over $VramWarnGiB)**" }
        $md.Add("| $($row.Stage) | $($row.Label) | $($row.Sizes) | $($row.PromptTokens) | $($row.Decode) | $($row.Prompt) | $($row.Ttft) | $($row.VramHit) | $($row.RamHit) | $($row.Nvme) | $($row.PeakRam) | $vram | $($row.Method) |")
    }
    if ($perfRows.Count -eq 0) { $md.Add('| (no perf results) | | | | | | | | | | | | |') }
    $md.Add('')
    $md.Add('## Memory over each whole server run (script sampler, every 3 s)')
    $md.Add('')
    $md.Add('| Stage | Run | Dedicated VRAM, moeshift GiB | Dedicated VRAM, whole GPU GiB | moeshift working set GiB | System memory used | Stopped by |')
    $md.Add('|---|---|---:|---:|---:|---:|---|')
    foreach ($rec in $Records) {
        foreach ($run in @($rec.Runs)) {
            $mem = Get-Prop $run 'Memory'
            if ($null -eq $mem) { $cells = 'n/a | n/a | n/a | n/a' }
            else {
                $cells = "$(Format-Num (Get-Prop $mem 'PeakProcessVramBytes') 2 $script:GiB) | $(Format-Num (Get-Prop $mem 'PeakAdapterVramBytes') 2 $script:GiB) | $(Format-Num (Get-Prop $mem 'PeakWorkingSetBytes') 2 $script:GiB) | $(Format-Num (Get-Prop $mem 'PeakSystemMemoryPct') 0 1 '%')"
            }
            $md.Add("| $($rec.Stage) | $(Get-Prop $run 'Name') | $cells | $(ConvertTo-MdCell "$(Get-Prop $run 'StopMethod')") |")
        }
    }
    $md.Add('')
    $md.Add('## Correctness')
    $md.Add('')
    $md.Add('| Stage | Run | Chat reply | Correctness dump | Compared with baseline |')
    $md.Add('|---|---|---|---|---|')
    foreach ($rec in $Records) {
        $compare = Get-Prop $rec 'Compare'
        foreach ($run in @($rec.Runs)) {
            $dump = Get-Prop $run 'CorrectnessJson'
            if (-not $dump -and -not (Get-Prop $run 'ChatReply')) { continue }
            $cmp = ''
            if ($compare -and $dump -and (Get-Prop $compare 'Tiered') -eq $dump) {
                $cmp = "$(Get-Prop $compare 'Summary') (exit $(Get-Prop $compare 'ExitCode'))"
            }
            $reply = "$(Get-Prop $run 'ChatReply')"
            if ($reply.Length -gt 80) { $reply = $reply.Substring(0, 80) + '...' }
            $md.Add("| $($rec.Stage) | $(Get-Prop $run 'Name') | $(ConvertTo-MdCell $reply) | $(if ($dump) { Split-Path -Leaf $dump }) | $(ConvertTo-MdCell $cmp) |")
        }
    }
    $md.Add('')
    $md.Add('## Key log lines')
    $md.Add('')
    foreach ($rec in $Records) {
        foreach ($run in @($rec.Runs)) {
            $lines = @(Get-Prop $run 'KeyLines')
            if ($lines.Count -eq 0) { continue }
            $md.Add("$($rec.Stage) / $(Get-Prop $run 'Name'):")
            $md.Add('')
            $md.Add('```text')
            foreach ($line in $lines) { $md.Add([string]$line) }
            $md.Add('```')
            $md.Add('')
        }
    }
    $failed = @($Records | Where-Object { @($_.Failures).Count -gt 0 })
    if ($failed.Count -gt 0) {
        $md.Add('## Failures (last 50 log lines)')
        $md.Add('')
        foreach ($rec in $failed) {
            foreach ($failure in @($rec.Failures)) {
                $md.Add("### $($rec.Stage): $(Get-Prop $failure 'Message')")
                $md.Add('')
                $tail = @(Get-Prop $failure 'Tail')
                if ($tail.Count -gt 0) {
                    $md.Add("Log: ``$(Get-Prop $failure 'Log')``")
                    $md.Add('')
                    $md.Add('```text')
                    foreach ($line in $tail) { $md.Add([string]$line) }
                    $md.Add('```')
                    $md.Add('')
                }
            }
        }
    }
    $md.Add('Files: `results\` (bench.py JSON and Markdown), `logs\` (server logs, tool output, memory CSV), `configs\`, `profiles\`, `stages\` (per-stage records), `environment.json`.')
    $md.Add('')
    return ($md -join "`n")
}

function Invoke-CollectStage($Rec) {
    $summaryPath = Join-PathText $script:Work 'summary.md'
    $info = Get-EnvironmentInfo
    $stamp = (Get-Date).ToString('yyyyMMdd-HHmm')
    $short = $(if ($info.Commit) { $info.Commit.Substring(0, [Math]::Min(9, $info.Commit.Length)) } else { 'nocommit' })
    $zip = Join-PathText $script:Work "moeshift-eval-$short-$stamp.zip"
    $parts = @('summary.md', 'environment.json', 'stages', 'configs', 'logs', 'results', 'profiles')
    if ($DryRun) {
        Write-Host "> write $summaryPath from stages\*.json and results\*.json" -ForegroundColor Cyan
        Write-Host "> Compress-Archive -Path $($parts -join ',') -DestinationPath `"$zip`"" -ForegroundColor Cyan
        return
    }
    Write-Utf8File (Join-PathText $script:Work 'environment.json') ($info | ConvertTo-Json -Depth 6)
    $records = @()
    foreach ($name in $script:AllStages) {
        if ($name -eq 'collect') { continue }
        $record = Get-StageRecord $name
        if ($record) { $records += $record }
    }
    Write-Utf8File $summaryPath (New-SummaryMarkdown $info $records)
    Add-Note $Rec "wrote $summaryPath"
    $paths = @($parts | ForEach-Object { Join-PathText $script:Work $_ } | Where-Object { Test-Path -LiteralPath $_ })
    Compress-Archive -Path $paths -DestinationPath $zip -Force
    $Rec.Zip = $zip
    Add-Note $Rec "wrote $zip"
    Write-Host ''
    Write-Host "Send this file back: $zip" -ForegroundColor Green
}

# ---------------------------------------------------------------------------------------------
# Main

function Invoke-Main {
    if (-not $SmokeModel) { $script:SmokeModel = Join-PathText $Root 'models\smoke\Qwen3-0.6B-Q8_0.gguf' } else { $script:SmokeModel = $SmokeModel }
    if (-not $QwenModel) { $script:QwenModel = Join-PathText $Root 'models\qwen-3.6-35b-a3b-q6-xl\Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf' } else { $script:QwenModel = $QwenModel }
    if (-not $QwenExperts) { $script:QwenExperts = Join-PathText $Root 'models\qwen-3.6-35b-a3b-q6-xl\experts' } else { $script:QwenExperts = $QwenExperts }
    if (-not $FlashModel) { $script:FlashModel = Join-PathText $Root 'models\qwen-3.8-flash-next-rco-gsq-iq3-xxs\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf' } else { $script:FlashModel = $FlashModel }
    if (-not $FlashExperts) { $script:FlashExperts = Join-PathText $Root 'models\qwen-3.8-flash-next-rco-gsq-iq3-xxs\experts' } else { $script:FlashExperts = $FlashExperts }
    if (-not $WorkDir) { $script:Work = Join-PathText $Root 'eval' } else { $script:Work = $WorkDir }
    $script:Work = [IO.Path]::GetFullPath($script:Work)
    if (-not (Test-Path -LiteralPath ([IO.Path]::GetPathRoot($script:Work)))) {
        throw "the drive of $($script:Work) does not exist; pass -Root (for example -Root E:\MoEShift) or -WorkDir"
    }

    # "-Stages a,b" arrives as one string through powershell -File.
    $requested = @($Stages | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().ToLowerInvariant() } | Where-Object { $_ })
    if ($requested -contains 'all') { $requested = $script:AllStages }
    $unknown = @($requested | Where-Object { $script:AllStages -notcontains $_ })
    if ($unknown.Count) { throw "unknown stage(s): $($unknown -join ', '). Valid: $($script:AllStages -join ', ')" }
    $script:Selected = @($script:AllStages | Where-Object { $requested -contains $_ })
    $script:FlashCtx = @($FlashCtxSizes | ForEach-Object { $_ -split ',' } | Where-Object { $_.Trim() } | ForEach-Object { [int]$_.Trim() })

    if ($MoeshiftExe) { $script:Exe = $MoeshiftExe }
    else {
        $script:Exe = Join-PathText $script:Repo "$($script:PresetBuildDir)\bin\moeshift.exe"
        $manual = Join-PathText $script:Repo "$($script:ManualBuildDir)\bin\moeshift.exe"
        if (-not (Test-Path -LiteralPath $script:Exe) -and (Test-Path -LiteralPath $manual)) { $script:Exe = $manual }
    }
    Resolve-Python
    $script:Records = [ordered]@{}
    $script:ClangOverride = $null

    Write-Banner "MoEShift Windows evaluation$(if ($DryRun) { ' -- DRY RUN, nothing is executed' })"
    Write-Host "Repository : $($script:Repo)"
    Write-Host "Work dir   : $($script:Work)"
    Write-Host "Stages     : $($script:Selected -join ', ')"
    Write-Host "moeshift   : $($script:Exe)"
    Write-Host "Python     : $(Format-CommandLine $script:PyExe $script:PyPrefix)"
    foreach ($dir in @('configs', 'logs', 'results', 'stages')) { Initialize-Directory (Join-PathText $script:Work $dir) }

    # docs/windows-build.md: keep %HIP_PATH%\bin on PATH so the hipBLAS and rocBLAS DLLs are found.
    if ($env:HIP_PATH) {
        $hipBin = Join-PathText $env:HIP_PATH 'bin'
        if (($env:Path -split ';') -notcontains $hipBin) { $env:Path = "$hipBin;$env:Path" }
    }
    $env:PYTHONUTF8 = '1'
    $savedEncoding = $null
    try { $savedEncoding = [Console]::OutputEncoding; [Console]::OutputEncoding = $script:Utf8 } catch { $savedEncoding = $null }

    Push-Location $script:Repo
    try {
        foreach ($stage in $script:Selected) {
            switch ($stage) {
                'prereq' {
                    Invoke-Stage 'prereq' { param($r) Invoke-PrereqStage $r }
                    if ($script:Records['prereq'].Status -eq 'FAIL' -and -not $DryRun) {
                        Write-Loud 'Prerequisites failed; fix the items above and run the script again.'
                        return 1
                    }
                }
                'build' {
                    Invoke-Stage 'build' { param($r) Invoke-BuildStage $r }
                    if ($script:Records['build'].Status -eq 'FAIL') { Write-Loud 'Build failed; the run stages below will fail without moeshift.exe.' }
                }
                'pytests' { Invoke-Stage 'pytests' { param($r) Invoke-PytestsStage $r } }
                'smoke' { Invoke-Stage 'smoke' { param($r) Invoke-SmokeStage $r } }
                'qwen-baseline' { Invoke-Stage 'qwen-baseline' { param($r) Invoke-QwenBaselineStage $r } }
                'qwen-tiered' { Invoke-Stage 'qwen-tiered' { param($r) Invoke-TieredStage $r 'qwen' } }
                'flash-baseline' { Invoke-Stage 'flash-baseline' { param($r) Invoke-FlashBaselineStage $r } }
                'flash-tiered' { Invoke-Stage 'flash-tiered' { param($r) Invoke-TieredStage $r 'flash' } }
                'collect' { Invoke-Stage 'collect' { param($r) Invoke-CollectStage $r } }
            }
        }
    } finally {
        Pop-Location
        if ($savedEncoding) { try { [Console]::OutputEncoding = $savedEncoding } catch { Write-Verbose 'console encoding not restored' } }
    }

    Write-Banner 'Result'
    foreach ($name in $script:Records.Keys) {
        $status = $script:Records[$name].Status
        $color = @{ PASS = 'Green'; WARN = 'Yellow'; FAIL = 'Red'; SKIP = 'DarkGray' }[$status]
        Write-Host ('{0,-16} {1}' -f $name, $status) -ForegroundColor $color
    }
    if (@($script:Records.Values | Where-Object { $_.Status -eq 'FAIL' }).Count -gt 0) { return 1 }
    return 0
}

# Dot-sourcing (". .\moeshift-eval.ps1") only loads the functions, for testing.
if ($MyInvocation.InvocationName -ne '.') {
    $exitCode = Invoke-Main
    exit $exitCode
}
