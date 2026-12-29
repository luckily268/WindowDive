param([switch]$Register)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'Windive.exe'
$manifest = Join-Path $root '.installed-files.json'
$key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\MiniSkydive'
if (!(Test-Path -LiteralPath $manifest) -or (Test-Path -LiteralPath (Join-Path $root '.git'))) { throw 'Unknown installation' }
if ($Register) {
    $version = Get-Content -LiteralPath (Join-Path $root 'src\skydive_agent\__init__.py') -Raw
    if ($version -notmatch '__version__\s*=\s*"([0-9.]+)"') { throw 'Unknown version' }
    New-Item -Path $key -Force | Out-Null
    $values = @{
        DisplayName = 'Windive'
        DisplayVersion = $Matches[1]
        DisplayIcon = $exe
        InstallLocation = $root
        UninstallString = ('powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "' + $PSCommandPath + '"')
    }
    foreach ($name in $values.Keys) { Set-ItemProperty -LiteralPath $key -Name $name -Value $values[$name] }
    foreach ($name in 'NoModify','NoRepair') { New-ItemProperty -Path $key -Name $name -PropertyType DWord -Value 1 -Force | Out-Null }
    exit
}
Add-Type -AssemblyName System.Windows.Forms
if ((Get-ItemProperty -LiteralPath $key).InstallLocation -ne $root) { throw 'Installation mismatch' }
if ([Windows.Forms.MessageBox]::Show("确定卸载 Windive？将自动退出空闲客户端并移除程序和运行环境，保留设置、自定义技能和历史记录。$([Environment]::NewLine)$root", 'Windive', 'YesNo', 'Question', 'Button2') -ne 'Yes') { exit }
function Assert-LocalPath([string]$path) {
    $current = [IO.Path]::GetFullPath($path)
    if (!$current.StartsWith(($root + '\'), [StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid path' }
    while ($current -ne $root) {
        if ((Test-Path -LiteralPath $current) -and ((Get-Item -Force -LiteralPath $current).Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Linked path' }
        $current = Split-Path -Parent $current
    }
}
$work = Join-Path $root '.miniskydive-install'
$locked = $false
$lease = $null
try {
    $lease = [IO.File]::Open((Join-Path $root '.windive-maintenance.lock'), [IO.FileMode]::OpenOrCreate,
        [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    if ((Test-Path -LiteralPath $work -PathType Container) -and
        !((Get-Item -LiteralPath $work -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -and
        (Get-Item -LiteralPath $work).LastWriteTime -lt (Get-Date).AddMinutes(-10) -and
        !(Get-ChildItem -LiteralPath $work -Force)) { [IO.Directory]::Delete($work) }
    New-Item -ItemType Directory -Path $work | Out-Null
    $locked = $true
    $prepare = Join-Path $PSScriptRoot 'prepare_maintenance.ps1'
    while ($true) {
        try {
            if (Test-Path -LiteralPath $prepare) { & $prepare -InstallRoot $root }
            foreach ($log in 'client.log','brain.log') {
                $path = Join-Path $root "runs\$log"
                if (Test-Path -LiteralPath $path) { [IO.File]::OpenRead($path).Dispose() }
            }
            break
        } catch {
            if ([Windows.Forms.MessageBox]::Show("客户端或后台仍在使用。请等待任务完成，关闭其他会话后重试。$([Environment]::NewLine)$($_.Exception.Message)", 'Windive', 'RetryCancel', 'Warning') -ne 'Retry') { return }
        }
    }
    $files = foreach ($name in (Get-Content -Raw -Encoding UTF8 -LiteralPath $manifest | ConvertFrom-Json)) {
        $path = Join-Path $root $name
        Assert-LocalPath $path
        $path = [IO.Path]::GetFullPath($path)
        if ($path -eq (Join-Path $root 'config.toml')) { continue }
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            [IO.File]::Open($path,'Open','Read','None').Dispose()
            $path
        }
    }
    $venv = Join-Path $root '.venv'
    Assert-LocalPath $venv
    if ((Test-Path -LiteralPath (Join-Path $venv 'pyvenv.cfg')) -and
        (Get-ChildItem -LiteralPath $venv -Filter '.miniskydive_win_ready_v*' -File -Force)) {
        [IO.Directory]::Delete($venv, $true)
    }
    foreach ($file in $files) { if ($file -ne $PSCommandPath) { [IO.File]::Delete($file) } }
    $shell = New-Object -ComObject WScript.Shell
    foreach ($folder in 'Desktop','Programs') {
        $link = Join-Path $shell.SpecialFolders($folder) 'Windive.lnk'
        if ((Test-Path -LiteralPath $link) -and $shell.CreateShortcut($link).TargetPath -eq $exe) { [IO.File]::Delete($link) }
    }
    Remove-Item -LiteralPath $key
    [IO.File]::Delete($manifest)
    [IO.File]::Delete($PSCommandPath)
    [Windows.Forms.MessageBox]::Show("卸载完成。已保留用户设置和历史记录。", 'Windive') | Out-Null
} catch {
    [Windows.Forms.MessageBox]::Show("未能完成卸载。请检查是否有其他安装或程序正在占用文件。$([Environment]::NewLine)$($_.Exception.Message)", 'Windive')
    exit 1
} finally {
    if ($lease) { $lease.Dispose() }
    if ($locked) { [IO.Directory]::Delete($work) }
}
