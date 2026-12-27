# Shared by Setup (from the verified staging tree) and Windows Apps uninstall.
param([Parameter(Mandatory)][string]$InstallRoot)
$ErrorActionPreference = 'Stop'
function Test-LogBusy([string]$name) {
    $path = Join-Path $InstallRoot "runs\$name.log"
    if (!(Test-Path -LiteralPath $path)) { return $false }
    try { [IO.File]::OpenRead($path).Dispose(); return $false }
    catch [IO.IOException] { return $true }
}

function Request-IdleBackendExit {
    # Older versions have no launch ID. Require the exact config path AND
    # ownership of the loopback listener, even on a non-default port.
    $config = [regex]::Escape((Join-Path $InstallRoot 'config.toml'))
    $pattern = '\s-m\s+skydive_agent\.cli\s+serve\s+--config\s+"?' + $config +
               '"?\s+--target\s+windows\s+--live\s+--host\s+127\.0\.0\.1\s+--port\s+(\d+)\s*$'
    $processes = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -OperationTimeoutSec 4
    foreach ($process in $processes) {
        if ($process.CommandLine -notmatch $pattern) { continue }
        $port = [int]$Matches[1]
        $owner = Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort $port -State Listen -ErrorAction SilentlyContinue
        if (!$owner -or $owner.OwningProcess -ne $process.ProcessId) { continue }
        $request = [Net.HttpWebRequest]::Create("http://127.0.0.1:$port/v1/shutdown")
        $request.Proxy = $null
        $request.AllowAutoRedirect = $false
        $request.Timeout = 2500
        $request.Method = 'POST'
        $request.ContentType = 'application/json'
        $body = [Text.Encoding]::UTF8.GetBytes('{}')
        $request.ContentLength = $body.Length
        $stream = $request.GetRequestStream()
        try { $stream.Write($body, 0, $body.Length) } finally { $stream.Dispose() }
        # A 409 protects other sessions. Never force or kill a Python process.
        $request.GetResponse().Dispose()
    }
}

if (Test-LogBusy 'client') {
    # DeleteOnClose also clears the signal if Setup is interrupted.
    $signal = Join-Path $InstallRoot 'runs\.maintenance'
    $handle = [IO.FileStream]::new($signal, 'OpenOrCreate', 'Write', 'None', 1, 'DeleteOnClose')
    try {
        for ($i=0; $i -lt 40 -and (Test-LogBusy 'client'); $i++) { Start-Sleep -Milliseconds 250 }
        if (Test-LogBusy 'client') { throw 'Client busy' }
    } finally { $handle.Dispose() }
}
for ($i=0; $i -lt 8 -and (Test-LogBusy 'brain'); $i++) { Start-Sleep -Milliseconds 250 }
if (Test-LogBusy 'brain') {
    Request-IdleBackendExit
    for ($i=0; $i -lt 32 -and (Test-LogBusy 'brain'); $i++) { Start-Sleep -Milliseconds 250 }
    if (Test-LogBusy 'brain') { throw 'Backend busy' }
}
