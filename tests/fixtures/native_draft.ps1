param([string]$Title, [string]$Field, [string]$Folder, [switch]$PointProbe, [switch]$Passive)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
if ($PointProbe -or $Passive) {
    Add-Type -ReferencedAssemblies System.Windows.Forms,System.ComponentModel.Primitives -TypeDefinition '
        public sealed class PointProbeForm : System.Windows.Forms.Form {
            protected override bool ShowWithoutActivation { get { return true; } }
        }'
    $form = New-Object PointProbeForm
    $form.ShowInTaskbar = $false
    $form.StartPosition = 'Manual'
    $form.Left = 32
    $form.Top = 64
    $form.TopMost = [bool]$PointProbe
} else {
    $form = New-Object Windows.Forms.Form
}
$form.Text = $Title
$form.Width = if ($PointProbe) { 240 } else { 440 }
$form.Height = if ($PointProbe) { 160 } else { 240 }
$box = New-Object Windows.Forms.TextBox
$box.Multiline = $true
$box.Dock = 'Fill'
$box.AccessibleName = $Field
$box.Text = [IO.File]::ReadAllText((Join-Path $Folder 'initial.txt'))
$form.Controls.Add($box)
$timer = New-Object Windows.Forms.Timer
$timer.Interval = 50
$deadline = [DateTime]::UtcNow.AddSeconds(18)
$timer.add_Tick({
    if ([DateTime]::UtcNow -gt $deadline -or (Test-Path (Join-Path $Folder 'finish'))) {
        $timer.Stop()
        $form.Close()
    } elseif (!$script:replacement -and (Test-Path (Join-Path $Folder 'replace'))) {
        $script:replacement = New-Object Windows.Forms.TextBox
        $script:replacement.Multiline = $true
        $script:replacement.Dock = 'Fill'
        $script:replacement.AccessibleName = $Field
        $script:replacement.Text = $box.Text
        $form.Controls.Add($script:replacement)
        $script:replacement.BringToFront()
        $box.Visible = $false
        $script:replacement.SelectAll()
        [IO.File]::WriteAllText((Join-Path $Folder 'replaced'), [string]$script:replacement.Handle.ToInt64())
    } elseif (!$script:changed -and (Test-Path (Join-Path $Folder 'change'))) {
        $script:changed = $true
        $box.Text = 'manual edit'
        [IO.File]::WriteAllText((Join-Path $Folder 'changed'), '1')
    }
})
$box.add_TextChanged({ [IO.File]::AppendAllText((Join-Path $Folder 'changes'), '1') })
$form.add_Shown({
    if (!$PointProbe -and !$Passive) { $box.Focus() | Out-Null }
    $box.SelectAll()
    $timer.Start()
    [IO.File]::WriteAllText((Join-Path $Folder 'field'), [string]$box.Handle.ToInt64())
    [IO.File]::WriteAllText((Join-Path $Folder 'ready'), [string]$form.Handle.ToInt64())
})
$form.add_FormClosed({ [IO.File]::WriteAllText((Join-Path $Folder 'result.txt'), $box.Text) })
try { [Windows.Forms.Application]::Run($form) }
finally { $timer.Dispose(); $form.Dispose() }
