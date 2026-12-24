$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\pythonw.exe'
$launcher = Join-Path $root 'scripts\serve_original_persistent.py'
$taskName = '2627RS Original UI'
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

if (!(Test-Path -LiteralPath $python)) { throw "Python environment missing: $python" }
if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
    throw "Task already exists. Use Start-ScheduledTask -TaskName '$taskName'."
}
if (Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort 8502 -State Listen -ErrorAction SilentlyContinue) {
    throw 'Port 8502 is already in use. Stop the existing UI server before installing.'
}

$action = New-ScheduledTaskAction -Execute $python -Argument ('"{0}"' -f $launcher) -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings `
    -Description 'Runs the local 2627RS UI at sign-in and restarts it after failure.' | Out-Null
Start-ScheduledTask -TaskName $taskName
Write-Output "Installed and started $taskName."
