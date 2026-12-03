# Two scheduled tasks that boot the Coral by itself, without a prompt: "boot at sign-in" at every sign-in, and "boot when plugged"
# once a minute. They run tools\boot_task.cmd with the highest privileges, so installing them asks for the administrator's
# agreement once (User Account Control).
# Why once a minute rather than on the plug: plugging the stick in writes nothing in any Windows log (29 November 2026: Kernel-PnP's
# Configuration log records a device's setup only, its Device Management log the removal only; an event-triggered task installed
# that afternoon never ran on two replugs), so no event can wake the boot tool. The minute task first asks tools\coral_waiting.py
# whether a Coral sits in its bootloader (a fifth of a second, silent, nothing written when there is none) and runs the boot tool
# only then.
#   tools\install_boot_task.cmd            install (or install again: the tasks are replaced)
#   tools\install_boot_task.cmd --remove   remove them
# What was run is in boot_task.log, next to the repository.
# SECURITY: the tasks run with the highest privileges, and what they run (tools\boot_task.cmd, tools\coral_waiting.py,
# boot_coral.py, .venv\Scripts\python.exe) is writable without an administrator's rights: any program running as this user can
# make them run something else as an administrator within a minute. Keep that in mind on a machine other people's programs run on;
# --remove takes the tasks away.
param([switch]$Remove, [string]$TargetUser = '', [switch]$NonInteractive, [Parameter(ValueFromRemainingArguments = $true)]$Rest)
$ErrorActionPreference = 'Stop'
if ($Rest -contains '--remove') { $Remove = $true }          # the documented spelling, given through install_boot_task.cmd
if (-not $TargetUser) { $TargetUser = [Security.Principal.WindowsIdentity]::GetCurrent().Name }
$task = Join-Path $PSScriptRoot 'boot_task.cmd'
$conhost = Join-Path $env:SystemRoot 'System32\conhost.exe'          # --headless: a console with no window
$cmdexe = Join-Path $env:SystemRoot 'System32\cmd.exe'               # /d disables HKCU AutoRun under elevated execution
$dossier, $nom1, $nom2 = 'Coral Reborn', 'boot at sign-in', 'boot when plugged'
$principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
  $again = "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -TargetUser `"$TargetUser`"" + $(if ($Remove) { ' -Remove' } else { '' }) + $(if ($NonInteractive) { ' -NonInteractive' } else { '' })
  Start-Process powershell -Verb RunAs -Wait -ArgumentList $again          # the prompt
  exit
}
$failed = $false
try {
  if ($Remove) {
    foreach ($nom in $nom1, $nom2) {
      if (Get-ScheduledTask -TaskPath "\$dossier\" -TaskName $nom -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskPath "\$dossier\" -TaskName $nom -Confirm:$false; Write-Host "removed: $nom"
      } else { Write-Host "not installed: $nom" }
    }
  } else {
    $action = New-ScheduledTaskAction -Execute $conhost -Argument "--headless `"$cmdexe`" /d /c `"`"$task`"`""
    $qui = New-ScheduledTaskPrincipal -UserId $TargetUser -LogonType Interactive -RunLevel Highest
    # a task may be triggered again while an earlier run is not over: that one goes on, the new one is dropped; 5 minutes at most
    $regles = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
    $t = New-ScheduledTask -Action $action -Trigger (New-ScheduledTaskTrigger -AtLogOn) -Principal $qui -Settings $regles
    Register-ScheduledTask -TaskPath "\$dossier\" -TaskName $nom1 -InputObject $t -Force | Out-Null; Write-Host "installed: $nom1"
    # every minute, for good: no repetition duration given means no end (a duration of [TimeSpan]::MaxValue is refused as out of range)
    $menute = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 1)
    $t = New-ScheduledTask -Action $action -Trigger $menute -Principal $qui -Settings $regles
    Register-ScheduledTask -TaskPath "\$dossier\" -TaskName $nom2 -InputObject $t -Force | Out-Null; Write-Host "installed: $nom2"
  }
} catch {
  $failed = $true
  Write-Host $_.Exception.Message -ForegroundColor Red
}
Write-Host ''
Write-Host 'What the tasks ran is in boot_task.log, next to the repository.'
if (-not $NonInteractive -and [Environment]::UserInteractive) { Read-Host 'Done. Press Enter to close' }
if ($failed) { exit 1 }
