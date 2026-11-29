# Two scheduled tasks that boot the Coral by itself, without a prompt: "boot at sign-in" at every sign-in, "boot when
# plugged" each time Windows configures or starts a device (tools\boot_on_plug.xml). They run tools\boot_task.cmd with the
# highest privileges, so installing them asks for the administrator's agreement once (User Account Control).
#   tools\install_boot_task.cmd            install (or install again: the tasks are replaced)
#   tools\install_boot_task.cmd --remove   remove them
# What was run is in boot_task.log, next to the repository. Tried on 29 November 2026 at ordinary privileges: Task Scheduler
# ran boot_task.cmd on demand (return code 0, the log written), the event query gives the stick's own events, and the
# console opens no window; what waits for an install with the agreement is the event-triggered task (its XML is refused
# without it), the highest privileges and the boot by itself after a replug.
param([switch]$Remove)
$ErrorActionPreference = 'Stop'
$task = Join-Path $PSScriptRoot 'boot_task.cmd'
$conhost = Join-Path $env:SystemRoot 'System32\conhost.exe'          # --headless: a console with no window
$dossier, $nom1, $nom2 = 'Coral Reborn', 'boot at sign-in', 'boot when plugged'
$principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
  $again = "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`"" + $(if ($Remove) { ' -Remove' } else { '' })
  Start-Process powershell -Verb RunAs -Wait -ArgumentList $again          # the prompt
  exit
}
try {
  if ($Remove) {
    foreach ($nom in $nom1, $nom2) {
      if (Get-ScheduledTask -TaskPath "\$dossier\" -TaskName $nom -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskPath "\$dossier\" -TaskName $nom -Confirm:$false; Write-Host "removed: $nom"
      } else { Write-Host "not installed: $nom" }
    }
  } else {
    $action = New-ScheduledTaskAction -Execute $conhost -Argument "--headless `"$task`""
    $qui = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Highest
    # a task may be triggered again while an earlier run is not over: that one goes on, the new one is dropped; 5 minutes at most
    $regles = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
    $t = New-ScheduledTask -Action $action -Trigger (New-ScheduledTaskTrigger -AtLogOn) -Principal $qui -Settings $regles
    Register-ScheduledTask -TaskPath "\$dossier\" -TaskName $nom1 -InputObject $t -Force | Out-Null; Write-Host "installed: $nom1"
    # the event trigger comes from the XML: UTF-16 with its mark, the declaration saying so (schtasks refuses another encoding)
    $xml = Join-Path $env:TEMP 'coral_boot_on_plug.xml'
    $texte = (Get-Content -Raw -Encoding UTF8 (Join-Path $PSScriptRoot 'boot_on_plug.xml')).Replace('{{CONHOST}}', $conhost).Replace('{{TASK}}', $task)
    [IO.File]::WriteAllText($xml, $texte, [Text.Encoding]::Unicode)
    $out = cmd /c "schtasks /Create /F /TN `"$dossier\$nom2`" /XML `"$xml`" 2>&1" | Out-String
    Write-Host $out
    if ($LASTEXITCODE -ne 0) { throw "the event-triggered task could not be installed ($LASTEXITCODE)" }
    Write-Host "installed: $nom2"
  }
} catch { Write-Host $_.Exception.Message -ForegroundColor Red }
Write-Host ''
Write-Host 'What the tasks ran is in boot_task.log, next to the repository.'
Read-Host 'Done. Press Enter to close'
