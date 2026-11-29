# Two scheduled tasks that boot the Coral by itself, without a prompt: "boot at sign-in" at every sign-in, "boot when
# plugged" each time Windows configures a device (tools\boot_on_plug.xml). They run tools\boot_task.cmd with the highest
# privileges, so installing them asks for the administrator's agreement once (User Account Control).
#   tools\install_boot_task.cmd            install (or install again: the tasks are replaced)
#   tools\install_boot_task.cmd --remove   remove them
# What was run is in boot_task.log, next to the repository. Written on 29 November 2026 from the documentation of Task
# Scheduler: not tried on a stick yet (it takes an administrator's agreement to install).
param([switch]$Remove)
$ErrorActionPreference = 'Stop'
$task = Join-Path $PSScriptRoot 'boot_task.cmd'
$principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
  $again = "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`"" + $(if ($Remove) { ' -Remove' } else { '' })
  Start-Process powershell -Verb RunAs -Wait -ArgumentList $again          # the prompt
  exit
}
if ($Remove) {
  schtasks /Delete /F /TN 'Coral Reborn\boot at sign-in'
  schtasks /Delete /F /TN 'Coral Reborn\boot when plugged'
  exit
}
schtasks /Create /F /RL HIGHEST /SC ONLOGON /TN 'Coral Reborn\boot at sign-in' /TR "`"$task`""
$xml = Join-Path $env:TEMP 'coral_boot_on_plug.xml'
[IO.File]::WriteAllText($xml, (Get-Content -Raw (Join-Path $PSScriptRoot 'boot_on_plug.xml')).Replace('{{TASK}}', $task))
schtasks /Create /F /TN 'Coral Reborn\boot when plugged' /XML $xml
