@echo off
rem Two scheduled tasks that boot the Coral by itself: at every sign-in, and each time it is plugged in. No prompt then:
rem installing asks for the administrator's agreement once.   tools\install_boot_task.cmd --remove  removes them.
if /i "%~1"=="--remove" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_boot_task.ps1" -Remove
) else if /i "%~1"=="-remove" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_boot_task.ps1" -Remove
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_boot_task.ps1" %*
)
