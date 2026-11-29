@echo off
rem What the "Coral Reborn" tasks run (tools\install_boot_task.cmd installs them): at every sign-in, and again each time
rem Windows configures or starts a device. The boot tool, with its administrator step (--elevated: no prompt, the tasks have
rem the highest privileges). When the Coral is already up it says so and leaves at once; when no Coral is in its bootloader is
rem to be seen (another device's event, or a stick plugged an instant ago) it is tried again twice, 3 s apart.
rem Everything it says goes to boot_task.log, next to the repository.
cd /d "%~dp0.."
echo. >> boot_task.log
echo %date% %time% >> boot_task.log
for /L %%i in (1,1,3) do (
  .venv\Scripts\python.exe boot_coral.py --elevated >> boot_task.log 2>&1
  if not errorlevel 1 goto :eof
  if errorlevel 2 goto :eof
  ping -n 4 127.0.0.1 >nul
)
