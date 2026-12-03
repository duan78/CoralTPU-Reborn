@echo off
rem What the "Coral Reborn" tasks run (tools\install_boot_task.cmd installs them): at every sign-in, and once a minute. Plugging
rem the stick in writes nothing in any Windows log (29 November 2026: Kernel-PnP's Configuration log records a device's setup only,
rem its Device Management log the removal only), so no event can wake the boot tool: the task first asks whether a Coral sits in
rem its bootloader (tools\coral_waiting.py: a fifth of a second, silent, nothing written when there is none), and only then runs
rem the boot tool with its administrator step (--elevated: no prompt, the tasks have the highest privileges). When the upload
rem fails it is tried again twice, 3 s apart.
rem Everything it says goes to boot_task.log, next to the repository.
cd /d "%~dp0.."
.venv\Scripts\python.exe -I tools\coral_waiting.py || goto :eof
for %%F in (boot_task.log) do if %%~zF GTR 1048576 move /y boot_task.log boot_task.log.old >nul 2>&1
echo. >> boot_task.log
echo %date% %time% >> boot_task.log
for /L %%i in (1,1,3) do (
  .venv\Scripts\python.exe -I boot_coral.py --elevated >> boot_task.log 2>&1
  if not errorlevel 1 goto :eof
  if errorlevel 2 goto :eof
  "%SystemRoot%\System32\ping.exe" -n 4 127.0.0.1 >nul
)
