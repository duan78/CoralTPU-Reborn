@echo off
rem What the "Coral Reborn" tasks run (tools\install_boot_task.cmd installs them): at every sign-in, and again each time a
rem device is plugged in. The boot tool, with its administrator step (--elevated: no prompt, the tasks have the highest
rem privileges). When there is no Coral in its bootloader it says so and leaves. Its output goes to boot_task.log.
cd /d "%~dp0.."
echo. >> boot_task.log
echo %date% %time% >> boot_task.log
.venv\Scripts\python.exe boot_coral.py --elevated >> boot_task.log 2>&1
