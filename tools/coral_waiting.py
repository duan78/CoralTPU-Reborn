# Does a Coral USB Accelerator sit in its bootloader, waiting to be booted? Exit code 0 when one does, 1 when none does:
# nothing is printed, no device is opened.
# For the "Coral Reborn" scheduled tasks (tools\boot_task.cmd), which run once a minute: plugging the stick in writes nothing in
# any Windows log (29 November 2026: Kernel-PnP's Configuration log records a device's setup only, its Device Management log the
# removal only), so no event can trigger the boot tool; the task asks this question first, and runs the tool only then.
#   .venv\Scripts\python tools\coral_waiting.py && echo a Coral waits
import sys
from coral import usbwin as W
from coral.dfu import DFU_VID, DFU_PID

if __name__ == "__main__": sys.exit(0 if W.instances(DFU_VID, DFU_PID) else 1)
