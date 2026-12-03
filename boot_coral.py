# boot the Coral USB Accelerator on Windows:
#   1. the bootloader is put back in its idle state (a failed attempt leaves it in an error state or in the middle of a download)
#   2. the firmware is uploaded in DFU blocks and read back (coral.dfu's protocol, the driver on WinUSB)
#   3. the port is restarted, the only thing that makes the firmware (it lives in RAM) start:
#        - first the hub's IOCTL_USB_HUB_CYCLE_PORT, the operation an administrator's `pnputil /restart-device` does. On some
#          computers (seen on a Windows 11 build 26300, AMD root hub) the hub refuses it from a normal program,
#        - else, with --elevated, pnputil /restart-device through a UAC prompt.
#   .venv\Scripts\python boot_coral.py                      upload, try the port cycle
#   .venv\Scripts\python boot_coral.py --elevated           upload, and the UAC prompt if the cycle is refused
#   .venv\Scripts\python boot_coral.py --cycle --elevated   no upload (the firmware is in place), the UAC prompt
import contextlib, ctypes, os, pathlib, sys, tempfile, time, uuid
from ctypes import wintypes as wt
_TC = str(pathlib.Path(__file__).resolve().parent / "tinycoral")
if _TC not in sys.path: sys.path.insert(0, _TC)
from coral import usbwin as W
from coral.dfu import DFU_VID, DFU_PID, APP_VID, APP_PID, FW_PATH, parse_dfu_config

@contextlib.contextmanager
def boot_lock(timeout:float=120.0):
  """cross-process mutex shared with any other Coral DFU flasher on this PC (coral_boot.lock): prevents racing on DFU/port reset"""
  if os.name != "nt": yield; return
  import msvcrt
  path = os.path.join(tempfile.gettempdir(), "coral_boot.lock")
  f = open(path, "a+")
  st, locked = time.perf_counter(), False
  try:
    while True:
      try:
        f.seek(1 << 30); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1); locked = True; break
      except OSError:
        if time.perf_counter() - st > timeout: raise TimeoutError(f"another Coral boot holds {path}") from None
        time.sleep(0.5)
    yield
  finally:
    if locked:
      try: f.seek(1 << 30); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
      except OSError: pass
    try: f.close()
    except OSError: pass

DFU_DETACH, DFU_DNLOAD, DFU_UPLOAD, DFU_GETSTATUS, DFU_CLRSTATUS, DFU_GETSTATE, DFU_ABORT = range(7)
STATES = {0: "appIDLE", 1: "appDETACH", 2: "dfuIDLE", 3: "dfuDNLOAD_SYNC", 4: "dfuDNBUSY", 5: "dfuDNLOAD_IDLE", 6: "dfuMANIFEST_SYNC",
          7: "dfuMANIFEST", 8: "dfuMANIFEST_WAIT_RESET", 9: "dfuUPLOAD_IDLE", 10: "dfuERROR"}
HUB_CLASS = W.GUID.from_buffer_copy(uuid.UUID("f18a0e88-c30c-11d0-8815-00a0c906bed8").bytes_le)
IOCTL_USB_HUB_CYCLE_PORT = 0x220444   # CTL_CODE(FILE_DEVICE_USB, USB_HUB_CYCLE_PORT = 273, METHOD_BUFFERED, FILE_ANY_ACCESS)

class _DEVPROPKEY(ctypes.Structure):
  _fields_ = [("fmtid", W.GUID), ("pid", wt.ULONG)]
DEVPKEY_Device_Address = _DEVPROPKEY(W.GUID.from_buffer_copy(uuid.UUID("a45c254e-df1c-4efd-8020-67d146a850e0").bytes_le), 30)

_DeviceIoControl = W.bind(W.k32, "DeviceIoControl", wt.BOOL, wt.HANDLE, wt.DWORD, wt.LPVOID, wt.DWORD, wt.LPVOID, wt.DWORD,
                          ctypes.POINTER(wt.DWORD), wt.LPVOID)
_Locate = W.bind(W.cfgmgr, "CM_Locate_DevNodeW", wt.DWORD, ctypes.POINTER(wt.DWORD), wt.LPWSTR, wt.ULONG)
_Parent = W.bind(W.cfgmgr, "CM_Get_Parent", wt.DWORD, ctypes.POINTER(wt.DWORD), wt.DWORD, wt.ULONG)
_DeviceID = W.bind(W.cfgmgr, "CM_Get_Device_IDW", wt.DWORD, wt.DWORD, wt.LPWSTR, wt.ULONG, wt.ULONG)
_DevNodeProp = W.bind(W.cfgmgr, "CM_Get_DevNode_PropertyW", wt.DWORD, wt.DWORD, ctypes.POINTER(_DEVPROPKEY),
                      ctypes.POINTER(wt.ULONG), ctypes.c_void_p, ctypes.POINTER(wt.ULONG), wt.ULONG)

def status(dev, iface:int) -> tuple[int, int]: return (lambda s: (s[0], s[4]))(dev.ctrl_in(0xA1, DFU_GETSTATUS, 0, iface, 6))

def to_idle(dev, iface:int):
  code, state = status(dev, iface)
  for _ in range(6):
    if state == 2: return code
    if state == 10: dev.ctrl_out(0x21, DFU_CLRSTATUS, 0, iface)       # dfuERROR: the error is cleared first
    elif state == 0: dev.ctrl_out(0x21, DFU_DETACH, 0, iface)         # appIDLE: the device has to enter dfuIDLE
    else:
      try: dev.ctrl_out(0x21, DFU_ABORT, 0, iface)
      except RuntimeError: dev.ctrl_out(0x21, DFU_CLRSTATUS, 0, iface)
    code, state = status(dev, iface)
  raise RuntimeError(f"the bootloader stays in {STATES.get(state, state)}")

def upload(dev, iface:int, xfer:int, fw:bytes) -> float:
  st = time.perf_counter()
  for blk, off in enumerate(list(range(0, len(fw), xfer)) + [len(fw)]):
    try: dev.ctrl_out(0x21, DFU_DNLOAD, blk & 0xFFFF, iface, fw[off:off + xfer])
    except RuntimeError as e: raise RuntimeError(f"block {blk} of {len(range(0, len(fw), xfer)) + 1}: {e}") from None
    s = dev.ctrl_in(0xA1, DFU_GETSTATUS, 0, iface, 6)
    want = 5 if off < len(fw) else 2                                      # dfuDNLOAD_IDLE, then dfuIDLE after the empty block
    assert s[0] == 0 and s[4] == want, f"block {blk}: status {s.hex()}"
  return time.perf_counter() - st

def readback(dev, iface:int, xfer:int, fw:bytes) -> bool:
  up, blk = bytearray(), 0
  while len(chunk := dev.ctrl_in(0xA1, DFU_UPLOAD, blk & 0xFFFF, iface, xfer)) == xfer: up += chunk; blk += 1
  up += chunk
  to_idle(dev, iface)                                                     # the readback leaves dfuUPLOAD_IDLE
  return bytes(up[:len(fw)]) == fw

def hub_of(instance:str) -> tuple[str, str, int]:
  """(instance id, interface path, one based port number) of the hub a usb device is plugged in"""
  devinst, parent = wt.DWORD(0), wt.DWORD(0)
  if _Locate(ctypes.byref(devinst), instance, 0) != 0 or _Parent(ctypes.byref(parent), devinst, 0) != 0:
    raise RuntimeError(f"no parent hub for {instance}")
  buf = ctypes.create_unicode_buffer(1024)
  if _DeviceID(parent, buf, 1024, 0) != 0: raise RuntimeError("cannot name the parent hub")
  hub = buf.value.upper()
  path = next((p for owner, p in W.interface_paths(HUB_CLASS) if owner == hub), None)
  if path is None: raise RuntimeError(f"hub {hub} has no interface")
  ptype, addr, sz = wt.ULONG(0), wt.ULONG(0), wt.ULONG(ctypes.sizeof(wt.ULONG))
  if _DevNodeProp(devinst, ctypes.byref(DEVPKEY_Device_Address), ctypes.byref(ptype), ctypes.byref(addr), ctypes.byref(sz), 0) == 0 and addr.value > 0:
    port = int(addr.value)
  else:
    port = int(instance.rsplit("&", 1)[1])
  return hub, path, port

def cycle_port(instance:str) -> str:
  """IOCTL_USB_HUB_CYCLE_PORT on the port the device is on: '' or why it could not be done"""
  hub, path, port = hub_of(instance)
  handle = W._CreateFileW(path, 0xC0000000, 3, None, 3, 0, None)
  if handle in (None, W.INVALID):
    handle = W._CreateFileW(path, 0x80000000, 3, None, 3, 0, None)   # read only is enough: FILE_ANY_ACCESS request
  if handle in (None, W.INVALID): return f"the hub {hub} cannot be opened: {W.message(ctypes.get_last_error())}"
  try:
    params, moved = (wt.ULONG * 2)(port, 0), wt.DWORD(0)
    ok = _DeviceIoControl(handle, IOCTL_USB_HUB_CYCLE_PORT, params, 8, params, 8, ctypes.byref(moved), None)
    if not ok: return f"the hub {hub} refused: {W.message(ctypes.get_last_error())}"
    if params[1] != 0: return f"the hub {hub} answered status {params[1]} on port {port}"
    return ""
  finally: W._CloseHandle(handle)

def restart_elevated(instance:str) -> int:
  """pnputil /restart-device on the bootloader, through a UAC prompt the person at the keyboard has to accept.
  0 when the command ran, 1 when the prompt was refused or closed, 2 when it could not be started"""
  shell = ctypes.WinDLL("shell32")
  fn = W.bind(shell, "ShellExecuteW", ctypes.c_ssize_t, wt.HWND, wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, ctypes.c_int)
  pnputil = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "pnputil.exe")
  h = fn(None, "runas", pnputil, f'/restart-device "{instance}"', None, 0)
  if h <= 32: return 2 if h == 0 else 1   # SE_ERR_ACCESSDENIED (5) is a refused prompt
  return 0

if __name__ == "__main__":
  with boot_lock():
    if W.find(APP_VID, APP_PID):
      print("the stick already runs its firmware (application mode)"); sys.exit(0)
    found = W.instances(DFU_VID, DFU_PID)
    if not found: print("no Coral in bootloader mode: plug it in"); sys.exit(1)
    instance = found[0]
    if "--cycle" in sys.argv[1:]:
      print(f"firmware left as it is in {instance}"); what = ""
    else:
      dev = W.USBDevice(DFU_VID, DFU_PID)
      try:
        iface, xfer = parse_dfu_config(dev.ctrl_in(0x80, 6, 0x0200, 0, 512))
        dev.claim(iface)
        code, state = status(dev, iface)
        print(f"bootloader state: {STATES.get(state, state)} (status {code})")
        fw = FW_PATH.read_bytes()
        for attempt in range(1, 4):
          # a bootloader just plugged in stalled a block on the first attempt once (2026-11-28): back to idle and again worked
          try:
            to_idle(dev, iface)
            t = upload(dev, iface, xfer, fw)
            same = readback(dev, iface, xfer, fw)
            break
          except (RuntimeError, AssertionError) as e:
            print(f"upload, attempt {attempt}: {e}")
            if attempt == 3: sys.exit(1)
            time.sleep(0.2)
        code, state = status(dev, iface)
      finally:
        dev.close()
      print(f"firmware: {len(fw)} bytes in {len(range(0, len(fw), xfer)) + 1} blocks of {xfer} in {t:.2f}s, readback "
            f"{'identical' if same else 'DIFFERENT'}, bootloader now {STATES.get(state, state)}")
      if not same: sys.exit(1)
    try: what = cycle_port(instance)                      # the hub is not always found: the administrator's way must stay reachable
    except Exception as e: what = f"the port cannot be cycled from a normal program on this computer: {e}"
    if what:
      print(what)
      if "--elevated" not in sys.argv[1:]:
        print("run this again with --elevated (a UAC prompt: pnputil /restart-device), or as administrator: "
              f'pnputil /restart-device "{instance}"')
        sys.exit(2)
      if restart_elevated(instance) != 0:
        print("the administrator prompt was refused or closed: the firmware stays in place, run this again with --cycle --elevated")
        sys.exit(4)
    print("port restarted: waiting for the firmware to start ...")
    try: t = W.wait_for(APP_VID, APP_PID, 180.0 if "--elevated" in sys.argv[1:] else 15.0)   # a UAC prompt is answered at its own pace
    except TimeoutError:
      print("the stick did not come back in application mode: replug it and run this again"); sys.exit(3)
    print(f"the Coral runs its firmware: application mode after {t:.2f}s")
