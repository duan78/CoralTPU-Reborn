# windows: the same usb driver on WinUSB, the in-box driver: no libusb, no dll to find. Control and bulk transfers are overlapped
# i/o; AsyncBatch queues every bulk IN before any OUT starts, as the libusb path does (coral/usbdev.py)
import ctypes, os, time, uuid
from ctypes import wintypes as wt
from coral.debug import DEBUG

k32, setupapi, winusb, cfgmgr = (ctypes.WinDLL(n, use_last_error=True) for n in ("kernel32", "setupapi", "winusb", "cfgmgr32"))
def bind(dll, name, restype, *argtypes):
  fn = getattr(dll, name)
  fn.restype, fn.argtypes = restype, list(argtypes)
  return fn

class GUID(ctypes.Structure):
  _fields_ = [("Data1", wt.DWORD), ("Data2", wt.WORD), ("Data3", wt.WORD), ("Data4", ctypes.c_ubyte * 8)]
class SP_DEVICE_INTERFACE_DATA(ctypes.Structure):
  _fields_ = [("cbSize", wt.DWORD), ("InterfaceClassGuid", GUID), ("Flags", wt.DWORD), ("Reserved", ctypes.c_size_t)]
class SP_DEVINFO_DATA(ctypes.Structure):
  _fields_ = [("cbSize", wt.DWORD), ("ClassGuid", GUID), ("DevInst", wt.DWORD), ("Reserved", ctypes.c_size_t)]
class WINUSB_SETUP_PACKET(ctypes.Structure):
  _fields_ = [("RequestType", ctypes.c_ubyte), ("Request", ctypes.c_ubyte), ("Value", wt.WORD), ("Index", wt.WORD), ("Length", wt.WORD)]
class OVERLAPPED(ctypes.Structure):
  _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t), ("Offset", wt.DWORD), ("OffsetHigh", wt.DWORD), ("hEvent", wt.HANDLE)]

INVALID = ctypes.c_void_p(-1).value
ERROR_IO_PENDING, STATUS_PENDING, WAIT_OBJECT_0, WAIT_TIMEOUT, WAIT_FAILED, INFINITE = 997, 0x103, 0, 258, 0xFFFFFFFF, 0xFFFFFFFF
CR_BUFFER_SMALL = 26
LIST_PRESENT = 0x100
SPIN_US = int(os.getenv("CORAL_SPIN", "200"))   # microseconds to wait for the stick by polling before sleeping on an event; 0: sleep at once
DIGCF_PRESENT, DIGCF_DEVICEINTERFACE = 0x02, 0x10
SPEED = {0: 1, 1: 2, 2: 3, 3: 4}   # winusb's device speed -> libusb's numbering (1 low .. 4 super), which our callers print
ERRORS = {995: "aborted", 121: "timed out", 31: "device not functioning", 2: "no such device", 6: "invalid handle", 1167: "device disconnected",
          5: "access denied", 32: "in use by another process", 170: "in use by another process", 87: "invalid parameter"}
def message(err:int) -> str: return ERRORS.get(err) or ctypes.FormatError(err).strip()

_CreateFileW = bind(k32, "CreateFileW", wt.HANDLE, wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.HANDLE, wt.DWORD, wt.DWORD, wt.HANDLE)
_CloseHandle = bind(k32, "CloseHandle", wt.BOOL, wt.HANDLE)
_CreateEventW = bind(k32, "CreateEventW", wt.HANDLE, wt.HANDLE, wt.BOOL, wt.BOOL, wt.LPCWSTR)
_ResetEvent = bind(k32, "ResetEvent", wt.BOOL, wt.HANDLE)
_CancelIoEx = bind(k32, "CancelIoEx", wt.BOOL, wt.HANDLE, ctypes.POINTER(OVERLAPPED))
_WaitForSingleObject = bind(k32, "WaitForSingleObject", wt.DWORD, wt.HANDLE, wt.DWORD)
_WaitForMultipleObjects = bind(k32, "WaitForMultipleObjects", wt.DWORD, wt.DWORD, ctypes.POINTER(wt.HANDLE), wt.BOOL, wt.DWORD)
_GetOverlappedResult = bind(k32, "GetOverlappedResult", wt.BOOL, wt.HANDLE, ctypes.POINTER(OVERLAPPED), ctypes.POINTER(wt.DWORD), wt.BOOL)
_GetClassDevs = bind(setupapi, "SetupDiGetClassDevsW", wt.HANDLE, ctypes.POINTER(GUID), wt.LPCWSTR, wt.HWND, wt.DWORD)
_EnumInterfaces = bind(setupapi, "SetupDiEnumDeviceInterfaces", wt.BOOL, wt.HANDLE, wt.HANDLE, ctypes.POINTER(GUID), wt.DWORD,
                       ctypes.POINTER(SP_DEVICE_INTERFACE_DATA))
_InterfaceDetail = bind(setupapi, "SetupDiGetDeviceInterfaceDetailW", wt.BOOL, wt.HANDLE, ctypes.POINTER(SP_DEVICE_INTERFACE_DATA), wt.LPWSTR,
                        wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.POINTER(SP_DEVINFO_DATA))
_InstanceId = bind(setupapi, "SetupDiGetDeviceInstanceIdW", wt.BOOL, wt.HANDLE, ctypes.POINTER(SP_DEVINFO_DATA), wt.LPWSTR, wt.DWORD,
                   ctypes.POINTER(wt.DWORD))
_DestroyList = bind(setupapi, "SetupDiDestroyDeviceInfoList", wt.BOOL, wt.HANDLE)
_Initialize = bind(winusb, "WinUsb_Initialize", wt.BOOL, wt.HANDLE, ctypes.POINTER(wt.HANDLE))
_Free = bind(winusb, "WinUsb_Free", wt.BOOL, wt.HANDLE)
_Control = bind(winusb, "WinUsb_ControlTransfer", wt.BOOL, wt.HANDLE, WINUSB_SETUP_PACKET, ctypes.c_void_p, wt.ULONG, ctypes.POINTER(wt.ULONG),
                ctypes.POINTER(OVERLAPPED))
_Read = bind(winusb, "WinUsb_ReadPipe", wt.BOOL, wt.HANDLE, ctypes.c_ubyte, ctypes.c_void_p, wt.ULONG, ctypes.POINTER(wt.ULONG),
             ctypes.POINTER(OVERLAPPED))
_Write = bind(winusb, "WinUsb_WritePipe", wt.BOOL, wt.HANDLE, ctypes.c_ubyte, ctypes.c_void_p, wt.ULONG, ctypes.POINTER(wt.ULONG),
              ctypes.POINTER(OVERLAPPED))
_Abort = bind(winusb, "WinUsb_AbortPipe", wt.BOOL, wt.HANDLE, ctypes.c_ubyte)
_DeviceInformation = bind(winusb, "WinUsb_QueryDeviceInformation", wt.BOOL, wt.HANDLE, wt.ULONG, ctypes.POINTER(wt.ULONG), ctypes.c_void_p)
_IDListSize = bind(cfgmgr, "CM_Get_Device_ID_List_SizeW", wt.DWORD, ctypes.POINTER(wt.ULONG), wt.LPCWSTR, wt.ULONG)
_IDList = bind(cfgmgr, "CM_Get_Device_ID_ListW", wt.DWORD, wt.LPCWSTR, wt.LPWSTR, wt.ULONG, wt.ULONG)

# a WinUSB device is listed under its own interface class, or under the usb host class when it has none
CLASSES = [GUID.from_buffer_copy(uuid.UUID(g).bytes_le) for g in ("dee824ef-729b-4a0e-9c14-b7117d33a817", "a5dcbf10-6530-11d2-901f-00c04fb951ed")]

def instances(vid:int, pid:int) -> list[str]:
  """instance ids (USB\\VID_..&PID_..\\..) of the present devices with this vid and pid"""
  buf = None
  for _ in range(3):
    size = wt.ULONG(0)
    if _IDListSize(ctypes.byref(size), None, LIST_PRESENT) != 0 or size.value == 0: return []
    buf = ctypes.create_unicode_buffer(size.value)
    rc = _IDList(None, buf, size.value, LIST_PRESENT)
    if rc == 0: break
    if rc != CR_BUFFER_SMALL: return []
  else: return []
  prefix = f"USB\\VID_{vid:04X}&PID_{pid:04X}"
  return sorted(s.upper() for s in ctypes.string_at(ctypes.addressof(buf), ctypes.sizeof(buf)).decode("utf-16-le").split("\x00")
                if s.upper().startswith(prefix))

def interface_paths(cls:GUID) -> list[tuple[str, str]]:
  """(instance id, path) of every present interface of a device interface class"""
  hdev = _GetClassDevs(ctypes.byref(cls), None, None, DIGCF_PRESENT | DIGCF_DEVICEINTERFACE)
  if hdev in (None, INVALID): raise ctypes.WinError(ctypes.get_last_error())
  found, index = [], 0
  detail_cb = 8 if ctypes.sizeof(ctypes.c_void_p) == 8 else 6
  try:
    while True:
      iface = SP_DEVICE_INTERFACE_DATA()
      iface.cbSize = ctypes.sizeof(iface)
      if not _EnumInterfaces(hdev, None, ctypes.byref(cls), index, ctypes.byref(iface)): break
      info, need = SP_DEVINFO_DATA(), wt.ULONG(0)
      info.cbSize = ctypes.sizeof(info)
      _InterfaceDetail(hdev, ctypes.byref(iface), None, 0, ctypes.byref(need), None)
      if need.value < detail_cb: index += 1; continue
      buf = ctypes.create_unicode_buffer(need.value // 2 + 1)
      ctypes.cast(buf, ctypes.POINTER(wt.DWORD))[0] = detail_cb   # cbSize of SP_DEVICE_INTERFACE_DETAIL_DATA_W
      if _InterfaceDetail(hdev, ctypes.byref(iface), buf, need.value, None, ctypes.byref(info)):
        instance = ctypes.create_unicode_buffer(1024)
        if _InstanceId(hdev, ctypes.byref(info), instance, 1024, None):
          found.append((instance.value.upper(), ctypes.wstring_at(ctypes.addressof(buf) + 4)))
      index += 1
  finally: _DestroyList(hdev)
  return found

def find(vid:int, pid:int) -> bool: return bool(instances(vid, pid))

def wait_for(vid:int, pid:int, timeout:float=10.0) -> float:
  st = time.perf_counter()
  while not find(vid, pid):
    if time.perf_counter() - st > timeout:
      raise TimeoutError(f"usb device {vid:04x}:{pid:04x} did not appear (on Windows the uploaded firmware only starts after a usb port reset, "
                         f"which needs an administrator: pnputil /restart-device on the bootloader's instance)") from None
    time.sleep(0.05)
  if DEBUG >= 1: print(f"{vid:04x}:{pid:04x} appeared after {time.perf_counter()-st:.2f}s")
  return time.perf_counter() - st

class _Xfer:
  """one overlapped request. Its buffer must stay valid until result(), or until the abort that ends it has completed"""
  def __init__(self):
    self.ov = OVERLAPPED()
    self.ov.hEvent = _CreateEventW(None, True, False, None)   # manual reset: stays set until the next start
    if not self.ov.hEvent: raise ctypes.WinError(ctypes.get_last_error())
    self.moved = wt.ULONG(0)
    self.pending, self.error, self.deadline = False, 0, 0.0
  def start(self, issue, timeout:int, deadline:float|None=None):
    """issue(overlapped) -> bool starts the request"""
    _ResetEvent(self.ov.hEvent)
    self.ov.Internal = 0
    self.moved.value, self.pending, self.error = 0, True, 0
    self.deadline = (time.perf_counter() + timeout / 1000) if deadline is None else deadline
    ctypes.set_last_error(0)
    if not issue(ctypes.byref(self.ov)):
      self.error = ctypes.get_last_error()
      self.pending = self.error == ERROR_IO_PENDING
  def done(self) -> bool: return not self.pending or (self.ov.Internal & 0xFFFFFFFF) != STATUS_PENDING
  def result(self, file) -> int:
    """bytes transferred; OSError naming the windows error when the request failed"""
    if self.pending:
      self.pending = False
      ok = _GetOverlappedResult(file, ctypes.byref(self.ov), ctypes.byref(self.moved), True)
      self.error = 0 if ok else ctypes.get_last_error()   # start() left ERROR_IO_PENDING here
    if self.error: raise ctypes.WinError(self.error)
    return self.moved.value
  def close(self):
    h = getattr(self, "ov", None) and self.ov.hEvent
    if h:
      self.ov.hEvent = None
      _CloseHandle(h)
  def __del__(self):
    try: self.close()
    except Exception: pass

class USBDevice:
  def __init__(self, vid:int, pid:int):
    self.instance = self.file = self.winusb = None
    self.eps: list[int]|None = None       # the endpoints the firmware's configuration declares (endpoints())
    found, error = instances(vid, pid), None
    for instance in found:
      for cls in CLASSES:
        for owner, path in interface_paths(cls):
          if owner != instance: continue
          try:
            self.file = _CreateFileW(path, 0xC0000000, 3, None, 3, 0x40000000, None)   # read + write, shared, overlapped
            if self.file in (None, INVALID): raise ctypes.WinError(ctypes.get_last_error())
            self.winusb = wt.HANDLE()
            if not _Initialize(self.file, ctypes.byref(self.winusb)): raise ctypes.WinError(ctypes.get_last_error())
            self.instance = instance
            break
          except OSError as e:
            if self.file not in (None, INVALID): _CloseHandle(self.file)
            self.file, self.winusb, error = None, None, e
        if self.winusb is not None: break
      if self.winusb is not None: break
    if self.winusb is None:
      if not found: raise RuntimeError(f"usb device {vid:04x}:{pid:04x} not found")
      why = message(error.winerror) if error is not None else "no WinUSB interface found"
      raise RuntimeError(f"usb device {vid:04x}:{pid:04x} cannot be opened: {why}")
    self.handle = self.file            # the libusb device handle on the other systems
    self.claimed: set[int] = set()
    self.ctl, self.one = _Xfer(), AsyncBatch(self, 1)

  def speed(self) -> int:
    size, speed = wt.ULONG(1), ctypes.c_ubyte(0)
    if _DeviceInformation(self.winusb, 1, ctypes.byref(size), ctypes.byref(speed)) and speed.value in SPEED: return SPEED[speed.value]
    return 0
  def endpoints(self) -> list[int]:
    """the endpoint addresses of the firmware's configuration (one standard request to the bridge: a single-endpoint firmware
    declares one bulk OUT (0x01), a multi-endpoint one three (0x01 instructions, 0x02 inputs, 0x03 parameters))"""
    if self.eps is None:
      cfg, i, eps = self.ctrl_in(0x80, 6, 0x0200, 0, 1024), 0, []
      while i + 1 < len(cfg) and cfg[i]:
        if cfg[i + 1] == 5: eps.append(cfg[i + 2])
        i += cfg[i]
      self.eps = eps
    return self.eps
  def claim(self, iface:int): self.claimed.add(iface)   # a WinUSB interface is opened, not claimed

  def _cancel(self, x:_Xfer, pipe:int):
    """cancel one pending overlapped request without deadlocking on EP0 (WinUsb_AbortPipe rejects pipe 0)"""
    if not x.pending: return
    ok = _CancelIoEx(self.file, ctypes.byref(x.ov)) if pipe == 0 else (_Abort(self.winusb, pipe) or _CancelIoEx(self.file, ctypes.byref(x.ov)))
    _WaitForSingleObject(x.ov.hEvent, INFINITE if ok else 1000)
    x.pending = False

  def _finish(self, x:_Xfer, what:str, pipe:int) -> int:
    """wait for one request. A timed out or interrupted one is aborted, and the abort is waited for: no buffer is freed under a live request"""
    try:
      if not x.done():
        rc = _WaitForSingleObject(x.ov.hEvent, max(0, round((x.deadline - time.perf_counter()) * 1000)))
        if rc == WAIT_TIMEOUT:
          self._cancel(x, pipe)
          raise RuntimeError(f"{what}: timed out")
        if rc == WAIT_FAILED:
          err = ctypes.get_last_error()
          self._cancel(x, pipe)
          raise RuntimeError(f"{what}: {message(err)}")
    except BaseException:
      self._cancel(x, pipe)
      raise
    try: return x.result(self.file)
    except OSError as e: raise RuntimeError(f"{what}: {message(e.winerror)}") from None

  def _control(self, rtype:int, req:int, val:int, idx:int, buf, n:int, timeout:int) -> int:
    """one control transfer on n bytes of buf; returns how many moved"""
    pkt = WINUSB_SETUP_PACKET(rtype, req, val & 0xFFFF, idx & 0xFFFF, n)
    x = self.ctl
    x.start(lambda ov: _Control(self.winusb, pkt, buf, n, ctypes.byref(x.moved), ov), timeout)
    return self._finish(x, f"control transfer {rtype:02x}:{req}", 0)
  def ctrl_out(self, rtype:int, req:int, val:int, idx:int, data:bytes=b'', timeout:int=1000):
    data = bytes(data)
    buf = (ctypes.c_ubyte * max(len(data), 1))()   # a zero length is a request too (dfu's last block): never a one byte buffer
    if data: ctypes.memmove(buf, data, len(data))
    got = self._control(rtype, req, val, idx, buf, len(data), timeout)
    assert got == len(data), f"ctrl_out short {got}/{len(data)}"
  def ctrl_in(self, rtype:int, req:int, val:int, idx:int, n:int, timeout:int=1000) -> bytes:
    buf = (ctypes.c_ubyte * max(n, 1))()
    return ctypes.string_at(buf, self._control(rtype, req, val, idx, buf, n, timeout))

  def bulk_out(self, ep:int, data:bytes|memoryview, timeout:int=6000): self.one.run([(ep, data)], timeout)
  def bulk_in(self, ep:int, n:int, timeout:int=6000) -> bytes: return self.one.run([(ep, n)], timeout)[0]

  def reset(self):
    # there is no user-mode port reset under WinUSB (libusb's windows backend only resets the pipes): the firmware just uploaded
    # only starts after a real one, an administrator's pnputil /restart-device on this instance, or a replug
    raise RuntimeError(f"the firmware is uploaded but WinUSB cannot reset the usb port to start it: as an administrator run "
                       f"`pnputil /restart-device \"{self.instance}\"`, then start again")
  def close(self):
    if getattr(self, "winusb", None) is not None:
      try: eps = self.endpoints()
      except Exception: eps = [0x01, 0x81, 0x82]   # the firmware no longer answers a descriptor request: the usual three
      for ep in eps: _Abort(self.winusb, ep)
      _Free(self.winusb)
      _CloseHandle(self.file)
      self.file = self.winusb = self.handle = None
    if getattr(self, "one", None) is not None: self.one.close(); self.one = None
    if getattr(self, "ctl", None) is not None: self.ctl.close(); self.ctl = None
  def __del__(self):
    try: self.close()
    except Exception: pass

# *** async transfers: submit first bulk IN per endpoint before any OUT, and let WinUSB complete them concurrently ***
class _Pending:
  """a batch begun with AsyncBatch.begin(): its requests are submitted and go on by themselves; end() waits for them.
  The INs of one pipe drink from a single stream of bytes: the device may cut an output with a short packet and go on behind the
  INs already queued (3 December 2026: EfficientDet-Lite0 on a usb 3 bus, 16288 of 20704 bytes; cancelling the others then wedged
  the stick until a replug). libedgetpu queues one bulk-in at a time and buffers what comes; here every piece is kept in completion
  order, and the stream is cut again by the sizes asked when a short one shifted"""
  __slots__ = ("ops", "timeout", "got", "out", "expected", "inflight", "keep", "recv", "want", "seq", "pipes", "deadline")
  def __init__(self, ops:list[tuple[int, bytes|int]], timeout:int):
    n = len(ops)
    self.ops, self.timeout = ops, timeout
    self.got, self.out, self.expected, self.inflight, self.keep = [0] * n, [None] * n, [0] * n, [], []
    self.recv, self.want, self.seq, self.pipes = {}, {}, {}, {}
    self.deadline = 0.0

class AsyncBatch:
  """reusable set of requests; run([(ep, data_or_len), ...]) -> list of received bytes (None for OUTs). begin() submits a batch and
  returns at once: its requests go on by themselves, with no thread, until end() waits for them (the chunk a language model sends
  ahead of its input: the thread once woken to write it lost 0.19 ms a token on the stick, 5 December 2026)"""
  def __init__(self, dev:USBDevice, n:int=8):
    self.dev, self.xfers, self.bufs = dev, [_Xfer() for _ in range(n)], [None] * n
    self._handles = (wt.HANDLE * 63)()
    self._rot = 0
  def close(self):
    for x in self.xfers: x.close()
    self.dev = None
  def __del__(self):
    try: self.close()
    except Exception: pass
  def run(self, ops:list[tuple[int, bytes|int]], timeout:int=6000) -> list[bytes|None]:
    return self.end(self.begin(ops, timeout))
  def begin(self, ops:list[tuple[int, bytes|int]], timeout:int=6000) -> _Pending:
    """submits a batch (its INs first, then its OUTs) and returns at once: the requests go on by themselves until end()"""
    assert len(ops) <= len(self.xfers), f"{len(ops)} transfers for {len(self.xfers)} requests"
    p = _Pending(ops, timeout)
    for i, (ep, d) in enumerate(ops):
      if ep & 0x80: p.want[ep] = p.want.get(ep, 0) + d; p.pipes.setdefault(ep, []).append(i)
    p.deadline = time.perf_counter() + timeout / 1000
    try:
      for i in (i for i, (ep, _) in enumerate(ops) if ep & 0x80): self._submit(p, i)
      for i in (i for i, (ep, _) in enumerate(ops) if not ep & 0x80): self._submit(p, i)
    except BaseException:
      # a transfer failed or was interrupted: cancel everything still pending before anybody touches the device or frees a buffer
      for i in p.inflight: self.dev._cancel(self.xfers[i], ops[i][0])
      raise
    return p
  def _submit(self, p:_Pending, i:int):
    ep, d = p.ops[i]
    x = self.xfers[i]
    if isinstance(d, int):
      size = d
      if self.bufs[i] is None or len(self.bufs[i]) < size: self.bufs[i] = (ctypes.c_ubyte * max(size, 1024))()
      buf = self.bufs[i]
      ptr, length = ctypes.byref(buf, p.got[i]), size - p.got[i]
      p.expected[i] = size
    elif isinstance(d, bytes):
      size = len(d)
      p.expected[i] = size
      if size:
        p.keep.append(d)
        ptr, length = ctypes.cast(ctypes.c_char_p(d), ctypes.c_void_p), size
      else:
        if self.bufs[i] is None: self.bufs[i] = (ctypes.c_ubyte * 1024)()
        ptr, length = self.bufs[i], 0
    elif isinstance(d, tuple):
      hdr, payload = d
      hlen, plen = len(hdr), len(payload)
      size = hlen + plen
      p.expected[i] = size
      if self.bufs[i] is None or len(self.bufs[i]) < size: self.bufs[i] = (ctypes.c_ubyte * max(size, 1024))()
      mv = memoryview(self.bufs[i]).cast("B")
      mv[:hlen] = hdr
      if plen: mv[hlen:size] = payload
      ptr, length = self.bufs[i], size
    else:
      size = len(d)
      p.expected[i] = size
      if self.bufs[i] is None or len(self.bufs[i]) < size: self.bufs[i] = (ctypes.c_ubyte * max(size, 1024))()
      if size:
        if isinstance(d, ctypes.Array): ctypes.memmove(self.bufs[i], d, size)
        else: memoryview(self.bufs[i]).cast("B")[:size] = d
      ptr, length = self.bufs[i], size
    x.start(lambda ov: (_Read if ep & 0x80 else _Write)(self.dev.winusb, ep, ptr, length, ctypes.byref(x.moved), ov), p.timeout, p.deadline)
    p.inflight.append(i)
  def end(self, p:_Pending) -> list[bytes|None]:
    """waits for a batch begun with begin(): what run() returns; the one who began it calls this once"""
    ops = p.ops
    try:
      while p.inflight:
        for i in list(p.inflight):
          x, (ep, d) = self.xfers[i], ops[i]
          if not x.done(): continue
          p.inflight.remove(i)
          try: moved = x.result(self.dev.file)
          except OSError as e: raise RuntimeError(f"transfer on ep {ep:#x} failed: {message(e.winerror)}") from None
          if not ep & 0x80:
            if moved != p.expected[i]: raise RuntimeError(f"transfer on ep {ep:#x} short write {moved}/{p.expected[i]}")
            continue
          p.recv[ep] = p.recv.get(ep, 0) + moved
          if moved: p.seq.setdefault(ep, []).append(ctypes.string_at(ctypes.addressof(self.bufs[i]) + p.got[i], moved))
          p.got[i] += moved
          if p.got[i] < d:
            if moved == 0: raise RuntimeError(f"transfer on ep {ep:#x} received zero-length packet ({p.got[i]}/{d})")
            if p.recv[ep] >= p.want[ep]: raise RuntimeError(f"transfer on ep {ep:#x}: {p.recv[ep]} bytes came, {p.want[ep]} expected")
            if time.perf_counter() >= p.deadline: raise RuntimeError(f"transfer on ep {ep:#x} failed: timed out")
            self._submit(p, i)    # a short packet ended one device dma: the rest is still coming, behind what is queued on this pipe
        if p.inflight: self._wait(p.inflight, ops)
    except BaseException:
      # a transfer failed or was interrupted: cancel everything still pending before anybody touches the device or frees a buffer
      for i in p.inflight: self.dev._cancel(self.xfers[i], ops[i][0])
      raise
    for ep, idx in p.pipes.items():
      pieces = p.seq.get(ep, [])
      if len(pieces) == len(idx) and all(p.got[i] == ops[i][1] for i in idx):
        for i, piece in zip(idx, pieces): p.out[i] = piece       # nothing shifted: one piece per IN, in order
      else:
        stream, pos = b"".join(pieces), 0
        for i in idx: p.out[i], pos = stream[pos:pos + ops[i][1]], pos + ops[i][1]
    p.keep.clear()
    return p.out
  def abandon(self, p:_Pending) -> None:
    """a lot begun with begin() that nobody will wait for any more: its requests still pending are cancelled (each one is waited
    for by the device: no buffer is freed under a live request), all of them reaped, nothing said"""
    for i in list(p.inflight): self.dev._cancel(self.xfers[i], p.ops[i][0])
    try: self.end(p)
    except RuntimeError: pass
  def _wait(self, inflight:list[int], ops:list[tuple[int, bytes|int]]):
    """wait for any of the in-flight requests; the first one past its deadline raises. Up to SPIN_US, by polling: a fused block
    of the language model answers in 175 us, and a thread that sleeps meanwhile loses time to its wake-ups and to the core it
    lets cool (30 November 2026 on a 6-block language model: 16 % more tokens over 16 rows, the texts the same)"""
    if SPIN_US:
      fin = time.perf_counter() + SPIN_US / 1e6
      while time.perf_counter() < fin:
        if any(self.xfers[i].done() for i in inflight): return
    first = min(inflight, key=lambda i: self.xfers[i].deadline)
    x = self.xfers[first]
    ms = max(0, round((x.deadline - time.perf_counter()) * 1000))
    total = len(inflight)
    n = min(total, 63)            # WaitForMultipleObjects takes 63 handles: beyond that, rotate a 63-handle window
    start = (self._rot % total) if total > 63 else 0
    for k in range(n): self._handles[k] = self.xfers[inflight[(start + k) % total]].ov.hEvent
    if total > 63: self._rot = (start + n) % total
    rc = _WaitForMultipleObjects(n, self._handles, False, ms if n == total else min(ms, 1))
    if rc == WAIT_FAILED: raise RuntimeError(f"wait failed: {message(ctypes.get_last_error())}")
    if rc == WAIT_TIMEOUT and not x.done() and time.perf_counter() >= x.deadline:
      raise RuntimeError(f"transfer on ep {ops[first][0]:#x} failed: timed out")
