# libusb through tinygrad's bindings: control and bulk transfers, and AsyncBatch, which queues all of a program's transfers at once.
# Windows takes none of it: WinUSB answers with the same names (coral/usbwin.py, imported at the end), so there tinygrad is not
# needed to open a stick (4 December 2026: `pip install .` alone could not)
import ctypes, functools, os, time
WIN = os.name == "nt"
if not WIN:
  from tinygrad.runtime.autogen import libusb
  from tinygrad.runtime.support import c
from coral.debug import DEBUG

def checked(fn, msg=None):
  @functools.wraps(fn)
  def wrapper(*args):
    if (rc:=fn(*args)) < 0: raise RuntimeError(f"{msg or fn.__name__}: {ctypes.string_at(libusb.libusb_strerror(rc)).decode()}")
    return rc
  return wrapper

@functools.cache
def usb_ctx(): return c.init_c_var(ctypes.POINTER(libusb.struct_libusb_context), checked(libusb.libusb_init))

def find(vid:int, pid:int) -> bool:
  h = libusb.libusb_open_device_with_vid_pid(usb_ctx(), vid, pid)
  if h: libusb.libusb_close(h)
  return bool(h)

class USBDevice:
  def __init__(self, vid:int, pid:int):
    self.handle = libusb.libusb_open_device_with_vid_pid(usb_ctx(), vid, pid)
    if not self.handle: raise RuntimeError(f"usb device {vid:04x}:{pid:04x} not found")
    self.buf = (ctypes.c_ubyte * (1 << 16))()
    self.xfer = ctypes.c_int32(0)
    self.claimed: set[int] = set()

  def speed(self) -> int: return libusb.libusb_get_device_speed(libusb.libusb_get_device(self.handle))
  def endpoints(self) -> list[int]:
    """the endpoint addresses of the firmware's configuration (one standard request to the bridge: a single-endpoint firmware
    declares one bulk OUT (0x01), a multi-endpoint one three (0x01 instructions, 0x02 inputs, 0x03 parameters))"""
    if getattr(self, "eps", None) is None:
      cfg, i, eps = self.ctrl_in(0x80, 6, 0x0200, 0, 1024), 0, []
      while i + 1 < len(cfg) and cfg[i]:
        if cfg[i + 1] == 5: eps.append(cfg[i + 2])
        i += cfg[i]
      self.eps = eps
    return self.eps
  def claim(self, iface:int):
    _claim(self.handle, iface)
    self.claimed.add(iface)

  def _buf(self, n:int):
    if n > len(self.buf): self.buf = (ctypes.c_ubyte * n)()
    return self.buf

  def ctrl_out(self, rtype:int, req:int, val:int, idx:int, data:bytes=b'', timeout:int=1000):
    buf = self._buf(len(data))
    if data: ctypes.memmove(buf, data, len(data))
    rc = _ctrl(self.handle, rtype, req, val, idx, buf, len(data), timeout)
    assert rc == len(data), f"ctrl_out short {rc}/{len(data)}"

  def ctrl_in(self, rtype:int, req:int, val:int, idx:int, n:int, timeout:int=1000) -> bytes:
    buf = self._buf(n)
    rc = _ctrl(self.handle, rtype, req, val, idx, buf, n, timeout)
    return ctypes.string_at(buf, rc)

  def bulk_out(self, ep:int, data:bytes|memoryview, timeout:int=6000):
    buf = self._buf(len(data))
    if len(data):
      if isinstance(data, (bytes, ctypes.Array)): ctypes.memmove(buf, data, len(data))
      else: memoryview(buf).cast("B")[:len(data)] = data
    _bulk(self.handle, ep, buf, len(data), ctypes.byref(self.xfer), timeout)
    assert self.xfer.value == len(data), f"bulk_out short {self.xfer.value}/{len(data)}"

  def bulk_in(self, ep:int, n:int, timeout:int=6000) -> bytes:
    buf = self._buf(n)
    _bulk(self.handle, ep, buf, n, ctypes.byref(self.xfer), timeout)
    return ctypes.string_at(buf, self.xfer.value)

  def reset(self): libusb.libusb_reset_device(self.handle)
  def close(self):
    if not getattr(self, "handle", None): return
    for i in list(self.claimed): libusb.libusb_release_interface(self.handle, i)
    self.claimed.clear()
    libusb.libusb_close(self.handle)
    self.handle = None

def wait_for(vid:int, pid:int, timeout:float=10.0) -> float:
  st = time.perf_counter()
  while not find(vid, pid):
    if time.perf_counter() - st > timeout: raise TimeoutError(f"usb device {vid:04x}:{pid:04x} did not appear")
    time.sleep(0.05)
  if DEBUG >= 1: print(f"{vid:04x}:{pid:04x} appeared after {time.perf_counter()-st:.2f}s")
  return time.perf_counter() - st

# *** async transfers: submit all bulk INs first, then the OUTs, and let libusb complete them concurrently ***
class _Transfer(ctypes.Structure):
  _fields_ = [("dev_handle", ctypes.c_void_p), ("flags", ctypes.c_uint8), ("endpoint", ctypes.c_uint8), ("type", ctypes.c_uint8),
              ("timeout", ctypes.c_uint32), ("status", ctypes.c_int32), ("length", ctypes.c_int32), ("actual_length", ctypes.c_int32),
              ("callback", ctypes.c_void_p), ("user_data", ctypes.c_void_p), ("buffer", ctypes.c_void_p), ("num_iso_packets", ctypes.c_int32)]
_CB = ctypes.CFUNCTYPE(None, ctypes.POINTER(_Transfer))
if not WIN:
  _claim = checked(libusb.libusb_claim_interface)
  _ctrl = checked(libusb.libusb_control_transfer)
  _bulk = checked(libusb.libusb_bulk_transfer)
  _lib = ctypes.CDLL(libusb.dll._name)
  _lib.libusb_alloc_transfer.restype = ctypes.POINTER(_Transfer)
  _lib.libusb_alloc_transfer.argtypes = [ctypes.c_int]
  _lib.libusb_free_transfer.argtypes = [ctypes.POINTER(_Transfer)]
  _lib.libusb_submit_transfer.argtypes = [ctypes.POINTER(_Transfer)]
  _lib.libusb_cancel_transfer.argtypes = [ctypes.POINTER(_Transfer)]
  _lib.libusb_handle_events_completed.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]

class AsyncBatch:
  """reusable set of transfer structs; run([(ep, data_or_len), ...]) -> list of received bytes (None for OUTs)"""
  def __init__(self, dev:USBDevice, n:int=8):
    self.dev, self.pending = dev, ctypes.c_int(0)
    self.xfers = [_lib.libusb_alloc_transfer(0) for _ in range(n)]
    self.bufs: list = [None] * n
    self.done_flags = [False] * n
    self.ctx = ctypes.cast(usb_ctx(), ctypes.c_void_p)
    self.index = {ctypes.addressof(x.contents): i for i, x in enumerate(self.xfers)}
    done_flags, index, pending = self.done_flags, self.index, self.pending
    def cb(t):
      pending.value -= 1
      done_flags[index[ctypes.addressof(t.contents)]] = True
    self.cb = _CB(cb)
  def close(self):
    if getattr(self, "xfers", None):
      for x in self.xfers: _lib.libusb_free_transfer(x)
      self.xfers = []
    self.cb = self.dev = None
  def __del__(self):
    try: self.close()
    except Exception: pass
  def _finished(self, i:int) -> bool: return self.done_flags[i]

  def run(self, ops:list[tuple[int, bytes|int]], timeout:int=6000) -> list[bytes|None]:
    assert len(ops) <= len(self.xfers)
    n_ops = len(ops)
    ins = [i for i, (ep, _) in enumerate(ops) if ep & 0x80]
    outs = [i for i, (ep, _) in enumerate(ops) if not (ep & 0x80)]
    got, expected, counted, active = [0] * n_ops, [0] * n_ops, [False] * n_ops, set()
    keep: list = []
    batch_deadline = time.perf_counter() + timeout / 1000
    def prep_and_submit(i:int):
      ep, d = ops[i]
      if isinstance(d, int):
        n = d
        if self.bufs[i] is None or len(self.bufs[i]) < n: self.bufs[i] = (ctypes.c_ubyte * max(n, 1024))()
        buf_ptr = ctypes.cast(ctypes.byref(self.bufs[i], got[i]), ctypes.c_void_p)
        length = n - got[i]
        expected[i] = n
      elif isinstance(d, bytes):
        n = len(d)
        expected[i] = n
        if n:
          keep.append(d)
          buf_ptr, length = ctypes.cast(ctypes.c_char_p(d), ctypes.c_void_p), n
        else:
          if self.bufs[i] is None: self.bufs[i] = (ctypes.c_ubyte * 1024)()
          buf_ptr, length = ctypes.cast(self.bufs[i], ctypes.c_void_p), 0
      elif isinstance(d, tuple):
        hdr, payload = d
        hlen, plen = len(hdr), len(payload)
        n = hlen + plen
        expected[i] = n
        if self.bufs[i] is None or len(self.bufs[i]) < n: self.bufs[i] = (ctypes.c_ubyte * max(n, 1024))()
        mv = memoryview(self.bufs[i]).cast("B")
        mv[:hlen] = hdr
        if plen: mv[hlen:n] = payload
        buf_ptr, length = ctypes.cast(self.bufs[i], ctypes.c_void_p), n
      else:
        n = len(d)
        expected[i] = n
        if self.bufs[i] is None or len(self.bufs[i]) < n: self.bufs[i] = (ctypes.c_ubyte * max(n, 1024))()
        if n:
          if isinstance(d, ctypes.Array): ctypes.memmove(self.bufs[i], d, n)
          else: memoryview(self.bufs[i]).cast("B")[:n] = d
        buf_ptr, length = ctypes.cast(self.bufs[i], ctypes.c_void_p), n
      rem_ms = max(1, round((batch_deadline - time.perf_counter()) * 1000))
      t = self.xfers[i].contents
      t.dev_handle, t.endpoint, t.type, t.timeout, t.length = ctypes.cast(self.dev.handle, ctypes.c_void_p), ep, 2, rem_ms, length
      t.flags, t.status, t.actual_length, t.num_iso_packets = 0, 0, 0, 0
      t.buffer, t.callback = buf_ptr, ctypes.cast(self.cb, ctypes.c_void_p)
      self.done_flags[i], counted[i] = False, False
      self.pending.value += 1
      if (rc:=_lib.libusb_submit_transfer(self.xfers[i])) < 0:
        self.pending.value -= 1
        raise RuntimeError(f"submit failed {rc}")
      active.add(i)
    done = ctypes.c_int(0)
    self.pending.value = 0
    for i in range(n_ops): self.done_flags[i] = False
    try:
      for i in ins: prep_and_submit(i)
      for i in outs: prep_and_submit(i)
      while self.pending.value > 0:
        if (rc:=_lib.libusb_handle_events_completed(self.ctx, ctypes.byref(done))) < 0:
          raise RuntimeError(f"libusb_handle_events_completed failed {rc}")
        # one transfer failed (e.g. timed out): cancel everything still in flight before anybody touches the device again
        if any(self.xfers[i].contents.status != 0 for i in active if self._finished(i)):
          for i in list(active): _lib.libusb_cancel_transfer(self.xfers[i])
          while self.pending.value > 0: _lib.libusb_handle_events_completed(self.ctx, ctypes.byref(done))
          break
        for i in list(active):
          if not self._finished(i) or counted[i]: continue
          ep, d = ops[i]
          t, counted[i] = self.xfers[i].contents, True
          active.discard(i)
          if not (ep & 0x80):
            if t.actual_length != expected[i]: raise RuntimeError(f"transfer on ep {ep:#x} short write {t.actual_length}/{expected[i]}")
            continue
          got[i] += t.actual_length
          if got[i] < d:
            if t.actual_length == 0: raise RuntimeError(f"transfer on ep {ep:#x} received zero-length packet ({got[i]}/{d})")
            if any(ops[j][0] == ep for j in active):
              raise RuntimeError(f"transfer on ep {ep:#x} ended short ({got[i]}/{d}) while another IN on the same pipe is queued")
            if time.perf_counter() >= batch_deadline: raise RuntimeError(f"transfer on ep {ep:#x} failed: timed out")
            prep_and_submit(i)
            continue
    except BaseException:
      for i in list(active): _lib.libusb_cancel_transfer(self.xfers[i])
      while self.pending.value > 0: _lib.libusb_handle_events_completed(self.ctx, ctypes.byref(done))
      raise
    out = []
    for i, (ep, d) in enumerate(ops):
      t = self.xfers[i].contents
      if t.status != 0: raise RuntimeError(f"transfer on ep {ep:#x} failed with status {t.status}")
      out.append(ctypes.string_at(self.bufs[i], got[i]) if ep & 0x80 else None)
    return out

if WIN: from coral.usbwin import find, wait_for, USBDevice, AsyncBatch   # noqa: E402  (same names, same rules)
