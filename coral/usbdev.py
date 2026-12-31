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

def _open_by_index(vid:int, pid:int, index:int):
  if index == 0:
    return libusb.libusb_open_device_with_vid_pid(usb_ctx(), vid, pid)
  devs = ctypes.POINTER(ctypes.POINTER(libusb.struct_libusb_device))()
  count = libusb.libusb_get_device_list(usb_ctx(), ctypes.byref(devs))
  if count < 0: raise RuntimeError(f"libusb_get_device_list failed: {count}")
  matches = []
  try:
    desc = libusb.struct_libusb_device_descriptor()
    for i in range(count):
      if libusb.libusb_get_device_descriptor(devs[i], ctypes.byref(desc)) == 0:
        if desc.idVendor == vid and desc.idProduct == pid:
          matches.append(devs[i])
    if index >= len(matches):
      return None
    handle = ctypes.POINTER(libusb.struct_libusb_device_handle)()
    rc = libusb.libusb_open(matches[index], ctypes.byref(handle))
    if rc < 0:
      raise RuntimeError(f"libusb_open index {index}: {ctypes.string_at(libusb.libusb_strerror(rc)).decode()}")
    return handle
  finally:
    libusb.libusb_free_device_list(devs, 1)

class USBDevice:
  def __init__(self, vid:int, pid:int, index:int=0):
    self.handle = _open_by_index(vid, pid, index)
    if not self.handle: raise RuntimeError(f"usb device {vid:04x}:{pid:04x} (index {index}) not found")
    self.buf = (ctypes.c_ubyte * (1 << 16))()
    self.xfer = ctypes.c_int32(0)
    self.claimed: set[int] = set()

  def speed(self) -> int: return libusb.libusb_get_device_speed(libusb.libusb_get_device(self.handle))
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

class _Pending:
  """a batch begun with AsyncBatch.begin(): its requests are submitted and go on by themselves; end() waits for them.
  Keeps received IN pieces in completion order per pipe so short packets followed by queued INs are reassembled safely."""
  __slots__ = ("ops", "got", "expected", "counted", "active", "deadline", "keep", "recv", "want", "seq", "pipes")
  def __init__(self, ops:list[tuple[int, bytes|int]], timeout:int):
    n = len(ops)
    self.ops = ops
    self.got, self.expected, self.counted = [0] * n, [0] * n, [False] * n
    self.active: set[int] = set()
    self.deadline = time.perf_counter() + timeout / 1000
    self.keep: list = []
    self.recv, self.want, self.seq, self.pipes = {}, {}, {}, {}

class AsyncBatch:
  """reusable set of transfer structs; run([(ep, data_or_len), ...]) -> list of received bytes (None for OUTs).
  begin() submits a batch and returns at once: its requests go on by themselves, with no thread, until end() waits for them
  (the chunk a language model sends ahead of its input)"""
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
  def _reap(self):
    done = ctypes.c_int(0)
    while self.pending.value > 0:
      if _lib.libusb_handle_events_completed(self.ctx, ctypes.byref(done)) < 0:
        self.pending.value = 0
        break
  def _cancel(self, p:_Pending):
    for i in list(p.active):
      if not self._finished(i): _lib.libusb_cancel_transfer(self.xfers[i])
    self._reap()
    p.active.clear()

  def _submit(self, p:_Pending, i:int):
    ep, d = p.ops[i]
    if isinstance(d, int):
      n = d
      if self.bufs[i] is None or len(self.bufs[i]) < n: self.bufs[i] = (ctypes.c_ubyte * max(n, 1024))()
      buf_ptr = ctypes.cast(ctypes.byref(self.bufs[i], p.got[i]), ctypes.c_void_p)
      length = n - p.got[i]
      p.expected[i] = n
    elif isinstance(d, bytes):
      n = len(d)
      p.expected[i] = n
      if n:
        p.keep.append(d)
        buf_ptr, length = ctypes.cast(ctypes.c_char_p(d), ctypes.c_void_p), n
      else:
        if self.bufs[i] is None: self.bufs[i] = (ctypes.c_ubyte * 1024)()
        buf_ptr, length = ctypes.cast(self.bufs[i], ctypes.c_void_p), 0
    elif isinstance(d, tuple):
      hdr, payload = d
      hlen, plen = len(hdr), len(payload)
      n = hlen + plen
      p.expected[i] = n
      if self.bufs[i] is None or len(self.bufs[i]) < n: self.bufs[i] = (ctypes.c_ubyte * max(n, 1024))()
      mv = memoryview(self.bufs[i]).cast("B")
      mv[:hlen] = hdr
      if plen: mv[hlen:n] = payload
      buf_ptr, length = ctypes.cast(self.bufs[i], ctypes.c_void_p), n
    else:
      n = len(d)
      p.expected[i] = n
      if self.bufs[i] is None or len(self.bufs[i]) < n: self.bufs[i] = (ctypes.c_ubyte * max(n, 1024))()
      if n:
        if isinstance(d, ctypes.Array): ctypes.memmove(self.bufs[i], d, n)
        else: memoryview(self.bufs[i]).cast("B")[:n] = d
      buf_ptr, length = ctypes.cast(self.bufs[i], ctypes.c_void_p), n
    rem_ms = max(1, round((p.deadline - time.perf_counter()) * 1000))
    t = self.xfers[i].contents
    t.dev_handle, t.endpoint, t.type, t.timeout, t.length = ctypes.cast(self.dev.handle, ctypes.c_void_p), ep, 2, rem_ms, length
    t.flags, t.status, t.actual_length, t.num_iso_packets = 0, 0, 0, 0
    t.buffer, t.callback = buf_ptr, ctypes.cast(self.cb, ctypes.c_void_p)
    self.done_flags[i], p.counted[i] = False, False
    self.pending.value += 1
    if (rc:=_lib.libusb_submit_transfer(self.xfers[i])) < 0:
      self.pending.value -= 1
      raise RuntimeError(f"submit failed {rc} at op {i}/{len(p.ops)} ep {ep:#x} len {length}")
    p.active.add(i)

  def begin(self, ops:list[tuple[int, bytes|int]], timeout:int=6000) -> _Pending:
    """submits a batch (its INs first, then its OUTs) and returns at once: the requests go on by themselves until end()"""
    assert len(ops) <= len(self.xfers), f"{len(ops)} transfers for {len(self.xfers)} requests"
    p = _Pending(ops, timeout)
    for i, (ep, d) in enumerate(ops):
      if ep & 0x80:
        p.want[ep] = p.want.get(ep, 0) + d
        p.pipes.setdefault(ep, []).append(i)
    self.pending.value = 0
    for i in range(len(ops)): self.done_flags[i] = False
    try:
      for i, (ep, _) in enumerate(ops):
        if ep & 0x80: self._submit(p, i)
      for i, (ep, _) in enumerate(ops):
        if not ep & 0x80: self._submit(p, i)
    except BaseException:
      self._cancel(p)
      raise
    return p

  def end(self, p:_Pending) -> list[bytes|None]:
    """waits for a batch begun with begin(): what run() returns; the one who began it calls this once"""
    ops, done = p.ops, ctypes.c_int(0)
    try:
      # every submitted request, until accounted for: a completion may have been reaped by another handle_events() (the chunk
      # sent ahead is waited for between begin() and end()), so pending can be 0 while p.active still holds completions to read
      # — a loop on pending alone then returned empty INs (17 December 2026, Ubuntu, the language model's chip path)
      while p.active:
        if not any(self._finished(i) for i in p.active):
          if (rc:=_lib.libusb_handle_events_completed(self.ctx, ctypes.byref(done))) < 0:
            raise RuntimeError(f"libusb_handle_events_completed failed {rc}")
        # one transfer failed (e.g. timed out): cancel everything still in flight before anybody touches the device again
        if any(self.xfers[i].contents.status != 0 for i in p.active if self._finished(i)):
          for i in list(p.active):
            if not self._finished(i): _lib.libusb_cancel_transfer(self.xfers[i])
          self._reap()
          break
        for i in list(p.active):
          if not self._finished(i) or p.counted[i]: continue
          ep, d = ops[i]
          t, p.counted[i] = self.xfers[i].contents, True
          p.active.discard(i)
          if not (ep & 0x80):
            if t.actual_length != p.expected[i]: raise RuntimeError(f"transfer on ep {ep:#x} short write {t.actual_length}/{p.expected[i]}")
            continue
          actual = t.actual_length
          p.recv[ep] = p.recv.get(ep, 0) + actual
          if actual: p.seq.setdefault(ep, []).append(ctypes.string_at(ctypes.addressof(self.bufs[i]) + p.got[i], actual))
          p.got[i] += actual
          if p.got[i] < d:
            if actual == 0: raise RuntimeError(f"transfer on ep {ep:#x} received zero-length packet ({p.got[i]}/{d})")
            if p.recv[ep] >= p.want[ep]:
              raise RuntimeError(f"transfer on ep {ep:#x}: {p.recv[ep]} bytes came, {p.want[ep]} expected")
            if time.perf_counter() >= p.deadline: raise RuntimeError(f"transfer on ep {ep:#x} failed: timed out")
            self._submit(p, i)
            continue
    except BaseException:
      self._cancel(p)
      raise
    out: list[bytes|None] = [None] * len(ops)
    for i, (ep, d) in enumerate(ops):
      t = self.xfers[i].contents
      if t.status != 0: raise RuntimeError(f"transfer on ep {ep:#x} failed with status {t.status}")
    for ep, idx in p.pipes.items():
      pieces = p.seq.get(ep, [])
      if len(pieces) == len(idx) and all(p.got[i] == ops[i][1] for i in idx):
        for i, piece in zip(idx, pieces): out[i] = piece
      else:
        stream, pos = b"".join(pieces), 0
        for i in idx:
          out[i], pos = stream[pos:pos + ops[i][1]], pos + ops[i][1]
    p.keep.clear()
    return out

  def run(self, ops:list[tuple[int, bytes|int]], timeout:int=6000) -> list[bytes|None]:
    return self.end(self.begin(ops, timeout))

  def abandon(self, p:_Pending) -> None:
    """a batch begun with begin() that nobody will wait for any more: its requests still pending are cancelled, all reaped, nothing said"""
    self._cancel(p)
    p.keep.clear()

if WIN: from coral.usbwin import find, wait_for, USBDevice, AsyncBatch   # noqa: E402  (same names, same rules)
