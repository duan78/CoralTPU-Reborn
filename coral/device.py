# Edge TPU (Coral USB, "beagle") driver in pure python, mirrors libedgetpu driver/usb/usb_driver.cc DoOpen(), in the single-endpoint
# mode of its firmware and in the multi-endpoint one (the endpoints the running firmware declares tell which: EdgeTPU.multi)
from __future__ import annotations
import struct, time, os, pathlib
try: import fcntl
except ImportError: import msvcrt   # windows
from coral.usbdev import USBDevice
from coral.dfu import ensure_firmware, APP_VID, APP_PID
from coral.regs import REGS
from coral import paths
from coral.debug import DEBUG

TAG_INSTRUCTIONS, TAG_INPUT, TAG_PARAMETERS, TAG_OUTPUT, TAG_INT0 = 0, 1, 2, 3, 4
EP_OUT, EP_DATA_IN, EP_EVENT_IN = 0x01, 0x81, 0x82
# The bridge runs one of Google's two firmwares, and which one is said by the one who loaded it (EdgeTPU(mode=...), else
# CORAL_USB_MODE, else the single-endpoint one: what the boot tool loads at every plug): their descriptors are the same.
# The single-endpoint firmware (apex_latest_single_ep.bin) takes every stream on EP_OUT, each packet behind an 8-byte header
# (length, tag), and a bulk OUT must never start while a bulk IN is pending: the driver's own words are that it could hog the
# internal data path and prevent the bulk-in from completing, till deadlock. The multi-endpoint one (apex_latest_multi_ep.bin)
# gives a stream its own bulk OUT endpoint, with no header, and lets any request be queued: the next program's words can go
# while the chip still runs the current one (coral.runtime.run_executable, suivant).
EP_INSTRUCTIONS, EP_INPUT, EP_PARAMETERS = 0x01, 0x02, 0x03
EP_OF_TAG = {TAG_INSTRUCTIONS: EP_INSTRUCTIONS, TAG_INPUT: EP_INPUT, TAG_PARAMETERS: EP_PARAMETERS}

def ep_out(tpu, tag:int) -> int:
  """the bulk OUT endpoint of a stream: EP_OUT for all of them in single-endpoint mode, its own in multi-endpoint mode"""
  return EP_OF_TAG.get(tag, EP_INSTRUCTIONS) if getattr(tpu, "multi", False) else EP_OUT

def packet(tpu, tag:int, data:bytes) -> bytes:
  """what goes on the wire for `data` of the stream `tag`: its header (length, tag) then the data in single-endpoint mode, where
  one endpoint carries every stream; the data alone in multi-endpoint mode, where the endpoint tells them apart"""
  return data if getattr(tpu, "multi", False) else struct.pack("<II", len(data), tag) + data
TILE_RUN_CONTROLS = ["opRunControl", "narrowToWideRunControl", "wideToNarrowRunControl", "meshBus0RunControl", "meshBus1RunControl",
                     "meshBus2RunControl", "meshBus3RunControl", "ringBusConsumer0RunControl", "ringBusConsumer1RunControl",
                     "ringBusProducerRunControl"]
SC_RUN_CONTROLS = ["scalarCoreRunControl", "avDataPopRunControl", "parameterPopRunControl", "infeedRunControl", "outfeedRunControl"]
# gcb clock divider (scu_ctrl_3[29:28]): 0=500MHz ("max"), 1=250MHz (libedgetpu "std"), axi clock bit 30: 1=125MHz
CLOCKS = {"max": (0, 0), "high": (1, 1), "medium": (2, 1), "low": (3, 1)}

def bits(v:int, lo:int, n:int) -> int: return (v >> lo) & ((1 << n) - 1)
def setbits(v:int, lo:int, n:int, x:int) -> int: return (v & ~(((1 << n) - 1) << lo)) | ((x & ((1 << n) - 1)) << lo)

_S = paths.state_dir()                                         # the package's folder when it can be written, else the user's (coral/paths.py)
LOCK, HUNG = _S / ".coral.lock", _S / ".coral.hung"

def mark_hung(why:str):
  """a transfer failed: the device may be hung. The next EdgeTPU() re-initializes the chip and runs a canary program
  (coral/recover.py); if the firmware doesn't answer or the canary fails, it refuses until a person replugs the stick"""
  HUNG.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()}: {why}\n")

class EdgeTPU:
  def __init__(self, clock:str|None=None, mode:str|None=None):
    # one process at a time: two drivers on the same endpoints hang it. After a failed transfer: no USB port reset (it makes a
    # wedged stick vanish until it is replugged), only a chip re-initialization that a canary program has to confirm
    self.lock = self.usb = self.batch = None
    self.cached_token = None
    if clock is None: clock = os.getenv("CORAL_CLOCK", "high")
    if clock not in CLOCKS: raise ValueError(f"unknown clock {clock!r}: expected one of {sorted(CLOCKS)}")
    # the firmware the bridge runs is said, not read: both of Google's declare the same six endpoints (7 December 2026, on the
    # stick: the single-endpoint one answers a descriptor request with 0x01, 0x02, 0x03, 0x81, 0x82 and 0x83 too)
    self.multi = (mode or os.getenv("CORAL_USB_MODE", "single")).lower() == "multi"
    self.lock = open(LOCK, "a+")
    try:
      try:
        if os.name == "nt":
          # windows range locks are mandatory (they refuse reads too): lock a byte past the text, not the text itself
          self.lock.seek(1 << 30)
          msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
        else: fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
      except OSError:
        try: self.lock.close()
        except OSError: pass
        self.lock = None
        raise RuntimeError(f"the Coral is in use by another process ({LOCK.read_text().strip()})") from None
      self.lock.seek(0)
      self.lock.truncate()
      self.lock.write(f"pid {os.getpid()}")
      self.lock.flush()
      hung = HUNG.read_text().strip() if HUNG.exists() else None
      ensure_firmware()
      self.clock = clock
      for attempt in range(50):   # another process (e.g. libedgetpu) may just have released or reset the device
        try:
          self.usb = USBDevice(APP_VID, APP_PID)
          self.usb.claim(0)
          break
        except RuntimeError:
          if attempt == 49: raise
          time.sleep(0.1)
      self.usb.endpoints()                                  # read once here: close() aborts every pipe the firmware declares
      try: self.usb.ctrl_in(0xC0, 1, REGS["scu_ctrl_0"] & 0xffff, REGS["scu_ctrl_0"] >> 16, 4, timeout=500)
      except RuntimeError:
        mark_hung("no answer to a control transfer at open")
        raise RuntimeError(f"the Coral does not answer: replug it, then delete {HUNG} (no USB reset: it makes a wedged stick vanish)") from None
      self.open(clock)
      from coral.usbdev import AsyncBatch
      self.batch = AsyncBatch(self.usb, 512)
      if hung is not None:            # the last program stalled, but the firmware answers: re-initialize, and only a canary clears it
        from coral.recover import recover
        if not recover(self): raise RuntimeError(f"the Coral is hung ({hung}) and did not recover: replug it, then delete {HUNG}")
        print(f"edgetpu: recovered after a stalled program ({hung}), canary bit-exact")
        HUNG.unlink()
    except BaseException:
      self.close()
      raise

  def recover(self):
    """after a hung program: drain the usb pipes and reset the chip (the usb firmware keeps running)"""
    for ep, n in [(EP_DATA_IN, 1 << 16), (EP_EVENT_IN, 16)]:
      try:
        while self.usb.bulk_in(ep, n, timeout=50): pass
      except RuntimeError: pass
    self.open(self.clock)

  # *** CSR access: vendor control requests, bRequest 0 = 64-bit, 1 = 32-bit, address split over wValue/wIndex ***
  def _addr(self, reg:str|int) -> int: return REGS[reg] if isinstance(reg, str) else reg
  def read32(self, reg) -> int:
    a = self._addr(reg)
    return struct.unpack("<I", self.usb.ctrl_in(0xC0, 1, a & 0xffff, a >> 16, 4))[0]
  def write32(self, reg, v:int):
    a = self._addr(reg)
    self.usb.ctrl_out(0x40, 1, a & 0xffff, a >> 16, struct.pack("<I", v & 0xffffffff))
  def read64(self, reg) -> int:
    a = self._addr(reg)
    return struct.unpack("<Q", self.usb.ctrl_in(0xC0, 0, a & 0xffff, a >> 16, 8))[0]
  def write64(self, reg, v:int):
    a = self._addr(reg)
    self.usb.ctrl_out(0x40, 0, a & 0xffff, a >> 16, struct.pack("<Q", v & 0xffffffffffffffff))
  def poll(self, reg, want:int, mask:int=~0, timeout:float=1.0, read=None) -> int:
    read, st = read or self.read64, time.perf_counter()
    while ((v:=read(reg)) & mask) != (want & mask):
      if time.perf_counter() - st > timeout: raise TimeoutError(f"poll {reg}: {v:#x} != {want:#x}")
    return v

  def open(self, clock:str):
    if clock not in CLOCKS: raise ValueError(f"unknown clock {clock!r}: expected one of {sorted(CLOCKS)}")
    self.cached_token = None
    # BeagleTopLevelHandler::Open: phy modes, and note whether the gcb is hardware clock gated
    self.write32("scu_ctrl_0", setbits(setbits(self.read32("scu_ctrl_0"), 8, 3, 0), 11, 3, 0))
    gated = bits(self.read32("scu_ctrl_2"), 18, 2) == 1
    # DisableHardwareClockGate
    if gated: self.write32("scu_ctrl_2", setbits(self.read32("scu_ctrl_2"), 18, 2, 2))
    # EnableReset: rg_force_sleep=3, wait cur_pwr_state==2, pulse gcbb_credit0
    s3 = self.read32("scu_ctrl_3")
    if bits(s3, 22, 2) != 3:
      self.write32("scu_ctrl_3", setbits(s3, 22, 2, 3))
      self.poll("scu_ctrl_3", 2 << 8, 3 << 8, read=self.read32)
      self.write32("gcbb_credit0", 0xF)
      self.write32("gcbb_credit0", 0x0)
    # QuitReset: rg_force_sleep=2 + clocks, wait cur_pwr_state==0
    clkdiv, axi125 = CLOCKS[clock]
    s3 = setbits(setbits(setbits(setbits(self.read32("scu_ctrl_3"), 22, 2, 2), 28, 2, clkdiv), 30, 1, axi125), 31, 1, 0)
    self.write32("scu_ctrl_3", s3)
    self.poll("scu_ctrl_3", 0, 3 << 8, read=self.read32)
    self.poll("scalarCoreRunControl", 0)
    self.write64("idleRegister", 1)                     # idle enabled, counter=1
    self.write64("tileconfig0", 0x7f)                   # broadcast to all tiles
    self.poll("tileconfig0", 0x7f)
    self.write64("deepSleep", (30 << 8) | 2)            # to_wake_delay=30, to_sleep_delay=2
    # EnableHardwareClockGate
    self.write32("scu_ctrl_2", setbits(self.read32("scu_ctrl_2"), 18, 2, 1))
    # InitializeChip
    self.efuse_rev = bits(self.read32("omc0_00"), 24, 8)
    self.write64("descr_ep", 0xF0)                      # only sc host interrupt descriptors on the event endpoint
    self.write64("multi_bo_ep", 1 if self.multi else 0) # one bulk OUT endpoint a stream (multi-endpoint firmware), or the single one
    spd = self.usb.speed()
    self.write64("outfeed_chunk_length", 0x80 if spd >= 4 or spd == 0 else 0x20)   # 1KB superspeed, 256B USB 2.0 (b/73181174)
    # RunControl::kMoveToRun
    for r in SC_RUN_CONTROLS: self.write64(r, 1)
    self.write64("tileconfig0", 0x7f)
    for r in TILE_RUN_CONTROLS: self.write64(r, 1)
    # RegisterAndEnableAllInterrupts
    for r in ["fatal_err_int_control", "top_level_int_0_control", "top_level_int_1_control", "top_level_int_2_control", "top_level_int_3_control"]:
      self.write64(r, 1)
    # BeagleTopLevelInterruptManager::DoEnableInterrupts (thermal warning, mbist, pcie error, thermal shutdown)
    self.write32("omc0_d4", self.read32("omc0_d4") | 0x80000001)
    self.write32("rambist_ctrl_1", 0x7f)
    self.write32("scu_ctr_7", 0x3f)
    for r, v in [("slv_abm_en", 1), ("mst_abm_en", 1), ("slv_err_resp_isr_mask", 3), ("mst_err_resp_isr_mask", 3)]: self.write32(r, v)
    self.write32("omc0_d8", self.read32("omc0_d8") | 0x80000000)
    if DEBUG >= 1: print(f"edgetpu: opened, efuse rev {self.efuse_rev}, clock {clock}, usb speed {spd}, "
                         f"{'multi' if self.multi else 'single'}-endpoint firmware")

  # *** data movement: every transfer goes to its stream's bulk OUT endpoint, headed by 8 bytes (u32 length, u8 tag) where the firmware has a single one ***
  def send(self, tag:int, data:bytes|memoryview, chunk:int=1<<20, timeout:int=6000):
    # header and payload in one bulk transfer (one dma per transfer, two dmas in one transfer is misparsed by the firmware)
    ep = ep_out(self, tag)
    self.usb.bulk_out(ep, packet(self, tag, bytes(data[:chunk])), timeout)
    for i in range(chunk, len(data), chunk): self.usb.bulk_out(ep, bytes(data[i:i+chunk]), timeout)

  def read_output(self, n:int, timeout:int=6000) -> bytes:
    out = bytearray()
    while len(out) < n:
      chunk = self.usb.bulk_in(EP_DATA_IN, min(n - len(out), 1 << 20), timeout)
      if not chunk: raise RuntimeError(f"read_output: zero-length packet ({len(out)}/{n})")
      out += chunk
    return bytes(out)

  def read_event(self, timeout:int=6000) -> tuple[int, int, int]:
    ev = self.usb.bulk_in(EP_EVENT_IN, 16, timeout)
    assert len(ev) == 16, f"short event {ev.hex()}"
    offset, length, tag = struct.unpack_from("<QIB", ev)
    return tag & 0xF, offset, length

  def close(self):
    if getattr(self, "batch", None) is not None:
      if hasattr(self.batch, "close"): self.batch.close()
      self.batch = None
    if getattr(self, "usb", None) is not None:
      self.usb.close(); self.usb = None
    if getattr(self, "lock", None) is not None:
      try:
        if os.name == "nt":
          self.lock.seek(1 << 30)
          msvcrt.locking(self.lock.fileno(), msvcrt.LK_UNLCK, 1)
        else: fcntl.flock(self.lock, fcntl.LOCK_UN)
      except OSError: pass
      try: self.lock.close()
      except OSError: pass
      self.lock = None

  def __del__(self):
    try: self.close()
    except Exception: pass
