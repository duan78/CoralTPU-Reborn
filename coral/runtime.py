# run DarwiNN executables on the Edge TPU by following the compiler's DMA hints
from __future__ import annotations
import os, struct, threading, time, weakref
from coral.debug import DEBUG
from coral.device import EdgeTPU, TAG_INSTRUCTIONS, TAG_INPUT, TAG_PARAMETERS, TAG_INT0, EP_OUT, EP_DATA_IN, EP_EVENT_IN
from coral.executable import Executable

ASYNC = int(os.getenv("CORAL_ASYNC", "1"))     # 0: one blocking transfer at a time, the path of programs with other hints (fences)
ASYNC_OUT_MAX = 12 << 20                       # a segment's OUTs beyond this overflow the host controller's ring on Linux (ENOMEM
                                               # from xhci: 18.6 MB for Inception v3, 38.2 MB for v4; 8-9 MB models pass):
                                               # those programs take the synchronous path, one chunk at a time (Ubuntu 24.04, 17 December 2026)
TRAFFIC = {"to_device": 0, "from_device": 0}   # bytes over usb, for the stats

OUT_CHUNK = 1 << 20                      # a bulk OUT above this can fail under libusb/usbfs (LIBUSB_ERROR_NO_MEM at 14.7 MB,
                                         # Ubuntu 24.04, 17 December 2026); a message is a stream, so it is cut like EdgeTPU.send does

def _chunk_buf(buf:bytes) -> tuple[bytes, ...]:
  if len(buf) <= OUT_CHUNK: return (buf,)
  return tuple(buf[off:off + OUT_CHUNK] for off in range(0, len(buf), OUT_CHUNK))

def _prewrapped_bss(exe:Executable) -> list[tuple[bytes, ...]]:
  cache = getattr(exe, "_rt_bss", None)
  if cache is None or cache[0] is not exe.bitstreams:
    wrapped = [_chunk_buf(struct.pack("<II", len(b.data), TAG_INSTRUCTIONS) + b.data) for b in exe.bitstreams]
    ops = [([(EP_OUT, c) for c in cs], sum(len(c) for c in cs)) for cs in wrapped]
    exe._rt_bss = (exe.bitstreams, wrapped, ops)
    return wrapped
  return cache[1]

def _prewrapped_bss_ops(exe:Executable) -> list[tuple[list[tuple[int, bytes]], int]]:
  _prewrapped_bss(exe)
  return exe._rt_bss[2]

def _prewrapped_params(exe:Executable, params:bytes) -> dict[tuple[int, int], tuple[bytes, ...]]:
  # Only cache immutable bytes for execution executables (small streamed constants); avoid pinning a second copy of 6-8 MB
  # PARAMETER_CACHING blobs or serving stale data when a mutable bytearray/memoryview is reused by a caller.
  cacheable = isinstance(params, bytes) and exe.type != "PARAMETER_CACHING"
  cache = getattr(exe, "_rt_params", None) if cacheable else None
  if cache is None or cache[0] is not params:
    wrapped = {}
    ops = {}
    for h in exe.hints:
      if h.kind == "dma" and h.direction == "INFEED" and h.desc == "PARAMETER":
        data = params[h.offset:h.offset+h.size]
        assert len(data) == h.size, f"{h.desc} has {len(data)} bytes, the program expects {h.size}"
        cs = _chunk_buf(struct.pack("<II", h.size, TAG_PARAMETERS) + bytes(data))
        wrapped[(h.offset, h.size)] = cs
        ops[(h.offset, h.size)] = ([(EP_OUT, c) for c in cs], sum(len(c) for c in cs))
    if cacheable: exe._rt_params = (params, wrapped, ops)
    return wrapped
  return cache[1]

def _prewrapped_params_ops(exe:Executable, params:bytes) -> dict[tuple[int, int], tuple[list[tuple[int, bytes]], int]]:
  cacheable = isinstance(params, bytes) and exe.type != "PARAMETER_CACHING"
  if cacheable:
    _prewrapped_params(exe, params)
    return exe._rt_params[2]
  wrapped = _prewrapped_params(exe, params)
  return {k: ([(EP_OUT, c) for c in cs], sum(len(c) for c in cs)) for k, cs in wrapped.items()}

def _input_data(inputs, k:int, offset:int, size:int) -> bytes:
  """the k-th input of a program: `inputs` is one buffer holding every input at its hint's offset, or (a model with several input
  tensors, whose hints all say offset 0) a list with one buffer per INPUT hint"""
  data = inputs[k] if isinstance(inputs, (list, tuple)) else inputs[offset:offset+size]
  assert len(data) == size, f"INPUT {k} has {len(data)} bytes, the program expects {size}"
  return data

def _async_plan(exe:Executable):
  """precomputed async segment plan for `exe`, or False when the hints require the synchronous path.
  Inputs whose hints follow each other and whose offsets are contiguous (one host buffer) go in ONE packet: the chip's input path is a
  byte ring (libedgetpu's usb_driver.cc counts credits in bytes for each of the three streams), and a packet costs 40 to 50 us
  whatever its size (5 December 2026, on the stick: the model's three inputs accepted 0.22 -> 0.15 ms into the call, the same
  bytes out over 96 positions)"""
  plan = getattr(exe, "_rt_plan", None)
  if plan is not None and plan[0] is exe.hints: return plan[1]
  if not all(h.kind in ("instruction", "dma", "interrupt") and (h.kind != "dma" or h.direction != "INFEED" or h.desc in ("INPUT", "PARAMETER"))
             for h in exe.hints):
    exe._rt_plan = (exe.hints, False)
    return False
  segs = [([], [], [])]   # (out specs, in ops, expected interrupt tags)
  for h in exe.hints:
    if h.kind == "instruction" or (h.kind == "dma" and h.direction == "INFEED"):
      if segs[-1][1]: segs.append(([], [], []))
      if h.kind == "instruction": segs[-1][0].append(("inst", h.chunk, 0, None))
      elif h.desc == "INPUT":
        outs = segs[-1][0]; p = outs[-1] if outs else None
        if p is not None and p[0] == "in" and p[1] + p[2] == h.offset:     # the input sent just before ends where this one begins
          outs[-1] = ("in", p[1], p[2] + h.size, struct.pack("<II", p[2] + h.size, TAG_INPUT))
        else: segs[-1][0].append(("in", h.offset, h.size, struct.pack("<II", h.size, TAG_INPUT)))
      else: segs[-1][0].append(("param", h.offset, h.size, None))
    elif h.kind == "dma":
      segs[-1][1].append((EP_DATA_IN, h.size))
      segs[-1][2].append(None)
    else:
      segs[-1][1].append((EP_EVENT_IN, 16))
      segs[-1][2].append(TAG_INT0 + h.interrupt)
  # On WinUSB (usbwin.py) and libusb (usbdev.py) with stream reassembly, >2 bulk INs on EP_DATA_IN are safe because short packets
  # are kept in completion order and sliced back to requested sizes. Keep sequential fallback if a backend opts out.
  res = tuple((tuple(o), list(i), tuple(e), sum(n for ep, n in i if ep == EP_DATA_IN)) for o, i, e in segs)
  exe._rt_plan = (exe.hints, res)
  return res

def prepare(exe:Executable) -> None:
  """what every run of this program needs and the runtime keeps on it: its plan (async or not) and its instruction chunks with
  their headers. run_executable and prefetch do it at a program's first call; a language model has one program a position, each
  used once a story: done in the call, it cost 0.08 ms a token (5 December 2026, on the stick: 0.01 the plan, 0.07 the 311 KB
  wrapped again at every position)"""
  _async_plan(exe)
  _prewrapped_bss(exe)

def _get_ahead_batch(tpu:EdgeTPU):
  """Reuse a single 1-slot AsyncBatch per EdgeTPU to avoid kernel event allocation/close on every token."""
  cached = getattr(tpu, "_ahead_batch", None)
  cls = type(tpu.batch)
  if cached is not None and type(cached) is cls and getattr(cached, "dev", None) is tpu.usb:
    return cached, True
  try: batch = cls(tpu.usb, 1)
  except TypeError: batch = cls(tpu.usb)
  try:
    tpu._ahead_batch = batch
    return batch, True
  except Exception:
    return batch, False

def prefetch(tpu:EdgeTPU, exe:Executable) -> int:
  """sends a program's first instruction chunk ahead of its input: the chunk does not depend on the input, and the stick is idle
  while the host works the previous outputs out (a language model's classifier and sampling). The request is submitted here and
  goes on by itself, with no thread (5 December 2026, on the stick: a thread woken to write it began 0.19 ms after the call, and
  the next call waited for its end 0.2 ms a token). The call that follows MUST be
  run_executable(tpu, exe, ..., prefetched=True): a program begun has to be finished. -> the bytes sent"""
  plan = _async_plan(exe)
  if not plan or not plan[0][0] or plan[0][0][0][0] != "inst":
    raise ValueError(f"{exe.name!r}: its first transfer is not an instruction chunk, nothing to send ahead")
  chunks = _prewrapped_bss(exe)[plan[0][0][0][1]]
  if _AHEAD.get(id(tpu)) is not None: flush(tpu)          # a program begun is finished before another's first chunk
  batch, owned = _get_ahead_batch(tpu)
  if len(chunks) == 1:
    ops = [(EP_OUT, chunks[0])]
  else:
    if len(getattr(batch, "xfers", (chunks))) < len(chunks):
      cls = type(tpu.batch)
      try: batch, owned = cls(tpu.usb, len(chunks)), False
      except TypeError: batch, owned = cls(tpu.usb), False
    ops = [(EP_OUT, c) for c in chunks]
  with _AHEAD_LOCK:
    _AHEAD[id(tpu)] = (batch, batch.begin(ops), None, exe, weakref.ref(tpu), owned)
  nbytes = sum(len(c) for c in chunks)
  TRAFFIC["to_device"] += nbytes
  return nbytes

_AHEAD_LOCK = threading.Lock()
_AHEAD: dict[int, tuple] = {}     # id(tpu) -> (the lot of the request, what end() waits for, nothing, the executable begun, the stick, reusable?)

def _attendre(ahead:tuple, tpu:EdgeTPU):
  """the request submitted by prefetch(): waited for here, once, and its lot closed unless reused; a failed write is said to the
  stick that began it, not to the object found later at the same id"""
  batch, pending = ahead[0], ahead[1]
  owned = ahead[5] if len(ahead) > 5 else False
  try: batch.end(pending)
  except RuntimeError:
    if ahead[4]() is tpu: raise                          # this stick's own write failed: said to the caller
  finally:
    if not owned: batch.close()

def _take(tpu:EdgeTPU, attend:bool=True):
  """what was kept of the program sent ahead on this stick (None: nothing was); an entry left by another device object, since
  freed, at the same id is dropped: a new EdgeTPU() resets the chip. attend: the chunk is written by now. Not attend: the entry
  is given back while its chunk may still be on its way, for the call to queue its own transfers behind it on the same pipe, then
  to wait for it (_executer; 6 December 2026, on the stick: a call waited 0.17 to 0.42 ms a token for the chunk, then 0.12 ms
  more before its inputs were accepted)"""
  with _AHEAD_LOCK:
    ahead = _AHEAD.pop(id(tpu), None)
  if ahead is None: return None
  if attend or ahead[4]() is not tpu: _attendre(ahead, tpu)
  return ahead if ahead[4]() is tpu else None

def discard(tpu:EdgeTPU) -> bool:
  """Cancel and drop any pending prefetch() for `tpu` without sending zero inputs.
  Use ONLY during teardown of a failed/disconnected device or right before resetting the chip (EdgeTPU.open()):
  on a healthy stick that will run another program, call `flush(tpu)` instead so the chip finishes the begun program."""
  with _AHEAD_LOCK:
    ahead = _AHEAD.pop(id(tpu), None)
  if ahead is None: return False
  if ahead[4]() is not tpu: return False
  batch, pend = ahead[0], ahead[1]
  owned = ahead[5] if len(ahead) > 5 else False
  try:
    if hasattr(batch, "abandon"): batch.abandon(pend)
    else: batch.end(pend)
  except Exception: pass
  finally:
    if not owned:
      try: batch.close()
      except Exception: pass
  return True

def pending(tpu:EdgeTPU, exe:Executable|None=None) -> bool:
  """is a program begun on this stick, its first chunk sent ahead ? exe given: is it that one ?"""
  with _AHEAD_LOCK:
    ahead = _AHEAD.get(id(tpu))
  return ahead is not None and ahead[4]() is tpu and (exe is None or ahead[3] is exe)

def _zeros(exe:Executable) -> bytes: return bytes(sum(h.size for h in exe.hints if h.kind == "dma" and h.direction == "INFEED" and h.desc == "INPUT"))

def flush(tpu:EdgeTPU) -> bool:
  """the program whose first chunk was sent ahead (prefetch) is finished, on zero inputs, if there is one: a program begun has
  to be completed before any other word reaches the stick, or the chip reads the next program's words as the end of that one
  and stops answering (4 December 2026: a story, then another benchmark, in one process; the model finishes its own,
  stories_chip.Chip._flush). run_executable calls it. -> whether there was one"""
  ahead = _take(tpu, attend=False)
  if ahead is None: return False
  _executer(tpu, ahead[3], _zeros(ahead[3]), ahead[3].parameters, None, ahead)
  return True

def run_executable(tpu:EdgeTPU, exe:Executable, inputs:bytes=b"", parameters:bytes|None=None, bitstreams:list[bytes]|None=None,
                   prefetched:bool=False) -> bytes:
  """prefetched: the first instruction chunk was already sent (prefetch()) and is not sent again; it may still be on its way: the
  call's own transfers are queued behind it (_executer). A program sent ahead that is not this one is finished first, on zeros"""
  en_avant = None
  if prefetched:
    ahead = _take(tpu, attend=False)
    if ahead is not None and ahead[3] is not exe:       # another program was begun: finished first, and this one's chunk sent
      _executer(tpu, ahead[3], _zeros(ahead[3]), ahead[3].parameters, None, ahead)
    else: en_avant = ahead                               # this program's chunk (None: nothing was sent ahead: it goes with the call)
  elif _AHEAD.get(id(tpu)) is not None: flush(tpu)
  return _executer(tpu, exe, inputs, exe.parameters if parameters is None else parameters, bitstreams, en_avant)

def _out_ops(buf:bytes|memoryview) -> list[tuple[int, bytes|memoryview]]:
  if len(buf) <= OUT_CHUNK: return [(EP_OUT, buf)]
  return [(EP_OUT, buf[off:off + OUT_CHUNK]) for off in range(0, len(buf), OUT_CHUNK)]

def _chunk_ops(chunks:tuple[bytes, ...]) -> list[tuple[int, bytes]]:
  return [(EP_OUT, c) for c in chunks]

def _out_len(op) -> int:
  d = op[1]
  return len(d[0]) + len(d[1]) if isinstance(d, tuple) else len(d)

def _executer(tpu:EdgeTPU, exe:Executable, inputs:bytes, params:bytes|None, bitstreams:list[bytes]|None, en_avant:tuple|None) -> bytes:
  """the program on the stick, its hints followed. en_avant: what was kept of the chunk sent ahead (_take, not attended), maybe
  still on its way: the call's first lot is submitted behind it on the same pipe (first in, first out: the lot's inputs and next
  chunk cannot reach the chip before it), then the chunk is waited for, then the lot: the chip gets its inputs as soon as it has
  the chunk, whoever is awake"""
  prefetched = en_avant is not None
  plan = _async_plan(exe) if ASYNC else False
  tpu_idx = getattr(tpu, "index", 0)
  if plan:
    # the hints in segments: OUTs (instructions, inputs, parameters), then the INs (outputs, events) due before the next OUT.
    # within a segment every bulk IN is queued before the OUTs (fully overlapped usb). A segment's OUTs may only start once all
    # earlier INs completed: in single-endpoint mode a bulk-out can block a pending bulk-in until the device deadlocks
    # (libedgetpu usb_driver.cc enforces the same rule; programs with interleaved input/output DMAs hang without it)
    wbss_ops = _prewrapped_bss_ops(exe) if bitstreams is None else None
    wparams_ops = _prewrapped_params_ops(exe, params) if params is not None else None
    out = []
    k = 0                                     # the INPUT hints, in order
    for out_specs, ins, ev_tags, in_bytes in plan:
      outs = []
      out_bytes = 0
      for kind, a, sz, hdr in out_specs:
        if kind == "inst":
          if prefetched:
            prefetched = False                                # the chunk sent ahead: not sent again
          elif wbss_ops is not None:
            ops_i, n_i = wbss_ops[a]
            outs.extend(ops_i)
            out_bytes += n_i
          else:
            buf = struct.pack("<II", len(bitstreams[a]), TAG_INSTRUCTIONS) + bitstreams[a]
            outs.extend(_out_ops(buf))
            out_bytes += len(buf)
        elif kind == "in":
          data = _input_data(inputs, k, a, sz); k += 1
          if 8 + sz <= OUT_CHUNK:
            outs.append((EP_OUT, (hdr, data)))
          else:
            # Split large inputs (> 1 MB, e.g. 640x640x3 = 1.23 MB) into <= OUT_CHUNK transfers for libusb/usbfs safety.
            first = OUT_CHUNK - 8
            mv = memoryview(data).cast("B")
            outs.append((EP_OUT, (hdr, mv[:first])))
            for off in range(first, sz, OUT_CHUNK):
              outs.append((EP_OUT, mv[off:off + OUT_CHUNK]))
          out_bytes += 8 + sz
        else:
          ops_p, n_p = wparams_ops[(a, sz)]
          outs.extend(ops_p)
          out_bytes += n_p
      if en_avant is not None:
        lot = None
        try:
          lot = tpu.batch.begin(ins + outs)                  # behind the chunk: one pipe, first in first out
          _attendre(en_avant, tpu)                           # the chunk's write: over before this lot's first OUT can go
        except RuntimeError as e:
          if lot is not None: tpu.batch.abandon(lot)         # nobody will wait for this lot: its requests are cancelled
          from coral.device import mark_hung
          mark_hung(f"{exe.type} {exe.name!r}: {e}", tpu_idx)
          raise
        except BaseException:
          if lot is not None: tpu.batch.abandon(lot)
          raise
        en_avant = None
        try: res = tpu.batch.end(lot)
        except RuntimeError as e:
          from coral.device import mark_hung
          mark_hung(f"{exe.type} {exe.name!r}: {e}", tpu_idx)
          raise
      elif out_bytes > ASYNC_OUT_MAX and ins and hasattr(tpu.usb, "bulk_out"):
        # Large streamed segment (e.g. EfficientDet-Lite3x 15.6 MB IN / 12 MB OUT, Inception v3/v4 18-38 MB):
        # keep all INs posted on a dedicated async batch so the device output FIFO never deadlocks, while pushing
        # OUTs sequentially in <= OUT_CHUNK pieces to avoid overflowing the Linux xhci transfer ring (ENOMEM).
        in_batch = None
        in_lot = None
        try:
          cls = type(tpu.batch)
          in_batch = cls(tpu.usb, max(len(ins), 1))
          in_lot = in_batch.begin(ins)
          for _, payload in outs:
            if isinstance(payload, tuple):
              hdr_p, body_p = payload
              buf_p = hdr_p + (body_p if isinstance(body_p, bytes) else bytes(body_p))
              tpu.usb.bulk_out(EP_OUT, buf_p)
            else:
              tpu.usb.bulk_out(EP_OUT, payload)
          res = in_batch.end(in_lot)
          in_lot = None
        except RuntimeError as e:
          from coral.device import mark_hung
          mark_hung(f"{exe.type} {exe.name!r}: {e}", tpu_idx)
          raise
        finally:
          if in_batch is not None:
            if in_lot is not None:
              try: in_batch.abandon(in_lot)
              except Exception: pass
            in_batch.close()
      else:
        try: res = tpu.batch.run(ins + outs)
        except RuntimeError as e:
          from coral.device import mark_hung
          mark_hung(f"{exe.type} {exe.name!r}: {e}", tpu_idx)
          raise
      for (ep, _), want_tag, r in zip(ins, ev_tags, res):
        if ep == EP_DATA_IN: out.append(r)
        elif len(r) != 16 or (r[12] & 0xF) != want_tag:
          from coral.device import mark_hung
          msg = f"{exe.type} {exe.name!r}: expected interrupt tag {want_tag}, got {r.hex()}"
          mark_hung(msg, tpu_idx)
          raise RuntimeError(msg)
      TRAFFIC["to_device"] += out_bytes
      TRAFFIC["from_device"] += in_bytes
    return out[0] if len(out) == 1 else b"".join(out)
  if en_avant is not None: _attendre(en_avant, tpu)           # a program of the other path: its chunk is waited for first
  bss = [b.data for b in exe.bitstreams] if bitstreams is None else bitstreams
  out, st = bytearray(), time.perf_counter()
  k, scratch = 0, bytearray(exe.scratch_size)     # a streamed program's activations that come back and go in again (no tag of their own)
  try:
    for h in exe.hints:
      if h.kind == "instruction":
        tpu.send(TAG_INSTRUCTIONS, bss[h.chunk]); TRAFFIC["to_device"] += 8 + len(bss[h.chunk])
      elif h.kind == "dma" and h.direction == "INFEED":
        if h.desc == "INPUT":
          tpu.send(TAG_INPUT, _input_data(inputs, k, h.offset, h.size)); k += 1; TRAFFIC["to_device"] += 8 + h.size
        elif h.desc == "PARAMETER":
          tpu.send(TAG_PARAMETERS, params[h.offset:h.offset+h.size]); TRAFFIC["to_device"] += 8 + h.size
        elif h.desc == "SCRATCH":            # the USB protocol has no scratch tag (usb_ml_commands.h): it goes as an input
          assert h.offset + h.size <= len(scratch), f"SCRATCH infeed {h.offset}+{h.size} over {len(scratch)}"
          tpu.send(TAG_INPUT, scratch[h.offset:h.offset+h.size]); TRAFFIC["to_device"] += 8 + h.size
        else: raise NotImplementedError(f"infeed {h}")
      elif h.kind == "dma" and h.direction == "OUTFEED":
        piece = tpu.read_output(h.size); TRAFFIC["from_device"] += h.size
        if h.desc == "SCRATCH":
          assert h.offset + h.size <= len(scratch), f"SCRATCH outfeed {h.offset}+{h.size} over {len(scratch)}"
          scratch[h.offset:h.offset+h.size] = piece
        else: out += piece
      elif h.kind == "interrupt":
        tag, _, _ = tpu.read_event()
        assert tag == TAG_INT0 + h.interrupt, f"expected interrupt {h.interrupt}, got tag {tag}"
      elif h.kind == "fence": pass
      else: raise NotImplementedError(f"hint {h}")
  except RuntimeError as e:
    from coral.device import mark_hung
    mark_hung(f"{exe.type} {exe.name!r}: {e}", tpu_idx)
    raise
  if DEBUG >= 2: print(f"ran {exe.type} {exe.name!r} in {(time.perf_counter()-st)*1e3:.2f} ms")
  return bytes(out)

class Model:
  """an *_edgetpu.tflite with one edgetpu custom op: caches parameters once, then runs inferences"""
  def __init__(self, tpu:EdgeTPU, exes:list[Executable]):
    self.tpu = tpu
    self.caching = [e for e in exes if e.type == "PARAMETER_CACHING"]
    self.infer = [e for e in exes if e.type != "PARAMETER_CACHING"]
    assert len(self.infer) == 1, f"expected one inference executable, got {[e.type for e in exes]}"

  def __call__(self, inputs:bytes) -> bytes:
    exe = self.infer[0]
    if self.caching and getattr(self.tpu, "cached_token", None) != exe.caching_token:
      for pc in self.caching: run_executable(self.tpu, pc)
      self.tpu.cached_token = exe.caching_token
    return run_executable(self.tpu, exe, inputs)
