# run DarwiNN executables on the Edge TPU by following the compiler's DMA hints
from __future__ import annotations
import os, struct, time, weakref
from coral.debug import DEBUG
from coral.device import (EdgeTPU, TAG_INSTRUCTIONS, TAG_INPUT, TAG_PARAMETERS, TAG_INT0, EP_OUT, EP_DATA_IN, EP_EVENT_IN,
                          ep_out, packet)
from coral.executable import Executable

ASYNC = int(os.getenv("CORAL_ASYNC", "1"))     # 0: one blocking transfer at a time, the path of programs with other hints (fences)
TRAFFIC = {"to_device": 0, "from_device": 0}   # bytes over usb, for the stats

def _prewrapped_bss(tpu, exe:Executable) -> list[bytes]:
  """the instruction chunks as they go on the wire (coral.device.packet): a copy with its header a chunk where the firmware has a
  single endpoint, the chunk itself where it has several (nothing to wrap)"""
  multi = bool(getattr(tpu, "multi", False))
  cache = getattr(exe, "_rt_bss", None)
  if cache is None or cache[0] is not exe.bitstreams or cache[1] != multi:
    wrapped = [packet(tpu, TAG_INSTRUCTIONS, b.data) for b in exe.bitstreams]
    exe._rt_bss = (exe.bitstreams, multi, wrapped)
    return wrapped
  return cache[2]

def _prewrapped_params(tpu, exe:Executable, params:bytes) -> dict[tuple[int, int], bytes]:
  # Only cache immutable bytes for execution executables (small streamed constants); avoid pinning a second copy of 6-8 MB
  # PARAMETER_CACHING blobs or serving stale data when a mutable bytearray/memoryview is reused by a caller.
  cacheable = isinstance(params, bytes) and exe.type != "PARAMETER_CACHING"
  multi = bool(getattr(tpu, "multi", False))
  cache = getattr(exe, "_rt_params", None) if cacheable else None
  if cache is None or cache[0] is not params or cache[1] != multi:
    wrapped = {}
    for h in exe.hints:
      if h.kind == "dma" and h.direction == "INFEED" and h.desc == "PARAMETER":
        data = params[h.offset:h.offset+h.size]
        assert len(data) == h.size, f"{h.desc} has {len(data)} bytes, the program expects {h.size}"
        wrapped[(h.offset, h.size)] = packet(tpu, TAG_PARAMETERS, bytes(data))
    if cacheable: exe._rt_params = (params, multi, wrapped)
    return wrapped
  return cache[2]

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
  res = tuple((tuple(o), list(i), tuple(e), sum(n for ep, n in i if ep == EP_DATA_IN)) for o, i, e in segs)
  exe._rt_plan = (exe.hints, res)
  return res

def prepare(exe:Executable, tpu:EdgeTPU|None=None) -> None:
  """what every run of this program needs and the runtime keeps on it: its plan (async or not) and its instruction chunks with
  their headers (those of the single-endpoint firmware when no stick is given: with the other they are not wrapped at all).
  run_executable and prefetch do it at a program's first call; a language model has one program a position, each used once a
  story: done in the call, it cost 0.08 ms a token (5 December 2026, on the stick: 0.01 the plan, 0.07 the 311 KB wrapped again
  at every position)"""
  _async_plan(exe)
  _prewrapped_bss(tpu, exe)

def _begin(tpu:EdgeTPU, ops:list[tuple[int, bytes]]) -> tuple:
  """a lot of OUTs submitted at once on a batch of its own (the main batch stays the caller's)"""
  cls = type(tpu.batch)
  try: batch = cls(tpu.usb, len(ops))
  except TypeError: batch = cls(tpu.usb)
  return (batch, batch.begin(ops))

def prefetch(tpu:EdgeTPU, exe:Executable) -> int:
  """sends a program's first instruction chunk ahead of its input: the chunk does not depend on the input, and the stick is idle
  while the host works the previous outputs out (a language model's classifier and sampling). The request is submitted here and
  goes on by itself, with no thread (5 December 2026, on the stick: a thread woken to write it began 0.19 ms after the call, and
  the next call waited for its end 0.2 ms a token). The call that follows MUST be
  run_executable(tpu, exe, ..., prefetched=True): a program begun has to be finished. -> the bytes sent"""
  plan = _async_plan(exe)
  if not plan or not plan[0][0] or plan[0][0][0][0] != "inst":
    raise ValueError(f"{exe.name!r}: its first transfer is not an instruction chunk, nothing to send ahead")
  buf = _prewrapped_bss(tpu, exe)[plan[0][0][0][1]]
  if _AHEAD.get(id(tpu)) is not None: flush(tpu)          # a program begun is finished before another's first chunk
  batch, pending = _begin(tpu, [(ep_out(tpu, TAG_INSTRUCTIONS), buf)])
  _AHEAD[id(tpu)] = (batch, pending, 1, exe, weakref.ref(tpu))
  TRAFFIC["to_device"] += len(buf)
  return len(buf)

def _queue(tpu:EdgeTPU, exe:Executable) -> tuple:
  """the WHOLE program of the call that follows, submitted behind the lot of the call running (run_executable, suivant): its words
  do not depend on its input, so they go while the chip still works the current one out, and the next call has only its input to
  send. Multi-endpoint firmware only: with a single endpoint they would be a bulk OUT started while the call's bulk INs are
  pending, which deadlocks the device (coral.device, EP_INSTRUCTIONS)"""
  if not getattr(tpu, "multi", False):
    raise ValueError("a program cannot be queued behind a running one with the single-endpoint firmware: its words would be a bulk "
                     "OUT started while the call's bulk INs are pending, and the device deadlocks (the multi-endpoint firmware allows it)")
  if _AHEAD.get(id(tpu)) is not None: raise ValueError("another program is already begun on this stick")
  _async_plan(exe)
  morceaux = _prewrapped_bss(tpu, exe)           # whole chunks: in 32 KiB pieces it was slower still (7 December 2026, session 57)
  ops = [(ep_out(tpu, TAG_INSTRUCTIONS), c) for c in morceaux]
  batch, pending = _begin(tpu, ops)
  _AHEAD[id(tpu)] = (batch, pending, len(_prewrapped_bss(tpu, exe)), exe, weakref.ref(tpu))
  TRAFFIC["to_device"] += sum(len(b) for _, b in ops)
  return _AHEAD[id(tpu)]

_AHEAD: dict[int, tuple] = {}     # id(tpu) -> (the lot of the request, what end() waits for, its instruction chunks, the executable begun, the stick)

def _attendre(ahead:tuple, tpu:EdgeTPU):
  """the request submitted by prefetch() or _queue(): waited for here, once, and its lot closed; a failed write is said to the
  stick that began it, not to the object found later at the same id"""
  batch, pending = ahead[0], ahead[1]
  try: batch.end(pending)
  except RuntimeError:
    if ahead[4]() is tpu: raise                          # this stick's own write failed: said to the caller
  finally: batch.close()

def _take(tpu:EdgeTPU, attend:bool=True):
  """what was kept of the program sent ahead on this stick (None: nothing was); an entry left by another device object, since
  freed, at the same id is dropped: a new EdgeTPU() resets the chip. attend: the chunks are written by now. Not attend: the entry
  is given back while they may still be on their way, for the call to queue its own transfers behind them on the same pipe, then
  to wait for them (_executer; 6 December 2026, on the stick: a call waited 0.17 to 0.42 ms a token for the chunk, then 0.12 ms
  more before its inputs were accepted)"""
  ahead = _AHEAD.pop(id(tpu), None)
  if ahead is None: return None
  if attend or ahead[4]() is not tpu: _attendre(ahead, tpu)
  return ahead if ahead[4]() is tpu else None

def pending(tpu:EdgeTPU, exe:Executable|None=None) -> bool:
  """is a program begun on this stick, its words sent ahead ? exe given: is it that one ?"""
  ahead = _AHEAD.get(id(tpu))
  return ahead is not None and ahead[4]() is tpu and (exe is None or ahead[3] is exe)

def _zeros(exe:Executable) -> bytes: return bytes(sum(h.size for h in exe.hints if h.kind == "dma" and h.direction == "INFEED" and h.desc == "INPUT"))

def flush(tpu:EdgeTPU) -> bool:
  """the program whose words were sent ahead (prefetch, or a program queued behind the last call) is finished, on zero inputs, if
  there is one: a program begun has to be completed before any other word reaches the stick, or the chip reads the next program's
  words as the end of that one and stops answering (4 December 2026: a story, then another benchmark, in one process; the model
  finishes its own, stories_chip.Chip._flush). run_executable calls it. -> whether there was one"""
  ahead = _take(tpu, attend=False)
  if ahead is None: return False
  _executer(tpu, ahead[3], _zeros(ahead[3]), ahead[3].parameters, None, ahead, None)
  return True

def run_executable(tpu:EdgeTPU, exe:Executable, inputs:bytes=b"", parameters:bytes|None=None, bitstreams:list[bytes]|None=None,
                   prefetched:bool=False, suivant:Executable|None=None) -> bytes:
  """prefetched: the first instruction chunk was already sent (prefetch()) and is not sent again; it may still be on its way: the
  call's own transfers are queued behind it (_executer). A program sent ahead that is not this one is finished first, on zeros.
  suivant: the program of the call that follows, if its words do not depend on this call's output: all of them are written behind
  this call's transfers, while the chip works (multi-endpoint firmware only, coral.runtime._queue); that call is then
  run_executable(tpu, suivant, ..., prefetched=True)"""
  en_avant = None
  if prefetched:
    ahead = _take(tpu, attend=False)
    if ahead is not None and ahead[3] is not exe:       # another program was begun: finished first, and this one's chunk sent
      _executer(tpu, ahead[3], _zeros(ahead[3]), ahead[3].parameters, None, ahead, None)
    else: en_avant = ahead                               # this program's words (None: nothing was sent ahead: they go with the call)
  elif _AHEAD.get(id(tpu)) is not None: flush(tpu)
  return _executer(tpu, exe, inputs, exe.parameters if parameters is None else parameters, bitstreams, en_avant, suivant)

def _executer(tpu:EdgeTPU, exe:Executable, inputs:bytes, params:bytes|None, bitstreams:list[bytes]|None, en_avant:tuple|None,
              suivant:Executable|None) -> bytes:
  """the program on the stick, its hints followed. en_avant: what was kept of the words sent ahead (_take, not attended), maybe
  still on their way: the call's first lot is submitted behind them on the same pipe (first in, first out: the lot's inputs and
  next chunks cannot reach the chip before them), then they are waited for, then the lot: the chip gets its inputs as soon as it
  has the words, whoever is awake. suivant: queued behind the last segment's lot"""
  if suivant is not None and not getattr(tpu, "multi", False):
    raise ValueError("suivant needs the multi-endpoint firmware: with a single endpoint its words would start while the call's bulk INs are pending (the device deadlocks)")
  multi = bool(getattr(tpu, "multi", False))
  skip = (en_avant[2] or 1) if en_avant is not None else 0   # the instruction chunks already sent ahead
  plan = _async_plan(exe) if ASYNC else False
  if plan:
    # the hints in segments: OUTs (instructions, inputs, parameters), then the INs (outputs, events) due before the next OUT.
    # within a segment every bulk IN is queued before the OUTs (fully overlapped usb). A segment's OUTs may only start once all
    # earlier INs completed: in single-endpoint mode a bulk-out can block a pending bulk-in until the device deadlocks
    # (libedgetpu usb_driver.cc enforces the same rule; programs with interleaved input/output DMAs hang without it)
    bss = [b.data for b in exe.bitstreams] if bitstreams is None else bitstreams
    wparams = _prewrapped_params(tpu, exe, params) if params is not None else None
    out = []
    k = 0                                     # the INPUT hints, in order
    for n_seg, (out_specs, ins, ev_tags, in_bytes) in enumerate(plan):
      outs = []
      out_bytes = 0
      for kind, a, sz, hdr in out_specs:
        if kind == "inst":
          if skip: skip -= 1                                # sent ahead: not sent again
          else:
            buf = packet(tpu, TAG_INSTRUCTIONS, bss[a])
            outs.append((ep_out(tpu, TAG_INSTRUCTIONS), buf))
            out_bytes += len(buf)
        elif kind == "in":
          data = _input_data(inputs, k, a, sz); k += 1
          outs.append((ep_out(tpu, TAG_INPUT), bytes(data) if multi else (hdr, data)))
          out_bytes += len(hdr) + sz
        else:
          buf = wparams[(a, sz)]
          outs.append((ep_out(tpu, TAG_PARAMETERS), buf))
          out_bytes += len(buf)
      erreur = None
      if en_avant is not None:
        lot = None
        try:
          lot = tpu.batch.begin(ins + outs)                  # behind the words sent ahead: one pipe, first in first out
          if suivant is not None and n_seg == len(plan) - 1:
            # right behind this lot, BEFORE the words sent ahead are waited for: the next program goes in while the chip runs
            # this one and makes room in its instruction queue (7 December 2026: queued after the wait, it only left 0.2 ms
            # before the call's end and gained nothing)
            try: _queue(tpu, suivant)
            except RuntimeError as e: erreur = e              # said after the call: this lot is on its way and has to be ended
            suivant = None
          _attendre(en_avant, tpu)                           # the words sent ahead: their write is reaped before the lot's is
        except BaseException:
          if lot is not None: tpu.batch.abandon(lot)         # nobody will wait for this lot: its requests are cancelled
          raise
        en_avant = None
      elif suivant is not None and n_seg == len(plan) - 1:
        lot = tpu.batch.begin(ins + outs)                    # submitted before the next program is queued behind it
      else:
        try: res = tpu.batch.run(ins + outs)
        except RuntimeError as e:
          from coral.device import mark_hung
          mark_hung(f"{exe.type} {exe.name!r}: {e}")
          raise
        lot = None
      if suivant is not None and n_seg == len(plan) - 1:      # a lot with no words ahead: the next program goes behind it
        try: _queue(tpu, suivant)
        except RuntimeError as e: erreur = e
        suivant = None
      if lot is not None:
        try: res = tpu.batch.end(lot)
        except RuntimeError as e:
          from coral.device import mark_hung
          mark_hung(f"{exe.type} {exe.name!r}: {e}")
          raise
      if erreur is not None: raise erreur
      for (ep, _), want_tag, r in zip(ins, ev_tags, res):
        if ep == EP_DATA_IN: out.append(r)
        elif len(r) != 16 or (r[12] & 0xF) != want_tag:
          from coral.device import mark_hung
          msg = f"{exe.type} {exe.name!r}: expected interrupt tag {want_tag}, got {r.hex()}"
          mark_hung(msg)
          raise RuntimeError(msg)
      TRAFFIC["to_device"] += out_bytes
      TRAFFIC["from_device"] += in_bytes
    return out[0] if len(out) == 1 else b"".join(out)
  if en_avant is not None: _attendre(en_avant, tpu)           # a program of the other path: its words are waited for first
  if suivant is not None: raise ValueError("suivant needs the asynchronous path")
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
    mark_hung(f"{exe.type} {exe.name!r}: {e}")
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
