# the model and the llama2.c export of train\train_model.py, against two references, all of it on the processor: no stick
# is needed, this runs anywhere (GitHub Actions runs it at every push):
#   - tinygrad running the same weights (what runs on the stick, through llm_reborn): the logits must agree;
#   - the checkpoint in llama2.c's .pt form, when stories15M.pt is next to the repository: the same logits as the .bin.
#   The stick's tokenizer against Hugging Face's, and the calibration text, are checked too.
#   .venv\Scripts\python train\check_model.py
import os, pathlib, subprocess, sys, tempfile, importlib.util
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "tinycoral" / "tinygrad-src"))
os.environ["DEV"] = "CPU"                                         # the reference runs on the processor, whatever the machine defaults to
import numpy as np, torch
import llm_reborn as lr
import train_model as tm

ok = True
def check(nom:str, good:bool, detail:str=""):
  global ok
  ok &= bool(good); print(f"{'PASS' if good else 'FAIL'}  {nom}" + (f": {detail}" if detail else ""), flush=True)

def dernieres(modele, toks:list[int]) -> np.ndarray:
  """the logits for the token after toks"""
  with torch.no_grad(): return modele(torch.tensor([toks], dtype=torch.long))[0, -1].float().numpy()

if __name__ == "__main__":
  for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8", errors="replace")
  ck = HERE / "tinycoral" / "models" / "stories15M.bin"
  if not ck.exists(): sys.exit(f"no {ck}: setup.cmd or get_models.py brings it")
  cfg, w = lr.load_checkpoint(ck)
  def neuf(): return tm.Model(cfg["dim"], cfg["hidden_dim"], cfg["n_layers"], cfg["n_heads"], cfg["n_kv_heads"], cfg["vocab_size"], cfg["max_context"])
  modele = neuf()
  tm.lire_bin(ck, modele)
  tok = lr.Tokenizer(HERE / "tinycoral" / "models" / "tokenizer.bin", cfg["vocab_size"])
  toks = tok.encode("Once upon a time, there was a little girl named Lily. She loved")
  check("the TinyStories checkpoint, read by this code, goes on like TinyStories", tok.decode(toks[-1], int(dernieres(modele, toks).argmax())) in (" to", " outside", " playing", " play"),
        f"after {tok.decode(toks[-3], toks[-1])!r} it proposes {tok.decode(toks[-1], int(dernieres(modele, toks).argmax()))!r}")
  from tinygrad import nn, Tensor
  lr.use_compiler()
  ref = lr.build(cfg, w, nn.Linear, jit=False)(Tensor([toks]), 0, float("nan"), 0, 0.8, 0.0, 0.0).numpy()[0, -1]
  ecart = float(np.abs(dernieres(modele, toks) - ref).max())
  check("against tinygrad on the same weights: the same logits", ecart < 0.05, f"largest gap {ecart:.4f} over {len(toks)} tokens")
  # the tokenizer the stick reads, against the Llama-2 tokenizer of Hugging Face on the same texts: encode() is llama2.c's
  # algorithm, and decode() must give the text back, accents, byte tokens and all
  textes = ["Once upon a time, there was a little girl named Lily. She loved to play outside.",
            "Elle adorait jouer dehors, près du vieux chêne ; l'été, ça sentait la lavande…",
            "Où sont les échelles ? « Ici », répondit-il — sèchement.",
            "Découvrez la sélection de sandales à lanières, du 36 au 45 !",
            "Chapô : des bottines en cuir à 79,99 € — livraison gratuite dès 60 € d'achat.",
            "The quick brown fox jumps over 123,456 lazy dogs (twice).",
            "Tabs\tand\nnewlines   and  double spaces.",
            "œuf, cœur, àge, île, Être, günter, señior, naïve, čaj, Пушкин, 日本語, 🎉🥿",
            "aaaa bbbbb cccccc"]
  tjs = HERE / "tinycoral" / "models" / "llama2-tokenizer.json"
  if tjs.exists():
    from tokenizers import Tokenizer
    ht = Tokenizer.from_file(str(tjs))
    memes = sum(tok.encode(t) == [1] + ht.encode(t, add_special_tokens=False).ids for t in textes)
    recoures = sum("".join(tok.decode(a, b) for a, b in zip(tok.encode(t)[:-1], tok.encode(t)[1:])) == t for t in textes)
    check("the stick's tokenizer against Hugging Face's Llama-2, on English and French", memes == len(textes),
          f"{memes} of {len(textes)} texts give the same tokens, {sum(len(tok.encode(t)) for t in textes)} tokens")
    check("decoded again, the same texts", recoures == len(textes), f"{recoures} of {len(textes)}")
  else: print("INFO  no llama2-tokenizer.json: the tokenizer not compared (get_models.py brings it)")
  # coral.runtime: a program whose first chunk went ahead (prefetch) is finished before any other word reaches the stick
  import struct, types
  from coral import runtime as RT
  from coral.device import TAG_INSTRUCTIONS, TAG_PARAMETERS, TAG_INPUT, TAG_INT0, EP_OUT, EP_DATA_IN, EP_EVENT_IN
  from coral.codegen import attention as A
  class FakeChip:
    """what the chip sees: a program begun by its first chunk and not completed (its interrupt not read) hangs on any other chunk"""
    def __init__(self): self.log, self.begun, self.abandons = [], None, 0
    def takes(self, op) -> None:
      ep, data = op
      if ep != EP_OUT: return
      if isinstance(data, tuple): kind, n = "input", len(data[1])
      else:
        n, tag = struct.unpack_from("<II", data); kind = {TAG_INSTRUCTIONS: "inst", TAG_PARAMETERS: "param"}.get(tag, "other")
      if kind == "inst":
        if self.begun is not None: raise RuntimeError(f"the chip would hang: a chunk behind the program of {self.begun} bytes, begun")
        self.begun = n
      self.log.append((kind, n))
  class FakeBatch:
    def __init__(self, chip, n=0): self.chip = chip
    def begin(self, ops): return self.run(ops)               # submitted here: the fake chip takes it at once, the reads are answered
    def end(self, p): return p
    def abandon(self, p): self.chip.abandons += 1
    def close(self): pass
    def run(self, ops):
      for op in ops:
        if op[0] == EP_OUT: self.chip.takes(op)
      out = []
      for ep, n in ops:
        if ep == EP_DATA_IN: out.append(bytes(n))
        elif ep == EP_EVENT_IN: out.append(bytes(12) + bytes([TAG_INT0 & 0xF]) + bytes(3)); self.chip.begun = None       # completed
      return out
  def program(P:int):
    prog, io = A.gen_attention(P)
    return A.attention_executable(prog, P, io), A.attention_inputs(np.zeros(288, np.uint8), np.zeros((P, 288), np.uint8), np.zeros((P, 288), np.uint8))
  ea, da, eb, db = program(1) + program(2)
  in_a, in_b = [("input", 864)], [("input", 1440)]       # q | K | V: hints that follow each other at contiguous offsets, ONE packet
  inst = lambda e: ("inst", len(e.bitstreams[0].data))
  la, lb = [inst(ea)] + in_a, [inst(eb)] + in_b
  chip, tpu = FakeChip(), type("Tpu", (), {})()         # a plain object: the runtime keeps a weak reference to the stick
  tpu.usb, tpu.batch = chip, FakeBatch(chip)
  RT.prefetch(tpu, ea); RT.prefetch(tpu, eb)    # B asked for while A is begun: A is finished first
  ok_a = chip.log == la + [inst(eb)] and RT.pending(tpu, eb) and not RT.pending(tpu, ea)
  ok_b = len(RT.run_executable(tpu, eb, db, prefetched=True)) == 288 and chip.log == la + lb and not RT.pending(tpu)  # B, its chunk on the stick
  RT.prefetch(tpu, ea)
  ok_c = len(RT.run_executable(tpu, eb, db)) == 288 and chip.log == la + lb + la + lb and not RT.pending(tpu) and not RT.flush(tpu)
  check("a program sent ahead is finished before any other word reaches the stick (coral.runtime.flush): 3 ways, on a chip that hangs otherwise",
        ok_a and ok_b and ok_c, f"{chip.log}")
  # the request submitted by prefetch() is waited for by the call that follows: its failure is said once, to the stick that began it;
  # an entry left by a stick since freed, at the same id, is dropped (a new EdgeTPU() resets the chip)
  class FailedBatch(FakeBatch):
    def end(self, ops): raise RuntimeError("transfer on ep 0x1 failed: said in testing")
  chip7 = FakeChip(); tpu7 = type("Tpu", (), {})(); tpu7.usb, tpu7.batch = chip7, FailedBatch(chip7)
  RT.prefetch(tpu7, eb); said = False
  try: RT.run_executable(tpu7, eb, db, prefetched=True)
  except RuntimeError as e: said = "said in testing" in str(e)
  import weakref
  dead = type("Stick", (), {})(); ref = weakref.ref(dead); del dead
  tpu8 = type("Tpu", (), {})(); tpu8.usb, tpu8.batch = FakeChip(), FakeBatch
  RT._AHEAD[id(tpu8)] = (FailedBatch(tpu8.usb, 1), None, None, eb, ref)
  check("a request sent ahead that failed is said once, to the call that waited for it (coral.runtime._take); the entry of a stick since freed is dropped",
        said and id(tpu7) not in RT._AHEAD and not RT.flush(tpu8) and not RT._AHEAD, f"{said} {RT._AHEAD}")
  # the call queues its own transfers behind the chunk sent ahead without waiting for it (coral.runtime._take, _executer): on one
  # pipe first in is first out, so the lot is submitted, then the chunk waited for, then the lot; a failed write abandons the lot
  # and is said once; nothing sent ahead: the chunk goes with the call
  SUIVI = []
  class LotSuivi(FakeBatch):
    def __init__(self, chip, n=0): super().__init__(chip, n); self.role = "avance" if n == 1 else "appel"
    def begin(self, ops): SUIVI.append((self.role, "soumis")); return super().begin(ops)
    def end(self, p): SUIVI.append((self.role, "attendu")); return super().end(p)
    def abandon(self, p): SUIVI.append((self.role, "abandonné")); super().abandon(p)
  chip10 = FakeChip(); tpu10 = type("Tpu", (), {})(); tpu10.usb, tpu10.batch = chip10, LotSuivi(chip10)
  RT.prefetch(tpu10, eb); SUIVI.clear()
  out10 = RT.run_executable(tpu10, eb, db, prefetched=True)
  ordre = list(SUIVI); SUIVI.clear()
  RT.run_executable(tpu10, eb, db, prefetched=True)          # nothing sent ahead: the chunk goes with the call, nothing is waited for
  sans = list(SUIVI)
  class LotRompu(LotSuivi):
    def end(self, p):
      r = super().end(p)
      if self.role == "avance": raise RuntimeError("transfer on ep 0x1 failed: said in testing")
      return r
  chip11 = FakeChip(); tpu11 = type("Tpu", (), {})(); tpu11.usb, tpu11.batch = chip11, LotRompu(chip11)
  RT.prefetch(tpu11, eb); SUIVI.clear(); dit = False
  try: RT.run_executable(tpu11, eb, db, prefetched=True)
  except RuntimeError as e: dit = "said in testing" in str(e)
  check("the call's transfers are queued behind the chunk sent ahead without waiting for it, then the chunk is waited for, then the lot; "
        "a failed write abandons the lot and is said once; nothing sent ahead: the chunk goes with the call (coral.runtime._executer)",
        ordre == [("appel", "soumis"), ("avance", "attendu"), ("appel", "attendu")] and len(out10) == 288
        and sans == [] and chip10.log == lb + lb            # nothing sent ahead: one run(), nothing waited for
        and dit and SUIVI == [("appel", "soumis"), ("avance", "attendu"), ("appel", "abandonné")] and chip11.abandons == 1 and not RT._AHEAD,
        f"{ordre} {sans} {SUIVI} {chip10.log} {dit}")
  # inputs go in ONE packet only when their hints follow each other and their offsets are contiguous (coral.runtime._async_plan; the
  # chip's input path is a byte ring, a packet costs 40 to 50 us): a hole in the host buffer, an instruction or an output between two,
  # or two input tensors (their hints all say offset 0: a list on the host) keep them apart
  import copy
  from coral.executable import Hint
  I = lambda off, n: Hint("dma", "INFEED", "INPUT", "x", off, n)
  def plan(*hs):
    e = copy.copy(ea); e.hints = list(hs)
    p = RT._async_plan(e)
    return [[(k, a, sz) for k, a, sz, _ in seg[0]] for seg in p], [hdr.hex() for seg in p for k, a, sz, hdr in seg[0] if k == "in"]
  pa, ha = plan(I(0, 288), I(288, 288), I(576, 288), I(864, 576))
  pb, _ = plan(I(0, 288), I(288, 576), I(1000, 288))
  pc, _ = plan(I(0, 288), Hint("instruction", "INFEED", chunk=1), I(288, 288))
  pd, _ = plan(I(0, 288), I(0, 576))
  pe, _ = plan(I(0, 288), Hint("dma", "OUTFEED", "OUTPUT", "y", 0, 288), I(288, 288))
  check("inputs in one packet when their hints follow each other at contiguous offsets, apart otherwise (coral.runtime._async_plan)",
        pa == [[("in", 0, 1440)]] and ha == [struct.pack("<II", 1440, TAG_INPUT).hex()]
        and pb == [[("in", 0, 864), ("in", 1000, 288)]] and pc == [[("in", 0, 288), ("inst", 1, 0), ("in", 288, 288)]]
        and pd == [[("in", 0, 288), ("in", 0, 576)]] and pe == [[("in", 0, 288)], [("in", 288, 288)]], f"{pa} {ha} {pb} {pc} {pd} {pe}")
  # the chunks sent ahead are submitted by the caller and go on by themselves: no thread is started, however many (one woken to write
  # it began 0.19 ms after the call, 5 December 2026 on the stick)
  import threading
  chip6, tpu6 = FakeChip(), type("Tpu", (), {})()
  tpu6.usb, tpu6.batch = chip6, FakeBatch(chip6)
  t0 = {t.ident for t in threading.enumerate()}
  for _ in range(6):
    RT.prefetch(tpu6, eb); RT.flush(tpu6)
  born = [t.name for t in threading.enumerate() if t.ident not in t0]
  check("the chunks sent ahead are submitted by the caller, no thread is started however many (coral.runtime.prefetch)",
        not born and not RT.pending(tpu6) and chip6.log == ([inst(eb)] + in_b) * 6 and not RT._AHEAD, f"{born} {chip6.log[:2]}")
  ec, dc = program(3)
  RT.prepare(ec)
  check("a program's plan and its wrapped instruction chunks are computed once, before its first call (coral.runtime.prepare)",
        getattr(ec, "_rt_plan", None) is not None and getattr(ec, "_rt_bss", None) is not None and RT._async_plan(ec) is RT._async_plan(ec)
        and RT._prewrapped_bss(None, ec) is RT._prewrapped_bss(None, ec)
        and [len(b) for b in RT._prewrapped_bss(None, ec)] == [8 + len(b.data) for b in ec.bitstreams]
        and RT._prewrapped_bss(None, ec)[0][:8] == struct.pack("<II", len(ec.bitstreams[0].data), TAG_INSTRUCTIONS), f"{ec.hints}")
  # the multi-endpoint firmware (coral.device.ep_out and packet, coral.runtime._queue): a stream has its own bulk OUT endpoint and
  # no header; the whole program of the call that follows goes behind the lot of the call running, and that call sends its input
  # alone; refused with a single endpoint (a bulk OUT must not start while the call's bulk INs are pending: the device deadlocks);
  # a program queued that nobody calls is finished on zeros, its words not sent again
  from coral.device import EP_INSTRUCTIONS, EP_INPUT, EP_PARAMETERS
  class FakeMulti(FakeBatch):
    def run(self, ops):
      for ep, data in ops:
        if ep & 0x80: continue
        kind = {EP_INSTRUCTIONS: "inst", EP_INPUT: "input", EP_PARAMETERS: "param"}[ep]
        assert isinstance(data, bytes), "a header where the endpoint tells the streams apart"
        self.chip.log.append((kind, ep, len(data)))
      return [bytes(n) if ep == EP_DATA_IN else bytes(12) + bytes([TAG_INT0 & 0xF]) + bytes(3) for ep, n in ops if ep & 0x80]
  chip12 = FakeChip(); tpu12 = type("Tpu", (), {"multi": True})(); tpu12.usb, tpu12.batch = chip12, FakeMulti(chip12)
  mots = lambda e: [("inst", EP_INSTRUCTIONS, len(b.data)) for b in e.bitstreams]
  entrees = lambda e: [("input", EP_INPUT, sum(h.size for h in e.hints if h.kind == "dma" and h.desc == "INPUT"))]
  RT.run_executable(tpu12, ea, da, suivant=eb)            # A runs, B's whole program goes behind its lot
  apres_a = list(chip12.log)
  RT.run_executable(tpu12, eb, db, prefetched=True)       # B: its input alone, its words are on the stick
  apres_b = list(chip12.log)
  tpu13 = type("Tpu", (), {})(); tpu13.usb, tpu13.batch = FakeChip(), FakeBatch
  refuse = False
  try: RT.run_executable(tpu13, ea, da, suivant=eb)
  except ValueError: refuse = True
  RT.run_executable(tpu12, ea, da, suivant=eb); RT.flush(tpu12)
  check("the multi-endpoint firmware: its own bulk OUT endpoint a stream and no header, the next call's whole program behind the running "
        "call's lot and that call sending its input alone, the program queued and never called finished on zeros, all of it refused "
        "with a single endpoint (coral.device.ep_out, packet; coral.runtime._queue)",
        apres_a == mots(ea) + entrees(ea) + mots(eb) and apres_b == apres_a + entrees(eb) and refuse
        and chip12.log == apres_b + mots(ea) + entrees(ea) + mots(eb) + entrees(eb) and not RT._AHEAD, f"{apres_a} {apres_b} {refuse} {chip12.log}")
  # the USB lot itself (coral.usbwin.AsyncBatch), Windows only, behind a WinUSB that answers at once: begin() submits (the INs first)
  # and returns, end() gives what run() gave; a short read goes on behind the others of its pipe; a request that fails is said by
  # end(), one that never comes is said at its deadline and the others are cancelled; then the model's path on the real lot
  if sys.platform == "win32":
    import ctypes, time
    import coral.usbwin as UW
    VU, ETAT, ANNULE = [], {"court": False, "echec": False, "jamais": False}, []        # what the WinUSB stand-in sees
    def fini(ov, n:int):                                   # what the system does at a request's end: its result in the record, its event set
      o = ctypes.cast(ov, ctypes.POINTER(UW.OVERLAPPED))[0]
      o.Internal, o.InternalHigh = 0, n
      ctypes.windll.kernel32.SetEvent(o.hEvent)
    def faux_write(h, ep, ptr, n, moved, ov):
      VU.append(("out", ep, ctypes.string_at(ptr, n)[:8]))
      if ETAT["jamais"]: ctypes.set_last_error(UW.ERROR_IO_PENDING); ctypes.cast(ov, ctypes.POINTER(UW.OVERLAPPED))[0].Internal = UW.STATUS_PENDING
      elif ETAT["echec"]: ctypes.set_last_error(2)
      else: fini(ov, n); ctypes.set_last_error(UW.ERROR_IO_PENDING)
      return False                                        # pending, as an overlapped transfer is
    def faux_read(h, ep, ptr, n, moved, ov):
      VU.append(("in", ep, n))
      if ETAT["court"]: ETAT["court"] = False; n //= 2
      if ep == EP_EVENT_IN: ctypes.memmove(ptr, bytes(12) + bytes([TAG_INT0 & 0xF]) + bytes(3), 16)
      fini(ov, n); ctypes.set_last_error(UW.ERROR_IO_PENDING)
      return False
    vrai_write, vrai_read = UW._Write, UW._Read
    UW._Write, UW._Read = faux_write, faux_read
    dev = type("Dev", (), {})(); dev.winusb, dev.file = 1, 1
    dev._cancel = lambda h, ep: ANNULE.append(ep)
    lot = UW.AsyncBatch(dev, 8)
    try:
      tete = struct.pack("<II", 8, TAG_PARAMETERS)
      p = lot.begin([(EP_OUT, tete + b"abcdefgh"), (EP_DATA_IN, 8), (EP_EVENT_IN, 16)])
      vu, r = list(VU), lot.end(p)
      ok1 = [(s, ep) for s, ep, _ in vu] == [("in", EP_DATA_IN), ("in", EP_EVENT_IN), ("out", EP_OUT)] and vu[2][2] == tete \
        and r[0] is None and r[1] == bytes(8) and len(r[2]) == 16 and r[2][12] == (TAG_INT0 & 0xF)
      VU.clear(); ETAT["court"] = True
      r = lot.run([(EP_DATA_IN, 8)])
      ok2 = [(s, ep, n) for s, ep, n in VU] == [("in", EP_DATA_IN, 8), ("in", EP_DATA_IN, 4)] and r == [bytes(8)]
      VU.clear(); ETAT["echec"] = True
      try: lot.run([(EP_OUT, b"\x00" * 8)]); echec = ""
      except RuntimeError as e: echec = str(e)
      ETAT["echec"] = False; ANNULE.clear(); t0 = time.perf_counter(); ETAT["jamais"] = True
      try: lot.end(lot.begin([(EP_OUT, b"\x00" * 8), (EP_DATA_IN, 8)], 150)); jamais = ""
      except RuntimeError as e: jamais = str(e)
      ETAT["jamais"] = False
      attente = time.perf_counter() - t0; annule_end = list(ANNULE)
      ANNULE.clear(); t1 = time.perf_counter(); ETAT["jamais"] = True
      lot.abandon(lot.begin([(EP_OUT, b"\x00" * 8)], 150)); ETAT["jamais"] = False    # nobody waits for that lot: said at its deadline, nothing raised
      ok4 = EP_OUT in ANNULE and time.perf_counter() - t1 < 1.5
      # the model's path: the chunk sent ahead is written at prefetch(), the input packet and the reads follow in the call
      VU.clear()
      tpu9 = type("Tpu", (), {})(); tpu9.usb, tpu9.batch = dev, UW.AsyncBatch(dev, 8)
      RT.prefetch(tpu9, eb)
      avant = list(VU); VU.clear()
      out = RT.run_executable(tpu9, eb, db, prefetched=True)
      suite = [(s, ep, n) for s, ep, n in VU]
      ok3 = avant == [("out", EP_OUT, struct.pack("<II", len(eb.bitstreams[0].data), TAG_INSTRUCTIONS))] and len(out) == 288 \
        and suite == [("in", EP_DATA_IN, 288), ("in", EP_EVENT_IN, 16), ("out", EP_OUT, struct.pack("<II", 1440, TAG_INPUT))] and not RT._AHEAD
    finally:
      UW._Write, UW._Read = vrai_write, vrai_read
      lot.close()
    check("the USB lot split into begin() and end(): submitted at begin(), a short read asked again behind, a failed request and one past its "
          "deadline said by end() (the others cancelled), a lot abandoned without a word, the model's chunk sent ahead written at prefetch() "
          "(coral.usbwin.AsyncBatch, Windows)",
          ok1 and ok2 and "ep 0x1" in echec and "no such device" in echec and "timed out" in jamais and attente >= 0.14 and annule_end == [EP_OUT]
          and ok4 and ok3, f"{ok1} {ok2} {echec!r} {jamais!r} {attente * 1e3:.0f} ms {annule_end} abandon {ok4} {avant} {suite}")
  else: print("INFO  the USB lot (coral.usbwin) is Windows only: not checked here")
  # the host's tables (stories_chip.Chip.inputs): the formulas' bytes, at every position, for either quantization
  try:
    import stories_chip
    _sw = stories_chip.LY.load_checkpoint()[1]
  except Exception as e: print(f"INFO  the embedding and rope tables not compared: {e}")
  else:
    _sqm, _sqb = stories_chip.calibration(_sw)
    _chip = stories_chip.Chip.__new__(stories_chip.Chip)
    _chip.w, _chip.qm, _chip.qb, _chip._rope, _chip._xq = _sw, _sqm, _sqb, {}, {}
    _ok, _n = True, 0
    for _t in (1, 2, 500, 5000, _sw["emb"].shape[0] - 1):
      for _pos in (0, 1, 2, 7, 15):
        _q = _chip.quants(_pos + 1)
        _x, _cos, _sin = _chip.inputs(_t, _pos)
        _x[:] = 255; _cos[:] = 0; _sin[:] = 0                 # a caller writing in what it was given changes nothing
        _x, _cos, _sin = _chip.inputs(_t, _pos)
        _x0 = np.clip(np.rint(_sw["emb"][_t] / _q[0]["res"][0]) + _q[0]["res"][1], 0, 255).astype(np.uint8)
        _c0, _s0 = stories_chip.LY.rope_inputs(_pos, _q[0])
        _ok = _ok and np.array_equal(_x, _x0) and _x.dtype == _x0.dtype and np.array_equal(_cos, _c0) and np.array_equal(_sin, _s0); _n += 1
    check("the host's tables (stories_chip.Chip.inputs): the quantized embedding and the rope of a position are the formulas' bytes", _ok, f"{_n} (token, position) pairs")
  with tempfile.TemporaryDirectory() as d:
    out = pathlib.Path(d) / "export.bin"
    tm.ecrire_bin(out, modele)
    check("export has the size of the checkpoint it came from", out.stat().st_size == ck.stat().st_size, f"{out.stat().st_size} bytes")
    autre = neuf()
    tm.lire_bin(out, autre)
    check("written, read again: the same logits", float(np.abs(dernieres(modele, toks) - dernieres(autre, toks)).max()) == 0.0)
  # the average of checkpoints (train\average_models.py): a checkpoint with itself gives it back, so the same logits
  with tempfile.TemporaryDirectory() as d:
    subprocess.run([sys.executable, str(HERE / "train" / "average_models.py"), str(pathlib.Path(d) / "meme.bin"), str(ck), str(ck)],
                   check=True, capture_output=True)
    meme = neuf()
    tm.lire_bin(pathlib.Path(d) / "meme.bin", meme)
    check("the average of a checkpoint with itself: the same logits", float(np.abs(dernieres(modele, toks) - dernieres(meme, toks)).max()) == 0.0)
  pt = next((p for p in (HERE / "stories15M.pt", HERE.parent / "stories15M.pt", HERE.parent / "models" / "stories15M.pt", HERE / "tinycoral" / "models" / "stories15M.pt") if p.is_file()), None)
  if pt:
    ckpt = torch.load(pt, map_location="cpu", weights_only=True)
    etat = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    depuis_pt = neuf()
    manquantes, _ = depuis_pt.load_state_dict(etat, strict=False)
    ecart = float(np.abs(dernieres(depuis_pt, toks) - dernieres(modele, toks)).max())
    check("llama2.c's .pt checkpoint loads into the model: the same logits as the .bin", not [k for k in manquantes if k != "head.weight"] and ecart < 0.05, f"largest gap {ecart:.4f} ({pt})")
  else: print("INFO  no stories15M.pt next to the repository or in tinycoral\\models: the .pt path not tried")
  # the calibration text: what the stick's batch paths are set with for a checkpoint of one's own (no stick needed here)
  with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); mck = d / "model.bin"; mck.write_bytes(b"x")
    check("no file next to the checkpoint: tinycoral's TinyStories text, as it is", lr.calib_text_for(mck) is lr.CALIB)
    f = d / "passages.txt"; f.write_text("First passage.\n\nSecond, on\ntwo lines.\n\n\n|Third.\n", encoding="utf-8")
    lu = lr.calib_text_for(mck, f)
    check("a file of passages: blank lines or | between them, a new line kept inside one", lu == "First passage.|Second, on\ntwo lines.|Third.", repr(lu))
    (d / "model.calib.txt").write_text("Next to the weights.", encoding="utf-8-sig")
    check("the file next to the checkpoint is read when nothing is given, its BOM dropped", lr.calib_text_for(mck) == "Next to the weights.")
    check("the file given wins over the one next to the checkpoint", lr.calib_text_for(mck, f).startswith("First"))
    (d / "vide.calib.txt").write_text(" \n\n", encoding="utf-8")
    try: lr.calib_text_for(d / "vide.bin"); check("a file without a passage is refused", False)
    except ValueError: check("a file without a passage is refused", True)
    (d / "model.tokens.txt").write_text("13 7 13 29934\n", encoding="utf-8-sig")
    check("the list of a checkpoint's tokens is read next to it: ids sorted, each once, its BOM dropped",
          list(lr.tokens_next_to(mck)) == [7, 13, 29934] and lr.tokens_next_to(d / "vide.bin") is None, repr(list(lr.tokens_next_to(mck))))
    g = d / "g.py"
    g.write_bytes(b"a = 1\n"); avant = lr._sources_digest([g]); g.write_bytes(b"a = 2\n")
    check("the cache of the chip programs follows the generator's sources: a file's digest changes with its bytes, the generator's is stable",
          avant != lr._sources_digest([g]) and len(avant) == 12 and lr._generator_digest() == lr._generator_digest())
    from coral.codegen import attention as _A
    cle, reel = lr._programs_key([1, 2], [{}], [{}], False), _A.softmax_words
    try: _A.softmax_words = _A.softmax_words_seq; cle_seq = lr._programs_key([1, 2], [{}], [{}], False)
    finally: _A.softmax_words = reel
    check("... and the softmax the attention is given: another softmax function, another key, the same one again the same key",
          cle != cle_seq and lr._programs_key([1, 2], [{}], [{}], False) == cle and len(cle) == 12)
    tjs = HERE / "tinycoral" / "models" / "llama2-tokenizer.json"
    if tjs.exists():
      from tokenizers import Tokenizer
      ht = Tokenizer.from_file(str(tjs))
      long1, court, long2 = " ".join(["The sun was warm and the sky was blue."] * 8), "Tom had a red ball.", " ".join(["The little dog ran to the gate and barked twice."] * 8)
      jetons = np.concatenate([[1] + ht.encode(t, add_special_tokens=False).ids for t in (long1, court, long2)]).astype(np.uint16)
      sortie = d / "entraine" / "model.calib.txt"; sortie.parent.mkdir()
      passages = tm.ecrire_calib(sortie, jetons, ht, 2, 0)
      check("the trainer draws its passages among the documents of 64 tokens or more, in their text",
            sorted(passages) == sorted([long1, long2]), f"{len(passages)} passages of {min(map(len, passages))} characters or more")
      check("what the trainer wrote is read back as it is, next to model.bin",
            passages == tm.ecrire_calib(sortie, jetons, ht, 2, 0) and sortie.read_text(encoding="utf-8") == "\n\n".join(passages) + "\n"
            and lr.calib_text_for(d / "entraine" / "model.bin") == "|".join(passages))
    else: print("INFO  no llama2-tokenizer.json: the trainer's calibration file not tried")
  # the float twin of the stick's arithmetic (train\quant_twin.py): with nothing on a grid and the norm's epsilon of the float
  # model, it is the model itself (the chip's norm has none: hence the twin's default); and the guide of examples\guide_basic.py
  # forbids what it says
  import quant_twin as qt, types
  with torch.no_grad():
    jumeau = qt.Twin(modele, "chip", [{} for _ in modele.layers], None, weights=False, acts=False, resid=False, eps=1e-5)(torch.tensor([toks]))[0].numpy()
    ecart = float(np.abs(jumeau - modele(torch.tensor([toks]))[0].numpy()).max())
  check("the float twin of the stick's arithmetic, nothing on a grid: the model's logits", ecart < 0.05, f"largest gap {ecart:.5f} over {len(toks)} tokens")
  g = lr.load_guide(HERE / "examples" / "guide_basic.py", types.SimpleNamespace(tok=tok))
  ids = [tok.lookup[p] for p in (b" the", b".", b" cat")]
  p1, p2 = g(ids, "The cat saw the"), g(ids, "The cat sat. The cat sat")
  check("the guide of examples\\guide_basic.py: a word after itself and a sentence already written are forbidden",
        p1[0] == -np.inf and p1[1] == 0 and p2[1] == -np.inf and p2[2] == 0, f"after 'The cat saw the': {p1.tolist()}, after 'The cat sat. The cat sat': {p2.tolist()}")
  # the sample without a guide (TinyLM.pick): the best top_k by argpartition, and no more; at temperature 0 the most likely token
  rg = np.random.default_rng(3); lgr = rg.standard_normal(9615) * 4.0
  r1, r2 = np.random.default_rng(11), np.random.default_rng(11)
  sans_k = lr.TinyLM.pick(lgr, 0, 0.8, r1) == int(np.argmax(lgr / 0.8 + r2.gumbel(size=lgr.size)))
  meilleurs = set(np.argsort(-lgr)[:40].tolist())
  tirages = {lr.TinyLM.pick(lgr, 40, 0.8, np.random.default_rng(i)) for i in range(300)}
  check("without a guide: without top-k the same token as the formula on the whole vocabulary; with top-k 40 every draw is one of the 40 best; at temperature 0 the most likely",
        sans_k and tirages <= meilleurs and lr.TinyLM.pick(lgr, 40, 0.0, r1) == int(np.argmax(lgr)),
        f"{len(tirages)} distinct tokens drawn among the 40 best in 300 draws")
  # the probe of the boot tasks (tools\coral_waiting.py): Windows only; it answers by its exit code and says nothing
  if sys.platform == "win32":
    r = subprocess.run([sys.executable, str(HERE / "tools" / "coral_waiting.py")], capture_output=True, text=True)
    check("the probe of the boot tasks tells whether a Coral waits by its exit code, and says nothing", r.returncode in (0, 1) and not r.stdout and not r.stderr,
          f"code {r.returncode}, output {r.stdout!r} {r.stderr!r}")
  else: print("INFO  not Windows: the probe of the boot tasks not tried")
  # per-row UTF-8 byte-fallback state: interleaved multi-byte sequences in a batch must not corrupt each other
  b0, b1 = bytearray(), bytearray()
  euro = [tok.lookup[f"<0x{x:02X}>".encode()] for x in "€".encode("utf-8")]
  party = [tok.lookup[f"<0x{x:02X}>".encode()] for x in "🎉".encode("utf-8")]
  out0 = tok.decode(1, euro[0], b0)
  out1 = tok.decode(1, party[0], b1) + tok.decode(party[0], party[1], b1)
  out0 += tok.decode(euro[0], euro[1], b0) + tok.decode(euro[1], euro[2], b0)
  out1 += tok.decode(party[1], party[2], b1) + tok.decode(party[2], party[3], b1)
  check("per-row UTF-8 byte fallback does not leak between batch rows", out0 == "€" and out1 == "🎉", f"{ascii(out0)} / {ascii(out1)}")
  # coral_reborn: load_image respects (H, W) on rectangular inputs, and vectorized tensor() matches the tiled layout
  try:
    import coral_reborn as cr
    from PIL import Image
  except ImportError:
    print("INFO  no tflite/pillow: coral_reborn vision checks not tried")
  else:
    with tempfile.TemporaryDirectory() as d:
      impath = pathlib.Path(d) / "rect.png"
      Image.new("RGB", (60, 30), (10, 20, 30)).save(impath)
      arr = cr.load_image(impath, (20, 40))
      check("coral_reborn.load_image takes (H, W) and returns shape (H, W, 3)", arr.shape == (20, 40, 3), str(arr.shape))
    lay_fake = types.SimpleNamespace(y=2, x=3, z=4, output_layout=dict(
        y_tile=[0, 2], x_tile=[0, 1, 1], tile_byte_offset=[0, 32, 64, 96],
        y_local_y_offset=[0, 1], x_local_row_size=[8, 8, 8], x_local_byte_offset=[0, 0, 4]))
    raw_buf = bytes(range(128))
    ref_t = np.empty((2, 3, 4), np.uint8)
    L = lay_fake.output_layout
    for rr in range(2):
      for cc in range(3):
        ss = L["tile_byte_offset"][L["y_tile"][rr] + L["x_tile"][cc]] + L["y_local_y_offset"][rr] * L["x_local_row_size"][cc] + L["x_local_byte_offset"][cc]
        ref_t[rr, cc] = np.frombuffer(raw_buf, np.uint8)[ss:ss + 4]
    check("coral_reborn.tensor vectorized gather matches tiled layout", np.array_equal(cr.tensor(lay_fake, raw_buf), ref_t))
    # the detection postprocess, as the tflite kernel (bench/postprocess.py compares with the kernel itself): the overlaps
    # are measured on the boxes as decoded, the ones leaving the picture unbounded; equal scores keep their order; what is
    # reported is bounded
    boxes = np.array([[0.8, 0.8, 1.0, 1.0], [0, 0, 1, 2], [0, 0.5, 1, 2]], np.float32)
    scores = np.array([0.9, 0.9, 0.8], np.float32)
    found = cr.suppress(boxes, np.zeros(3, np.int64), scores, 0.5, 0.0, 10, clip=True)
    bounded_first = [round(d.score, 1) for d in cr.suppress(np.clip(boxes, 0, 1), np.zeros(3, np.int64), scores, 0.5, 0.0, 10)]
    unbounded = cr.suppress(boxes, np.zeros(3, np.int64), scores, 0.5, 0.0, 10, clip=False)
    check("coral_reborn.suppress measures the overlaps on unbounded boxes, keeps equal scores in order, bounds what it reports",
          [round(d.score, 1) for d in found] == [0.9, 0.9] and np.array_equal(found[0].box, np.array([0.8, 0.8, 1, 1], np.float32)) and np.array_equal(found[1].box, np.array([0, 0, 1, 1], np.float32))
          and bounded_first == [0.9, 0.9, 0.8] and np.array_equal(unbounded[1].box, np.array([0, 0, 1, 2], np.float32)),
          f"kept {[round(d.score, 1) for d in found]}, bounded first {bounded_first}")
    rng = np.random.default_rng(3)                                   # the kernel: centres and half sizes in double, corners in float32
    enc, anchors = rng.uniform(-2, 2, (2000, 4)).astype(np.float32), rng.uniform(0.05, 1.0, (2000, 4)).astype(np.float32)
    sc = (10.0, 10.0, 5.0, 5.0)
    corners = cr.decode_corners(enc, anchors, sc, clip=False)
    y, x = enc[:, 0].astype(np.float64) / sc[0] * anchors[:, 2].astype(np.float64) + anchors[:, 0].astype(np.float64), enc[:, 1].astype(np.float64) / sc[1] * anchors[:, 3].astype(np.float64) + anchors[:, 1].astype(np.float64)
    hh, hw = 0.5 * np.exp(enc[:, 2].astype(np.float64) / sc[2]) * anchors[:, 2].astype(np.float64), 0.5 * np.exp(enc[:, 3].astype(np.float64) / sc[3]) * anchors[:, 3].astype(np.float64)
    ref_c = np.stack([y.astype(np.float32) - hh.astype(np.float32), x.astype(np.float32) - hw.astype(np.float32), y.astype(np.float32) + hh.astype(np.float32), x.astype(np.float32) + hw.astype(np.float32)], 1)
    y32, x32 = enc[:, 0] / np.float32(sc[0]) * anchors[:, 2] + anchors[:, 0], enc[:, 1] / np.float32(sc[1]) * anchors[:, 3] + anchors[:, 1]
    h32, w32 = np.float32(0.5) * np.exp(enc[:, 2] / np.float32(sc[2])) * anchors[:, 2], np.float32(0.5) * np.exp(enc[:, 3] / np.float32(sc[3])) * anchors[:, 3]
    c32 = np.stack([y32 - h32, x32 - w32, y32 + h32, x32 + w32], 1)         # float32 all along: what the kernel does not do
    check("coral_reborn.decode_corners rounds as the tflite kernel does (double, then float32 corners), and bounds them only when asked",
          np.array_equal(corners, ref_c) and not np.array_equal(corners, c32) and np.array_equal(cr.decode_corners(enc, anchors, sc), np.clip(ref_c, 0, 1)),
          f"{int((corners != c32).sum())} of {corners.size} corners differ from float32 all along")
    # a model with several inputs: one buffer per input hint, the ones not given at their zero point (4 December 2026: the
    # first bytes of the picture used to be read as the traffic model's LSTM states)
    prog = cr.Program.__new__(cr.Program)
    prog.input_bytes, prog.input = 12, types.SimpleNamespace(zero_point=128)
    prog.others = [(types.SimpleNamespace(size=4), types.SimpleNamespace(zero_point=0)), (types.SimpleNamespace(size=4), types.SimpleNamespace(zero_point=3))]
    full = prog.payload(bytes(range(12)))
    try:
      prog.payload(bytes(12), [b"wxyz"]); wrong_count = False
    except ValueError:
      wrong_count = True
    check("coral_reborn.Program.payload gives a model's other inputs their zero point unless they are given",
          isinstance(full, list) and full == [bytes(range(12)), bytes(4), bytes([3]) * 4] and prog.payload(b"ab", [b"wxyz", None]) == [b"ab" + bytes([128]) * 10, b"wxyz", bytes([3]) * 4]
          and wrong_count)
  # _batch_stream regressions: exact per-row step budget on heterogeneous prompts, and post-guide top_k truncation
  class _StubFwd:
    numpy = True
    def __init__(self, logits_vec): self.v = logits_vec.astype(np.float32)
    def __call__(self, x, pos, logits=True):
      if not logits: return None
      return np.broadcast_to(self.v[None, None, :], (len(x), 1, self.v.size)).copy()
  stub_lm = object.__new__(lr.TinyLM)
  stub_lm.cfg = dict(cfg); stub_lm.tok = tok; stub_lm.token_ids = None; stub_lm._hors = None; stub_lm.path = "fused"
  logits_stub = np.linspace(0.0, 5.0, cfg["vocab_size"], dtype=np.float32)
  logits_stub[lr.END] = -1e9
  stub_lm._batch = lambda B: (_StubFwd(logits_stub), False)
  counts_gen = [0, 0]
  for row, piece in stub_lm._batch_stream(["Hi", "Once upon a time in a small town"], steps=4, temperature=0.0, seed=0, top_k=0):
    if piece: counts_gen[row] += 1
  check("_batch_stream respects exact steps budget per row on heterogeneous prompts", counts_gen == [4, 4], str(counts_gen))
  # post-guide top_k: guide gives top 3 distinct tokens +100 and leaves 253 others at 0; top_k=3 must never draw outside those 3
  best3 = {100, 101, 102}
  def _g3(cands, _txt): return [100.0 if c in best3 else 0.0 for c in cands]
  # ensure 100..102 are among top CANDIDATS logits
  lg_g = np.zeros(cfg["vocab_size"], dtype=np.float32); lg_g[lr.END] = -1e9; lg_g[50:50 + 256] = 1.0
  stub_lm._batch = lambda B: (_StubFwd(lg_g), False)
  picked = set()
  for sd in range(30):
    for row, piece in stub_lm._batch_stream(["Hi", "Hi"], steps=1, temperature=5.0, seed=sd, top_k=3, guide=_g3):
      if piece: picked.add(piece)
  allowed_pieces = {tok.decode(tok.encode("Hi")[-1], t) for t in best3}
  check("_batch_stream truncates to top_k after guide before sampling", bool(picked) and picked <= allowed_pieces, f"{picked} <= {allowed_pieces}")
  # invalid UTF-8 byte sequence recovery + flush()
  b_bad = bytearray()
  bad_id = tok.lookup[b"<0xFF>"]
  a_id = tok.lookup[b"a"]
  out_bad = tok.decode(1, bad_id, b_bad) + tok.decode(bad_id, a_id, b_bad) + tok.flush(b_bad)
  check("UTF-8 byte fallback recovers from invalid byte without dropping following ASCII", out_bad.endswith("a") and not b_bad, ascii(out_bad))
  # average_models.py on two distinct checkpoints (A != B) must equal (A + B) / 2
  with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    tiny_a = tm.Model(32, 64, 1, 2, 2, 64, 16)
    tiny_b = tm.Model(32, 64, 1, 2, 2, 64, 16)
    with torch.no_grad():
      for p in tiny_a.parameters(): p.fill_(1.0)
      for p in tiny_b.parameters(): p.fill_(3.0)
    pa, pb, pm = d / "a.bin", d / "b.bin", d / "m.bin"
    tm.ecrire_bin(pa, tiny_a); tm.ecrire_bin(pb, tiny_b)
    subprocess.run([sys.executable, str(HERE / "train" / "average_models.py"), str(pm), str(pa), str(pb)], check=True, capture_output=True)
    tiny_m = tm.Model(32, 64, 1, 2, 2, 64, 16)
    tm.lire_bin(pm, tiny_m)
    max_diff = max(float((p.detach() - 2.0).abs().max()) for p in tiny_m.parameters())
    check("average_models.py averages distinct checkpoints accurately", max_diff < 1e-6, f"max_diff={max_diff:.2e}")
  # untied head (vocab < 0) round-trip + GQA forward/backward in train_model & quant_twin
  with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    gqa_m = tm.Model(32, 64, 2, 4, 2, 64, 16)
    gqa_m.head.weight = torch.nn.Parameter(torch.randn_like(gqa_m.head.weight) * 0.05)
    p_untied = d / "untied.bin"
    tm.ecrire_bin(p_untied, gqa_m)
    gqa_m2 = tm.Model(32, 64, 2, 4, 2, 64, 16)
    tm.lire_bin(p_untied, gqa_m2)
    x_gqa = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    with torch.no_grad():
      lg1, lg2 = gqa_m(x_gqa), gqa_m2(x_gqa)
    untied_ok = (gqa_m2.head.weight is not gqa_m2.tok_embeddings.weight) and float((lg1 - lg2).abs().max()) < 1e-6
    check("train_model GQA + untied head (vocab < 0) export/load round-trip", untied_ok)
    # quant_twin: active quantization grids + BOS qb + STE backward gradients + GQA fused twin
    fake_fused = {f"{l}.{k}": (-1.0, 1.0, -1.0, 1.0) for l in range(2) for k in ("wqkv", "wo", "w1", "w3", "w2")}
    tw_gqa = qt.Twin(gqa_m, "fused", None, fake_fused)
    lg_f = tw_gqa(x_gqa[:, :-1])
    loss_f = torch.nn.functional.cross_entropy(lg_f.reshape(-1, 64), x_gqa[:, 1:].reshape(-1))
    loss_f.backward()
    gqa_grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in gqa_m.parameters())
    check("quant_twin fused GQA forward + STE backward finite gradients", gqa_grad_ok)
    # chip twin with active grids and distinct BOS qb
    m_chip = tm.Model(32, 64, 1, 2, 2, 64, 16)
    qm_one = [{k: (0.05, 128) for k in ("res", "x", "qf", "kf", "v", "qc", "kc", "q", "k", "qk", "s", "p", "pv", "att", "o", "mid", "hn", "h1", "h3", "g", "a", "m", "y", "out")}]
    qb_one = [{k: (0.20, 128) for k in qm_one[0]}]
    tw_nobos = qt.Twin(m_chip, "chip", qm_one, None)
    tw_bos = qt.Twin(m_chip, "chip", qm_one, None, chip_bos=qb_one)
    out_nb, out_b = tw_nobos(x_gqa[:, :-1]), tw_bos(x_gqa[:, :-1])
    loss_b = torch.nn.functional.cross_entropy(out_b.reshape(-1, 64), x_gqa[:, 1:].reshape(-1))
    loss_b.backward()
    bos_ok = (float((out_nb[:, 0].detach() - out_b[:, 0].detach()).abs().max()) > 1e-4) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_chip.parameters())
    check("quant_twin chip active grids + BOS qb + STE backward gradients", bos_ok)
  # build_tokens + used_tokens + train_model smoke run + --resume
  if tjs.exists():
    with tempfile.TemporaryDirectory() as d:
      d = pathlib.Path(d)
      (d / "tr.jsonl").write_text('{"text": "Hello world.\\nNext line."}\n{"text": "Another small paragraph for testing."}\n{"text": ""}\n', encoding="utf-8")
      (d / "va.txt").write_text("Validation text one.\n\nValidation text two.\n", encoding="utf-8")
      ddir = d / "data"
      subprocess.run([sys.executable, str(HERE / "train" / "build_tokens.py"), "--tokenizer", str(tjs), "--train", str(d / "tr.jsonl"), "--val", str(d / "va.txt"), "--out", str(ddir)],
                     check=True, capture_output=True)
      ut_out = d / "used.txt"
      subprocess.run([sys.executable, str(HERE / "train" / "used_tokens.py"), str(ddir / "train.bin"), "--min", "999", "--out", str(ut_out)],
                     check=True, capture_output=True)
      ut_ids = [int(x) for x in ut_out.read_text(encoding="utf-8").split()]
      check("build_tokens + used_tokens atomic output always keeps BOS=1", (ddir / "train.bin").is_file() and 1 in ut_ids, str(ut_ids))
      # tiny 2-step train + 2-step --resume smoke test
      odir = d / "run"
      base_args = [sys.executable, str(HERE / "train" / "train_model.py"), "--data", str(ddir), "--out", str(odir),
                   "--dim", "32", "--hidden", "64", "--layers", "1", "--heads", "2", "--seq", "8",
                   "--micro", "1", "--accum", "1", "--tokens", "32", "--val-seqs", "2", "--save-every", "2", "--val-every", "2", "--device", "cpu", "--bf16", "0"]
      subprocess.run(base_args + ["--max-steps", "2"], check=True, capture_output=True)
      subprocess.run(base_args + ["--resume", "--max-steps", "4"], check=True, capture_output=True)
      val_lines = [l for l in (odir / "val.tsv").read_text(encoding="utf-8").splitlines() if l.strip()]
      steps_logged = [int(l.split("\t")[0]) for l in val_lines]
      check("train_model smoke run + --resume does not duplicate step 0 in val.tsv", steps_logged == [0, 2, 4] and (odir / "model.bin").is_file(), str(steps_logged))
  # residual_ranges.py + FusedLayers MOCKCORAL=1 smoke test
  with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    r_out = d / "test.res.json"
    subprocess.run([sys.executable, str(HERE / "train" / "residual_ranges.py"), str(ck), "--passages", "4", "--longueur", "32", "--out", str(r_out)],
                   check=True, capture_output=True)
    import json as _json
    r_data = _json.loads(r_out.read_text(encoding="utf-8"))
    check("residual_ranges.py produces valid per-layer bounds", len(r_data) == cfg["n_layers"] and all(r["X"][0] < r["X"][1] for r in r_data))
  # custom BPE tokenizer (train_tokenizer.py), tokenizer_next_to, dynamic build_tokens + prepare_hf_corpus, and distill_kl
  try: import train_tokenizer as tt, distill_kl as dk
  except ImportError as e: print(f"INFO  the tokenizer trainer and prepare_hf_corpus not tried ({type(e).__name__}): tokenizers is the package they read")
  else:
    with tempfile.TemporaryDirectory() as d:
      d = pathlib.Path(d)
      sample_docs = [
        "Il etait une fois, dans un petit village pres de la foret, un renard curieux.",
        "Les bottines en cuir souple accompagnent toutes les saisons avec elegance !",
        "Ou sont les echelles ? Ici, repondit-il : 123,456 euros, ete, coeur, naif.",
        "Once upon a time, a small dragon flew over the quiet hills and smiled.",
      ] * 25
      hf_t, pieces_t, scores_t = tt.build_tokenizer(sample_docs, vocab_size=512, min_frequency=2)
      js_p, bin_p = tt.save_tokenizer(d, "custom512", hf_t, pieces_t, scores_t)
      probe_s = sample_docs[:4] + ["Tabs\tand\nnewlines  and  spaces.", "oeuf, coeur, 2026"]
      enc_ok, dec_ok, _ = tt.verify_agreement(hf_t, bin_p, probe_s)
      check("train_tokenizer custom 512 BPE agrees bit-for-bit with llm_reborn.Tokenizer",
            enc_ok == len(probe_s) and dec_ok == len(probe_s), f"enc={enc_ok}/{len(probe_s)} dec={dec_ok}/{len(probe_s)}")
      fake_ck = d / "demo.bin"; fake_ck.write_bytes(b"x")
      check("tokenizer_next_to returns None when absent and finds <stem>.tokenizer.bin when present",
            lr.tokenizer_next_to(fake_ck) is None and (d / "demo.tokenizer.bin").write_bytes(bin_p.read_bytes()) > 0 and lr.tokenizer_next_to(fake_ck) == d / "demo.tokenizer.bin")
      corp_txt = d / "corp.txt"; corp_txt.write_text("\n\n".join(sample_docs) + "\n", encoding="utf-8")
      pdir = d / "prep"
      subprocess.run([sys.executable, str(HERE / "train" / "prepare_hf_corpus.py"), "--tokenizer", str(js_p),
                      "--local-file", str(corp_txt), "--val-fraction", "0.2", "--out", str(pdir)],
                     check=True, capture_output=True)
      tr_arr, tr_v = tm.lire_jetons(pdir / "train.bin")
      check("prepare_hf_corpus writes custom-vocab train.bin, val.bin and val_passages.txt",
            tr_v == 512 and len(tr_arr) > 100 and (pdir / "val.bin").is_file() and (pdir / "val_passages.txt").is_file(), f"vocab={tr_v} n={len(tr_arr)}")
      # distill_kl loss math: identical logits -> KL == 0; distinct logits -> non-negative KL and finite student grads
      torch.manual_seed(0)
      t_lg = torch.randn(2, 8, 64); s_lg = torch.randn(2, 8, 64, requires_grad=True); tgt_k = torch.randint(0, 64, (2, 8))
      _, _, kl_same = dk.kl_ce_loss(t_lg, t_lg, tgt_k, alpha=0.5, temperature=2.0, top_k=0)
      loss_d, _, kl_diff = dk.kl_ce_loss(s_lg, t_lg, tgt_k, alpha=0.5, temperature=2.0, top_k=0)
      loss_d.backward()
      check("distill_kl exact KL loss is zero on identical logits and produces finite gradients",
            float(kl_same) < 1e-5 and float(kl_diff) > 0.0 and s_lg.grad is not None and torch.isfinite(s_lg.grad).all(),
            f"same={float(kl_same):.2e} diff={float(kl_diff):.4f}")
  # the two batch paths agree without a stick (bench\paths_agree.py under MOCKCORAL=1): the lean one in numpy, tinygrad's steps
  r = subprocess.run([sys.executable, str(HERE / "bench" / "paths_agree.py"), "4", "24"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                     env={**os.environ, "MOCKCORAL": "1"})
  msg = (r.stderr.strip().splitlines() or r.stdout.strip().splitlines() or [""]) if r.returncode else (r.stdout.strip().splitlines() or [""])
  check("the lean batch path (numpy) and tinygrad's steps give the same logits, MOCKCORAL=1", r.returncode == 0, msg[-1][:160])
  # the package alone, as `pip install .` gives it (4 December 2026: without tinygrad it could not even be imported, and it
  # looked for its files in folders that exist only in a checkout of the repository)
  import contextlib, hashlib, io
  from coral import paths, model_files as MF
  code = ("import sys; sys.modules['tinygrad'] = None; " if os.name == "nt" else "import sys; ") + \
         "import coral.device, coral.runtime, coral.usbdev, coral_reborn, llm_reborn, stories_chip, get_models; print('alone')"
  r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(HERE))
  check("the driver, the runtime and the modules import without tinygrad (what `pip install .` alone installs; elsewhere the libusb bindings still come through tinygrad)",
        r.returncode == 0 and "alone" in r.stdout, (r.stderr.strip().splitlines() or [""])[-1][:160])
  basenames = {k.lower(): v for k, v in MF.FILES.items()}
  lu = [(n, HERE / "tinycoral" / "models" / n) for n in ("stories15M.bin", "tokenizer.bin")]
  mauvais = [n for n, p in lu if not (basenames[n.lower()][1] == p.stat().st_size and basenames[n.lower()][2] == hashlib.sha256(p.read_bytes()).hexdigest())]
  check("the manifest knows the checkpoint and the vocabulary these checks read: size and SHA-256", not mauvais, f"{mauvais} differ")
  from coral.dfu import FW_PATH
  fw = FW_PATH.read_bytes() if FW_PATH.is_file() else b""
  check("the USB firmware travels with the package (a clone or a wheel boots the stick after a replug): 10,783 bytes, libedgetpu's SHA-256",
        len(fw) == 10783 and hashlib.sha256(fw).hexdigest() == "3b07311b174b81fd14fd2c887f40d646c0ebf2f140cc5ee5cf8befa0f3e3dc7f", f"{FW_PATH}: {len(fw)} bytes")
  env_models = os.environ.get("CORALTPU_MODELS")
  root, pkg, state, user_dir = paths.ROOT, paths.PACKAGE, paths._state, paths.user_dir
  try:
    with tempfile.TemporaryDirectory() as d:
      tmp = pathlib.Path(d)
      paths.user_dir = lambda what: tmp / "user" / what
      os.environ["CORALTPU_MODELS"] = str(tmp / "elsewhere")
      a = paths.models_dir(); os.environ.pop("CORALTPU_MODELS")
      paths.ROOT = tmp / "checkout"
      b = paths.models_dir()                                   # no repository next to the package: the user's
      (tmp / "checkout").mkdir(); (tmp / "checkout" / "pyproject.toml").touch(); (tmp / "checkout" / "coral_reborn.py").touch()
      c = paths.models_dir()                                   # a checkout: its own folder, made or not yet
      check("where the models are looked for: CORALTPU_MODELS, else a checkout's tinycoral\\models (its folder there or not yet), else a folder of the user's (made when needed)",
            a == tmp / "elsewhere" and b == tmp / "user" / "models" and not b.exists() and c == tmp / "checkout" / "tinycoral" / "models" and not c.exists(), f"{a} ; {b} ; {c}")
      paths._state = None; paths.PACKAGE = tmp / "state"
      check("the lock and the hung marker: the package's folder when it can be written", paths.state_dir() == tmp / "state" and paths.state_dir().is_dir(), str(paths.state_dir()))
      (tmp / "state" / "blocker").write_text("a file where the package's folder should be"); paths._state = None; paths.PACKAGE = tmp / "state" / "blocker" / "coral"
      check("... and a folder of the user's when it cannot (an installation for every account)", paths.state_dir() == tmp / "user" / "state", str(paths.state_dir()))
      # a model the package knows, asked for the first time: its files are fetched into an empty folder
      empty = tmp / "first use"; os.environ["CORALTPU_MODELS"] = str(empty)
      out = io.StringIO()
      with contextlib.redirect_stdout(out): got = MF.ensure_model("tinystories260k")
      files = sorted(p.name for p in empty.iterdir()) if empty.is_dir() else []
      whole = got and files == ["stories260K.bin", "tok512.bin"] and all(MF._sha256(empty / f) == MF.FILES[f][2] for f in files)
      out2 = io.StringIO()
      with contextlib.redirect_stdout(out2): again = MF.ensure_model("tinystories260k") and MF.ensure_model("amodelofmine") is False
      if not whole and "failed:" in out.getvalue() and not os.environ.get("CI"):
        print(f"INFO  a model's files could not be fetched here (no network?): {out.getvalue().strip().splitlines()[-1][:150]}")
      else:
        check("a model the package knows is fetched the first time it is asked for (size and SHA-256 checked), and left alone after; an unknown name fetches nothing",
              whole and again and "fetching" not in out2.getvalue() and len(list(empty.iterdir())) == 2, f"{files} ; {out.getvalue().strip()[:200]}")
      (empty / "tok512.bin").write_bytes(b"corrupt")
      out3 = io.StringIO()
      with contextlib.redirect_stdout(out3): again = MF.fetch("tok512.bin")
      if "failed:" not in out3.getvalue() or os.environ.get("CI"):
        check("a file that differs from what the manifest knows is fetched again", again and MF._sha256(empty / "tok512.bin") == MF.FILES["tok512.bin"][2])
      r = subprocess.run([sys.executable, str(HERE / "get_models.py"), "tinystories260k"], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(HERE))
      check("get_models.py is the same from a console (what is there is left alone)", r.returncode == 0 and "done" in r.stdout and len(list(empty.iterdir())) == 2, (r.stdout.strip().splitlines() or [""])[-1][:120])
      # Google's vision files, the examples' defaults: without the clone (ROOT points elsewhere here), fetched the first time they
      # are asked for, into test_data under the models folder
      kept = empty / "test_data" / "imagenet_labels.txt"
      out4 = io.StringIO()
      with contextlib.redirect_stdout(out4):
        try: got = MF.vision_path("imagenet_labels.txt")
        except FileNotFoundError: got = None
      whole = got == kept and MF._sha256(kept) == MF.VISION["imagenet_labels.txt"][1]
      if not whole and "failed:" in out4.getvalue() and not os.environ.get("CI"):
        print(f"INFO  a vision file could not be fetched here (no network?): {out4.getvalue().strip().splitlines()[-1][:150]}")
      else:
        check("a vision file the package knows is fetched the first time it is asked for, without a clone (test_data under the models folder)",
              whole, f"{got} ; {out4.getvalue().strip()[:200]}")
      kept.write_bytes(b"corrupt")
      out5 = io.StringIO()
      with contextlib.redirect_stdout(out5):
        try: again = MF.vision_path("imagenet_labels.txt") == kept and MF._sha256(kept) == MF.VISION["imagenet_labels.txt"][1]
        except FileNotFoundError: again = False
      if "failed:" not in out5.getvalue() or os.environ.get("CI"): check("... a vision file that differs is refused and fetched again", again)
  finally:
    paths.ROOT, paths.PACKAGE, paths._state, paths.user_dir = root, pkg, state, user_dir
    os.environ.pop("CORALTPU_MODELS", None)
    if env_models is not None: os.environ["CORALTPU_MODELS"] = env_models
  # ... and in a checkout they are those of tinycoral's clone: nothing is fetched. Known by the bytes GitHub serves: a clone made
  # on Windows has the labels with CRLF line endings
  td = HERE / "tinycoral" / "ref" / "edgetpu" / "test_data"
  for name, (size, sha) in MF.VISION.items():
    if not (td / name).is_file(): continue                 # no clone here (the CI has none): the wheel's job fetches the classifier
    data = (td / name).read_bytes()
    if name.endswith(".txt"): data = data.replace(b"\r\n", b"\n")
    check(f"the manifest knows {name} (the clone's file): size and SHA-256", len(data) == size and hashlib.sha256(data).hexdigest() == sha, f"{len(data)} bytes")
  if (td / "mobilenet_v2_1.0_224_quant_edgetpu.tflite").is_file():
    check("in a checkout, the examples' vision models are those of the clone: nothing is fetched",
          MF.vision_path("mobilenet_v2_1.0_224_quant_edgetpu.tflite") == td / "mobilenet_v2_1.0_224_quant_edgetpu.tflite", str(MF.vision_path("mobilenet_v2_1.0_224_quant_edgetpu.tflite")))
  print("ALL PASS" if ok else "FAILURES", flush=True)
  sys.exit(0 if ok else 1)
