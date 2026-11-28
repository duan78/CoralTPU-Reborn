# small language models on the Coral Edge TPU, from Python 3.12 on Windows: a llama2.c checkpoint (karpathy's TinyStories, or
# one of yours) on the stick, behind one object. Built on tinycoral: its runtime and quantized layers, its whole-model generator.
#   TinyLM().generate("Once upon a time")                 the whole transformer in one Edge TPU program per token: 300 tok/s
#   TinyLM().generate_batch(["Once upon a time"] * 256)   three fused programs per layer over 16 tiles of resident weights
#   TinyLM("tinystories260k")                             another checkpoint, grouped query heads included, if it fits the chip
# What the stick can hold decides the speed: about 6 MB of layer weights stay on the chip and every call is short (TinyStories-15M:
# 300 words per second). Beyond that the weights cross usb on every step: TinyStories-42M, 25 MB, runs at 9 words per second for
# one prompt, and a batch pays the crossing once for all its rows. One TinyLM per process: the stick is one device, and tinycoral's
# fused blocks live in a global registry.
import os, sys, json, re, time, hashlib, pathlib, struct, threading
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TINYCORAL = HERE / "tinycoral"
MODELS = TINYCORAL / "models"
KNOWN = {"tinystories15m": ("stories15M.bin", "tokenizer.bin"),          # 15M parameters, 6 layers of 5.97 MB: every path runs
         "tinystories260k": ("stories260K.bin", "tok512.bin"),          # 260K parameters, 8 heads over 4 of memory
         "tinystories42m": ("stories42M.bin", "tokenizer.bin")}         # 42M: 25 MB of layers, too much for the chip
CHIP_SHAPE = dict(dim=288, hidden_dim=768, n_heads=6)   # what tinycoral's whole-model generator (coral/codegen/layer.py) was written for
ON_CHIP = 7_400_000                                   # bytes of layer weights the fused blocks can keep resident (16 tiles of 496 640 B)
CALIB = ("Once upon a time there was a little girl named Lily. She loved to play outside in the park.|"
         "Tom had a red ball. He liked to throw it high in the sky. One day the ball got stuck in a tree.")   # tinycoral's text
END = 1                                               # llama2.c's BOS token ends a story


def model_path(model:str|pathlib.Path) -> pathlib.Path:
  """a name of KNOWN, a file name in tinycoral/models, or a path"""
  p = MODELS / KNOWN[model.lower()][0] if isinstance(model, str) and model.lower() in KNOWN else pathlib.Path(model)
  if not p.is_file(): p = MODELS / model
  if not p.is_file(): raise FileNotFoundError(f"no checkpoint for {model!r}: looked next to this file, in {MODELS}, and among {sorted(KNOWN)}")
  return p

def calib_text_for(path:pathlib.Path, calib_text:str|pathlib.Path|None=None) -> str:
  """what the float model is run on to calibrate `path`: `calib_text` (the passages themselves, or the file holding them), or
  the file next to the checkpoint named like it (`model.calib.txt` for model.bin: passages in the model's own language, a blank
  line or a | between two), or tinycoral's TinyStories text. The passages of a file are given back joined by |"""
  if calib_text is None:
    c = path.with_name(path.stem + ".calib.txt")
    if not c.is_file(): return CALIB
    calib_text = c
  if not isinstance(calib_text, pathlib.Path): return calib_text
  parts = [s.strip() for s in re.split(r"\n\s*\n|\|", calib_text.read_text(encoding="utf-8-sig")) if s.strip()]
  if not parts: raise ValueError(f"{calib_text}: no passage to calibrate with")
  return "|".join(parts)

def use_compiler():
  """what tinygrad needs to build the kernels that run on the processor: clang, from the PATH or from LLVM's folder on
  Windows, and tinygrad (with tinycoral's examples) on the path"""
  if not os.environ.get("CC") and not any(os.path.isfile(os.path.join(d, "clang.exe")) for d in os.environ.get("PATH", "").split(os.pathsep) if d):
    llvm = pathlib.Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "LLVM" / "bin"
    if (llvm / "clang.exe").is_file(): os.environ["PATH"] = str(llvm) + os.pathsep + os.environ["PATH"]
  os.environ.setdefault("CC", "clang")
  for p in (TINYCORAL / "tinygrad-src", TINYCORAL / "examples"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))

def use_stick(clock:str):
  """the stick as tinygrad's device, at `clock`, with a compiler for the kernels that stay on the PC. coral.device reads
  CORAL_CLOCK when it is imported, so this comes first; tinygrad may have been imported before (by something else, without
  the stick in mind) and its device is redesignated then"""
  os.environ["CORAL_CLOCK"] = clock
  os.environ["DEV"] = "CORAL"
  os.environ.setdefault("WQKV", "1")
  use_compiler()
  from tinygrad import Device
  from tinygrad.helpers import DEV
  if Device.DEFAULT != "CORAL": DEV.value = "CORAL"     # tinygrad read DEV when it was imported, maybe before this call (here: OpenCL)


# *** the checkpoint and its vocabulary ***
def load_checkpoint(path:pathlib.Path) -> tuple[dict, dict]:
  """llama2.c's format: (config, weights by llama name); the RoPE table of the file is skipped (tinygrad recomputes it)"""
  raw = path.read_bytes()
  dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len = struct.unpack("7i", raw[:28])
  shared, vocab, hs = vocab > 0, abs(vocab), dim // n_heads
  arr, off = np.frombuffer(raw, np.float32, offset=28), 0
  def take(*shape):
    nonlocal off
    n = int(np.prod(shape)); out = arr[off:off + n].reshape(shape); off += n
    return out
  w = {"tok_embeddings.weight": take(vocab, dim)}
  att_norm, wq, wk, wv, wo = take(n_layers, dim), take(n_layers, dim, dim), take(n_layers, n_kv_heads * hs, dim), take(n_layers, n_kv_heads * hs, dim), take(n_layers, dim, dim)
  ffn_norm, w1, w2, w3 = take(n_layers, dim), take(n_layers, hidden, dim), take(n_layers, dim, hidden), take(n_layers, hidden, dim)
  w["norm.weight"] = take(dim)
  take(seq_len, hs // 2); take(seq_len, hs // 2)
  w["output.weight"] = w["tok_embeddings.weight"] if shared else take(vocab, dim)
  for l in range(n_layers):
    p = f"layers.{l}."
    w[p + "attention_norm.weight"], w[p + "ffn_norm.weight"] = att_norm[l], ffn_norm[l]
    for name, val in zip(("wq", "wk", "wv", "wo"), (wq, wk, wv, wo)): w[p + f"attention.{name}.weight"] = val[l]
    for name, val in zip(("w1", "w2", "w3"), (w1, w2, w3)): w[p + f"feed_forward.{name}.weight"] = val[l]
  return dict(dim=dim, hidden_dim=hidden, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads, vocab_size=vocab, max_context=seq_len), w

def layer_bytes(cfg:dict, w:dict) -> int:
  """the layers' weights, one byte each on the chip (the embeddings and the classifier stay on the PC)"""
  return sum(w[f"layers.{l}.{m}"].size for l in range(cfg["n_layers"]) for m in ("attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
                                                                                 "attention.wo.weight", "feed_forward.w1.weight", "feed_forward.w2.weight", "feed_forward.w3.weight"))

class Tokenizer:
  """llama2.c's tokenizer.bin. encode() is run.c's algorithm: it gave the same tokens as the Llama-2 tokenizer of
  Hugging Face on 154 texts of English and French (54 530 tokens)"""
  def __init__(self, path:pathlib.Path, vocab_size:int):
    raw, off = path.read_bytes(), 4
    self.vocab, self.scores = [], []
    for _ in range(vocab_size):
      score, n = struct.unpack_from("fi", raw, off); off += 8
      self.vocab.append(raw[off:off + n]); self.scores.append(score); off += n
    self.lookup = {t: i for i, t in enumerate(self.vocab)}
    self.en_attente = b""                                           # bytes of a character that comes in byte tokens
  def encode(self, text:str) -> list[int]:
    toks = [self.lookup[b" "]] if text else []                       # llama2.c prepends a dummy space
    for ch in text:
      b = ch.encode("utf-8")                                        # a character when the vocabulary has it: "é" is one token
      if b in self.lookup: toks.append(self.lookup[b])
      else: toks += [self.lookup[f"<0x{x:02X}>".encode()] for x in b]  # otherwise its bytes
    while True:                                                    # greedy merges by score
      best = max(((self.scores[j], i, j) for i in range(len(toks) - 1) if (j := self.lookup.get(self.vocab[toks[i]] + self.vocab[toks[i + 1]])) is not None), default=None)
      if best is None: break
      _, i, j = best; toks[i:i + 2] = [j]
    return [END] + toks
  def decode(self, prev:int, tok:int) -> str:
    piece = self.vocab[tok]
    if prev == END and piece.startswith(b" "): piece = piece[1:]
    if len(piece) == 6 and piece.startswith(b"<0x") and piece.endswith(b">"):   # a byte: nothing to show until the character is whole
      self.en_attente += bytes([int(piece[3:5], 16)])
      try: texte, self.en_attente = self.en_attente.decode(), b""
      except UnicodeDecodeError: return ""
      return texte
    texte = self.en_attente.decode(errors="replace") + piece.decode(errors="replace"); self.en_attente = b""
    return texte


# *** the model in tinygrad, quantized for the stick ***
def fused_qkv(w:dict, cfg:dict) -> dict:
  """weights with layers.N.attention.wqkv.weight, laid out as tinygrad's llama expects: per head of memory, its query heads,
  then its key, then its value (tinycoral's own does this for one query head per memory head only)"""
  hd, nh, nkv, rep = cfg["dim"] // cfg["n_heads"], cfg["n_heads"], cfg["n_kv_heads"], cfg["n_heads"] // cfg["n_kv_heads"]
  out = dict(w)
  for l in range(cfg["n_layers"]):
    p = f"layers.{l}.attention."
    parts = [w[p + f"w{x}.weight"].reshape(nkv, rep if x == "q" else 1, hd, -1) for x in "qkv"]
    out[p + "wqkv.weight"] = np.concatenate(parts, 1).reshape(-1, cfg["dim"])
  return out

def build(cfg:dict, w:dict, linear, jit:bool=False):
  from extra.models.llama import Transformer
  from tinygrad import nn, Tensor
  m = Transformer(cfg["dim"], cfg["hidden_dim"], cfg["n_heads"], cfg["n_layers"], 1e-5, cfg["vocab_size"], linear=linear,
                  n_kv_heads=cfg["n_kv_heads"], max_context=cfg["max_context"], jit=jit)
  nn.state.load_state_dict(m, {k: Tensor(v.copy()) for k, v in fused_qkv(w, cfg).items()}, strict=False, verbose=False)
  m.freqs_cis = Tensor(m.freqs_cis.numpy()).realize()     # the RoPE table as data (tinycoral: a third of a batch-256 step otherwise)
  return m

class RangeLinear:
  """a float linear layer that records the range of what goes through it: what quantization needs"""
  def __init__(self, in_features:int, out_features:int, bias:bool=False):
    from tinygrad import Tensor
    self.weight = Tensor.zeros(out_features, in_features)
    self.lo_in = self.lo_out = np.inf; self.hi_in = self.hi_out = -np.inf
  def __call__(self, x):
    y = x.linear(self.weight.T)
    xn, yn = x.numpy(), y.numpy()
    self.lo_in, self.hi_in = min(self.lo_in, float(xn.min())), max(self.hi_in, float(xn.max()))
    self.lo_out, self.hi_out = min(self.lo_out, float(yn.min())), max(self.hi_out, float(yn.max()))
    return y

def calibrate(path:pathlib.Path, cfg:dict, w:dict, tok:Tokenizer, text:str=CALIB) -> dict:
  """(lowest and highest input, lowest and highest output) of every matmul, from the float model run over `text`.
  Cached per checkpoint: tinycoral keys this cache by the text alone, so a second model read the first one's ranges"""
  key = hashlib.sha1(path.read_bytes()[:65536] + json.dumps([cfg, text]).encode()).hexdigest()[:12]
  cache = MODELS / f"calib_reborn_{key}.json"
  if cache.exists(): return {k: tuple(v) for k, v in json.loads(cache.read_text()).items()}
  from tinygrad import Tensor
  st, calib = time.perf_counter(), build(cfg, w, RangeLinear)
  cout = RangeLinear(cfg["dim"], cfg["vocab_size"]); cout.weight = calib.output.weight; calib.output = cout
  for part in text.split("|"):
    toks = tok.encode(part)[:96]
    for l in calib.layers:
      if hasattr(l.attention, "cache_kv"): l.attention.cache_kv = Tensor.zeros_like(l.attention.cache_kv).contiguous().realize()
    calib(Tensor([toks]), 0, float("nan"), 0, 0.8, 0.0, 0.0)   # the whole passage in one pass: the same activations as a token at a time
  r = {"output": cout}
  for l, cl in enumerate(calib.layers):
    r.update({f"{l}.wqkv": cl.attention.wqkv, f"{l}.wo": cl.attention.wo, f"{l}.w1": cl.feed_forward.w1, f"{l}.w3": cl.feed_forward.w3, f"{l}.w2": cl.feed_forward.w2})
  ranges = {k: (c.lo_in, c.hi_in, c.lo_out, c.hi_out) for k, c in r.items()}
  cache.write_text(json.dumps(ranges))
  print(f"calibration of {path.name} on {len(text)} characters, in float on the PC: {time.perf_counter() - st:.0f} s (kept in {cache.name})")
  return ranges

class FFN:
  """the feed-forward block from two quantized layers: its activation between them stays on the PC"""
  def __init__(self, w13, w2, hidden:int): self.w13, self.w2, self.hidden = w13, w2, hidden   # two quantized layers (coral.nn.QLinear)
  def __call__(self, x):
    h = self.w13(x)
    return self.w2(h[..., :self.hidden].silu() * h[..., self.hidden:])

def quantize(model, cfg:dict, w:dict, ranges:dict, path:str, argmax_on_chip:bool=False):
  """the float model's matmuls become Edge TPU programs: fused blocks (three per layer), or one program each. The classifier
  stays on the PC, or becomes an on-chip block-argmax that answers token ids"""
  from coral.nn import QLinear, FusedBlock, FusedArgmax
  pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
  ispan = lambda *ks: pad(min(ranges[k][0] for k in ks), max(ranges[k][1] for k in ks))
  span = lambda *ks: pad(min(ranges[k][2] for k in ks), max(ranges[k][3] for k in ks))
  fq = fused_qkv(w, cfg)
  for l in range(cfg["n_layers"]):
    p, q = f"layers.{l}.", f"{l}."
    if path == "fused":
      from coral import fused
      fused.conv_block(f"L{l}.qkv", fq[p + "attention.wqkv.weight"], ispan(q + "wqkv"), span(q + "wqkv"))
      fused.conv_block(f"L{l}.wo", w[p + "attention.wo.weight"], ispan(q + "wo"), span(q + "wo"))
      fused.ffn_block(f"L{l}.ffn", w[p + "feed_forward.w1.weight"], w[p + "feed_forward.w3.weight"], w[p + "feed_forward.w2.weight"],
                      ispan(q + "w1", q + "w3"), span(q + "w1"), span(q + "w3"), ispan(q + "w2"), span(q + "w2"))
      model.layers[l].attention.wqkv, model.layers[l].attention.wo = FusedBlock(f"L{l}.qkv"), FusedBlock(f"L{l}.wo")
      model.layers[l].feed_forward = FusedBlock(f"L{l}.ffn")
    else:
      W13 = np.concatenate([w[p + "feed_forward.w1.weight"], w[p + "feed_forward.w3.weight"]])
      model.layers[l].attention.wqkv = QLinear(fq[p + "attention.wqkv.weight"], None, ispan(q + "wqkv"), span(q + "wqkv"))
      model.layers[l].attention.wo = QLinear(w[p + "attention.wo.weight"], None, ispan(q + "wo"), span(q + "wo"))
      model.layers[l].feed_forward = FFN(QLinear(W13, None, ispan(q + "w1", q + "w3"), span(q + "w1", q + "w3")),
                                               QLinear(w[p + "feed_forward.w2.weight"], None, ispan(q + "w2"), span(q + "w2")), cfg["hidden_dim"])
  if argmax_on_chip:
    from coral import fused
    fused.argmax_block("cls", w["output.weight"], ispan("output"), span("output"))
    model.output = FusedArgmax("cls")


def chip_programs(Ps:list[int], qm:list, qb:list, pl:list, workers:int=8, local:bool=False) -> dict:
  """{P: (caching, bitstreams, io)} for every P in Ps: the whole-model generator's programs, one per number of positions.
  They are the same at every run of a checkpoint, so they are kept in a file. tinycoral's Chip builds them in a pool of
  processes, which Windows only allows from a script guarded by __main__: here they are made in this process, once.
  The signature is the one Chip calls (stories_chip.programs)"""
  import pickle
  from coral.codegen import layer as LY
  key = hashlib.sha1(json.dumps([qm, qb, Ps, local]).encode()).hexdigest()[:12]
  cache = MODELS / f"chip_programs_{key}.pickle"
  if cache.exists():
    with cache.open("rb") as f: return pickle.load(f)
  st, out = time.perf_counter(), {}
  for P in Ps: out[P] = LY.gen_model(P, qb if P == 1 else qm, pl, local=local)
  tmp = cache.with_suffix(".tmp")
  with tmp.open("wb") as f: pickle.dump(out, f)
  tmp.replace(cache)
  print(f"{len(Ps)} programs (P = {min(Ps)}..{max(Ps)}) generated in {time.perf_counter() - st:.1f} s (kept in {cache.name})")
  return out


# *** the object ***
class TinyLM:
  """a llama2.c checkpoint on the stick. path: "chip" (the whole model in one program per token, one prompt at a time, only for
  CHIP_SHAPE), "fused", "matmuls", or "auto": chip for one prompt when the checkpoint has its shape, fused otherwise (matmuls
  when the layers are too heavy for the chip). One per process"""
  def __init__(self, model:str="tinystories15m", tokenizer:str|None=None, clock:str="max", path:str="auto", argmax_from:int=64, ranges:dict|None=None,
               calib_text:str|pathlib.Path|None=None, name:str|None=None):
    """ranges: calibration ranges to use instead of this checkpoint's own (bench/llm_vs_upstream.py compares with tinycoral's).
    calib_text: what the float model is run on to find them, in the checkpoint's language and domain (a few passages
    separated by |, or their file; none: the file next to the checkpoint, see calib_text_for); name: what to call the model
    (its server id), the file name by default"""
    self.path_file = model_path(model)
    self.tok_file = model_path(tokenizer) if tokenizer else MODELS / KNOWN.get(model.lower() if isinstance(model, str) else "", ("", "tokenizer.bin"))[1]
    self.cfg, self.w = load_checkpoint(self.path_file)
    self.tok = Tokenizer(self.tok_file, self.cfg["vocab_size"])
    self.name, self.argmax_from, self.lock, self.ranges = name or self.path_file.stem, argmax_from, threading.Lock(), ranges
    self.calib_text = calib_text_for(self.path_file, calib_text)
    use_stick(clock)
    self.clock, self.fits = clock, layer_bytes(self.cfg, self.w) <= ON_CHIP
    self.chip, self._batches, self.last = None, {}, {}
    if path not in ("auto", "chip", "fused", "matmuls"): raise ValueError(f"path {path!r}: auto, chip, fused or matmuls")
    # tinycoral's fused blocks (three programs a layer) and its whole-model generator were both written for TinyStories-15M's
    # dimensions: another checkpoint goes one matmul per program, when its layers fit the chip
    self.shape_ok = all(self.cfg[k] == v for k, v in CHIP_SHAPE.items())
    if path == "fused" and not self.shape_ok: raise ValueError(f"{self.name} is not {CHIP_SHAPE}: the fused blocks were written for that shape (matmuls is)")
    if path == "matmuls" or (path == "auto" and not (self.fits and self.shape_ok)): self.path = "matmuls"
    else: self.path = path
    if self.path in ("auto", "chip"):
      if not self.shape_ok:
        if self.path == "chip": raise ValueError(f"{self.name} is not {CHIP_SHAPE}, the shape the whole-model generator was written for")
      else:
        from coral.tpu import runner
        import stories_chip
        from stories_chip import Chip, calibration
        from coral.codegen import layer as LY
        stories_chip.programs = chip_programs            # built here, and kept: see chip_programs
        r = runner()                                     # the device: None with MOCKCORAL=1, then the chip's bit model runs on the PC
        _, lw = LY.load_checkpoint(self.path_file)
        self.chip = Chip(lw, *calibration(lw), self.cfg["max_context"], mock=r is None, local=True, tpu=r and r.tpu)
    if self.path == "chip" and self.chip is None: self.path = "fused"
    if self.path == "matmuls" and not self.fits:
      print(f"{self.name}: {layer_bytes(self.cfg, self.w) / 1e6:.1f} MB of layer weights, more than the chip keeps: they cross usb on every "
            f"step, so one prompt runs about 35 times slower than TinyStories-15M's on the chip (42M: 9 words per second), and a batch "
            f"pays that once for all its rows")

  @property
  def max_context(self) -> int: return self.cfg["max_context"]

  def _batch(self, B:int):
    """(jitted forward, token ids out?) for B prompts: one tinygrad model per batch size, each with its own KV cache"""
    if B not in self._batches:
      from tinygrad import nn, TinyJit
      ids = self.path != "matmuls" and B >= self.argmax_from
      m = build(self.cfg, self.w, nn.Linear, jit=False)
      quantize(m, self.cfg, self.w, self.ranges or calibrate(self.path_file, self.cfg, self.w, self.tok, self.calib_text), "fused" if self.path == "auto" else self.path, ids)
      self._batches[B] = (TinyJit(lambda t, pos: m.forward(t, pos, float("nan"), 0, 0.8, 0.0, 0.0).realize()), ids)
    return self._batches[B]

  def _chip(self):
    """the chip's weights fill the tiles: tinycoral's runner forgets its own, and will send them again when a batch needs them.
    Quietly: this happens in the middle of a text someone may be printing as it comes"""
    import contextlib, io
    from coral.tpu import runner
    r = runner()
    if r is not None and r.owner != "chip":
      with contextlib.redirect_stdout(io.StringIO()): self.chip.upload()
      r._own("chip")
    return r

  def generate(self, prompt:str, max_new_tokens:int=200, temperature:float=0.0, seed:int|None=None, top_k:int=0) -> str:
    """the prompt, continued by the model: a story in llama2.c's TinyStories, up to max_new_tokens or until the model ends it"""
    return "".join(self.stream(prompt, max_new_tokens, temperature, seed, top_k))

  def stream(self, prompt:str, max_new_tokens:int=200, temperature:float=0.0, seed:int|None=None, top_k:int=0):
    """generate() as an iterator of text pieces (one per token on the chip path), for a terminal or an http stream"""
    with self.lock:
      if self.chip is not None: yield from self._chip_stream(prompt, max_new_tokens, temperature, seed, top_k)
      else: yield from (piece for _, piece in self._batch_stream([prompt], max_new_tokens, temperature, seed, top_k))

  def _chip_stream(self, prompt:str, steps:int, temperature:float, seed:int|None, top_k:int):
    toks, rng, n, st, plen = self.tok.encode(prompt), np.random.default_rng(seed), 0, None, len(self.tok.encode(prompt))
    self._chip(); self.ended = False                            # first: the batch pass may have put other weights on the chip
    for pos in range(min(plen + steps - 1, self.max_context)):   # at most steps new tokens: the first comes with the prompt's last
      if pos == plen - 1: st = time.perf_counter()    # every token of the prompt fills the cache: time what follows it
      lg = self.chip.step(toks[pos], pos).astype(np.float64)
      if pos < len(toks) - 1: continue
      if top_k and top_k < lg.size: lg[np.argsort(-lg)[top_k:]] = -np.inf
      nxt = int(np.argmax(lg if temperature <= 0 else lg / temperature + rng.gumbel(size=lg.shape)))
      if nxt == END: self.ended = True; break
      piece = self.tok.decode(toks[-1], nxt); toks.append(nxt); n += 1
      yield piece
    self.last = dict(path="chip", tokens=n, seconds=time.perf_counter() - st if st else 0.0, tok_s=n / (time.perf_counter() - st) if st and n else 0.0,
                     prompt_tokens=plen, finished=self.ended)

  def _batch_stream(self, prompts:list[str], steps:int, temperature:float, seed:int|None, top_k:int):
    """B prompts in parallel: one decoding step runs the B rows' matmuls together. Yields (row, text piece), '' for a row that
    is still reading its prompt or has finished"""
    from tinygrad import Tensor, Variable
    from coral import fused
    B, rng = len(prompts), np.random.default_rng(seed)
    fwd, ids = self._batch(B)
    if ids: fused.SAMPLE.update(temperature=temperature, rng=rng)
    ps = [self.tok.encode(p) for p in prompts]
    seqs, done = [p[:1] for p in ps], [False] * B
    ts, steps_done = [], 0
    for pos in range(min(steps + max(map(len, ps)), self.max_context - 1)):
      t = time.perf_counter()
      out = fwd(Tensor(np.array([[s[-1]] for s in seqs], np.int32)), Variable("start_pos", 0, self.max_context - 1).bind(pos)).numpy()
      if ids: nxt = out[:, -1]
      elif temperature <= 0 and not top_k: nxt = out[:, -1, :].argmax(1)
      else:
        # a sample is drawn among the CANDIDATES of every row: the best few hundred of 32 000, what a temperature leaves any chance to
        lg, k = out[:, -1, :], min(top_k or 256, out.shape[-1])
        top = np.argpartition(-lg, k - 1, axis=1)[:, :k]
        score = np.take_along_axis(lg, top, 1).astype(np.float64)
        pick = score.argmax(1) if temperature <= 0 else (score / temperature + rng.gumbel(size=score.shape)).argmax(1)
        nxt = top[np.arange(B), pick]
      ts.append(time.perf_counter() - t)
      for i, s in enumerate(seqs):
        if pos + 1 < len(ps[i]): s.append(ps[i][pos + 1]); yield i, ""; continue      # still reading the prompt
        if done[i]: yield i, ""; continue
        if int(nxt[i]) == END: done[i] = True; yield i, ""; continue                  # the model ended this story
        s.append(int(nxt[i])); yield i, self.tok.decode(s[-2], s[-1])
      steps_done += 1
      if all(done): break
    step = float(np.median(ts[3:])) if len(ts) > 3 else float(np.mean(ts))
    self.last = dict(path=self.path, batch=B, step_ms=step * 1e3, tok_s=B / step if step else 0.0, seconds=sum(ts), steps=steps_done,
                     prompt_tokens=sum(map(len, ps)), finished=list(done))

  def generate_batch(self, prompts:list[str], max_new_tokens:int=200, temperature:float=0.8, seed:int|None=None, top_k:int=0) -> list[str]:
    """several continuations at once: 256 TinyStories in parallel run about eight times faster than one by one"""
    if len(prompts) == 1 and self.chip is not None: return [self.generate(prompts[0], max_new_tokens, temperature, seed, top_k)]
    outs = [""] * len(prompts)
    with self.lock:
      for i, piece in self._batch_stream(prompts, max_new_tokens, temperature, seed, top_k): outs[i] += piece
    return outs

  def count(self, text:str) -> int: return len(self.tok.encode(text))
