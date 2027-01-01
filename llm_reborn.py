# small language models on the Coral Edge TPU, from Python 3.12 on Windows: a llama2.c checkpoint (karpathy's TinyStories, or
# one of yours) on the stick, behind one object. Built on tinycoral: its runtime and quantized layers, its whole-model generator.
#   TinyLM().generate("Once upon a time")                 the whole transformer in one Edge TPU program per token: 300 tok/s
#   TinyLM().generate_batch(["Once upon a time"] * 256)   three fused programs per layer over 16 tiles of resident weights
#   TinyLM("tinystories260k")                             another checkpoint, grouped query heads included, if it fits the chip
# What the stick can hold decides the speed: about 6 MB of layer weights stay on the chip and every call is short (TinyStories-15M:
# 300 words per second). Beyond that the weights cross usb on every step: TinyStories-42M, 25 MB, runs at 9 words per second for
# one prompt, and a batch pays the crossing once for all its rows. One TinyLM per process: the stick is one device, and tinycoral's
# fused blocks live in a global registry.
import os, sys, json, re, time, hashlib, heapq, pathlib, struct, threading
# the classifier is a matrix-vector product of 37 MB (32,000 x 288 float32): OpenBLAS with every core loses more time waking
# them than they bring (4 December 2026, 32 logical cores: 0.67 ms a call every 3 ms, 0.49 with 8). Set before numpy is
# loaded: the one who imported numpy first decides, and OPENBLAS_NUM_THREADS in the environment wins
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(min(8, os.cpu_count() or 8)))
import numpy as np

from coral import paths, model_files
HERE = pathlib.Path(__file__).resolve().parent
TINYCORAL = HERE / "tinycoral"
MODELS = paths.models_dir()                               # coral/paths.py: a checkout's tinycoral\models, CORALTPU_MODELS, or the user's folder
KNOWN = {"tinystories15m": ("stories15M.bin", "tokenizer.bin"),          # 15M parameters, 6 layers of 5.97 MB: every path runs
         "tinystories260k": ("stories260K.bin", "tok512.bin"),          # 260K parameters, 8 heads over 4 of memory
         "tinystories42m": ("stories42M.bin", "tokenizer.bin"),         # 42M: 25 MB of layers, too much for the chip
         # the French models (get_models.py --fr): the six layers of the 15M around a vocabulary of 16,384 pieces, read next to each
         "tinystories-fr-11m": ("tinystories-fr-11m.bin", "tinystories-fr-11m.tokenizer.bin"),
         "tinystories-fr-11m-layers": ("tinystories-fr-11m-layers.bin", "tinystories-fr-11m-layers.tokenizer.bin"),  # fine-tuned for one program a layer
         "fr-base-16k": ("fr-base-16k.bin", "fr-base-16k.tokenizer.bin")}                                           # the base before the stories
CHIP_SHAPE = dict(dim=288, hidden_dim=768, n_heads=6, n_kv_heads=6)   # what tinycoral's whole-model generator (coral/codegen/layer.py) was written for
ON_CHIP = 7_400_000                                   # bytes of layer weights the fused blocks can keep resident (16 tiles of 496 640 B)
CALIB = ("Once upon a time there was a little girl named Lily. She loved to play outside in the park.|"
         "Tom had a red ball. He liked to throw it high in the sky. One day the ball got stuck in a tree.")   # tinycoral's text
END = 1                                               # llama2.c's BOS token ends a story
CANDIDATS = 256                                       # what a sample is drawn among, and what a guide looks at


def model_path(model:str|pathlib.Path) -> pathlib.Path:
  """a name of KNOWN, a file name in the models folder, or a path. A model coral.model_files knows (the TinyStories
  ones, the French ones) is fetched into that folder the first time it is asked for"""
  if isinstance(model, str): model_files.ensure_model(model)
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
  for p in (TINYCORAL / "tinygrad-src",):
    # last, not first: a tinygrad installed by pip (or editable) already carries the CORAL device (coral.install put
    # ops_coral.py next to it); only extra.models.llama exists in the source tree alone. First, the worker processes tinygrad
    # spawns imported that copy without ops_coral.py and died before answering: the pool waited forever
    # (Ubuntu 24.04, tinygrad pip-installed, 17 December 2026)
    if str(p) not in sys.path: sys.path.append(str(p))

def use_stick(clock:str):
  """the stick as tinygrad's device, at `clock`, with a compiler for the kernels that stay on the PC. coral.device reads
  CORAL_CLOCK when it is imported, so this comes first; tinygrad may have been imported before (by something else, without
  the stick in mind) and its device is redesignated then. Without tinygrad (the package alone: `pip install .`), nothing is
  designated: the chip path and the vision models need none"""
  os.environ["CORAL_CLOCK"] = clock
  os.environ["DEV"] = "CORAL"
  os.environ.setdefault("WQKV", "1")
  try: import tinygrad
  except ImportError: return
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
  """llama2.c's tokenizer.bin. encode() is run.c's algorithm in O(N log N) via a min-heap + doubly-linked list: it gave the exact
  same tokens as the Llama-2 tokenizer of Hugging Face on 154 texts of English and French (54 530 tokens)"""
  def __init__(self, path:pathlib.Path, vocab_size:int):
    raw, off = path.read_bytes(), 4
    self.vocab, self.scores = [], []
    for _ in range(vocab_size):
      score, n = struct.unpack_from("fi", raw, off); off += 8
      self.vocab.append(raw[off:off + n]); self.scores.append(score); off += n
    self.lookup = {t: i for i, t in enumerate(self.vocab)}
    self._byte_toks = [self.lookup.get(f"<0x{x:02X}>".encode()) for x in range(256)]
    self.en_attente = bytearray()                                   # bytes of a character that comes in byte tokens
  def encode(self, text:str) -> list[int]:
    if not text: return [END]
    lookup, vocab, scores, byte_toks = self.lookup, self.vocab, self.scores, self._byte_toks
    ids = [lookup[b" "]]                                            # llama2.c prepends a dummy space
    for ch in text:
      b = ch.encode("utf-8")                                        # a character when the vocabulary has it: "é" is one token
      t = lookup.get(b)
      if t is not None: ids.append(t)
      else:
        for x in b: ids.append(byte_toks[x])                        # otherwise its bytes
    n = len(ids)
    if n < 2: return [END] + ids
    prv, nxt, alive, heap = list(range(-1, n - 1)), list(range(1, n)) + [-1], [True] * n, []
    for i in range(n - 1):
      j = lookup.get(vocab[ids[i]] + vocab[ids[i + 1]])
      if j is not None: heapq.heappush(heap, (-scores[j], i, ids[i], ids[i + 1], j))
    while heap:                                                     # greedy merges by score (leftmost tie-break, as run.c / HF)
      _, i, a, b, j = heapq.heappop(heap)
      if not alive[i]: continue
      r = nxt[i]
      if r == -1 or not alive[r] or ids[i] != a or ids[r] != b: continue
      ids[i] = j
      alive[r] = False
      rr = nxt[r]
      nxt[i] = rr
      if rr != -1: prv[rr] = i
      l = prv[i]
      if l != -1:
        jl = lookup.get(vocab[ids[l]] + vocab[j])
        if jl is not None: heapq.heappush(heap, (-scores[jl], l, ids[l], j, jl))
      if rr != -1:
        jr = lookup.get(vocab[j] + vocab[ids[rr]])
        if jr is not None: heapq.heappush(heap, (-scores[jr], i, j, ids[rr], jr))
    out, i = [END], 0
    while i != -1:
      out.append(ids[i]); i = nxt[i]
    return out
  def reset(self): self.en_attente.clear()
  @staticmethod
  def _drain_bytes(buf:bytearray) -> str:
    """decode complete UTF-8 chars from buf, immediately replacing invalid bytes while buffering valid incomplete tails"""
    out = []
    while buf:
      try:
        out.append(bytes(buf).decode("utf-8")); buf.clear(); break
      except UnicodeDecodeError as e:
        if e.start > 0:
          out.append(bytes(buf[:e.start]).decode("utf-8")); del buf[:e.start]; continue
        if e.reason == "unexpected end of data" and len(buf) < 4: break
        out.append("\ufffd"); del buf[:max(1, e.end)]
    return "".join(out)
  def flush(self, attente:bytearray|None=None) -> str:
    buf = self.en_attente if attente is None else attente
    if not buf: return ""
    texte = bytes(buf).decode("utf-8", errors="replace"); buf.clear()
    return texte
  def decode(self, prev:int, tok:int, attente:bytearray|None=None) -> str:
    piece = self.vocab[tok]
    if prev == END and piece.startswith(b" "): piece = piece[1:]
    buf = self.en_attente if attente is None else attente
    if len(piece) == 6 and piece.startswith(b"<0x") and piece.endswith(b">"):   # a byte: hold only while UTF-8 sequence is incomplete
      buf.append(int(piece[3:5], 16))
      return self._drain_bytes(buf)
    prefix = self.flush(buf)
    return prefix + piece.decode("utf-8", errors="replace")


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
  os.environ.setdefault("WQKV", "1")                        # q, k, v in one matmul (tinygrad's WQKV): what the fused block replaces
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

def ranges_next_to(path:pathlib.Path) -> dict|None:
  """the quantization ranges kept next to a checkpoint (<stem>.ranges.json): those a run of train\\qat.py trained under.
  On the stick the batch path must use them: a model fine-tuned under given ranges is worth less under others (measured
  on 29 November 2026: 1.034 against 1.119)"""
  f = path.with_name(path.stem + ".ranges.json")
  if not f.is_file(): return None
  return {k: tuple(v) for k, v in json.loads(f.read_text(encoding="utf-8")).items()}

def tokenizer_next_to(path:pathlib.Path) -> pathlib.Path|None:
  """a custom llama2.c tokenizer.bin kept next to a checkpoint (<stem>.tokenizer.bin), for checkpoints trained with a
  vocabulary other than Llama-2's 32,000"""
  f = path.with_name(path.stem + ".tokenizer.bin")
  return f if f.is_file() else None

def calibrate(path:pathlib.Path, cfg:dict, w:dict, tok:Tokenizer, text:str=CALIB) -> dict:
  """(lowest and highest input, lowest and highest output) of every matmul, from the float model run over `text`.
  Cached per checkpoint: tinycoral keys this cache by the text alone, so a second model read the first one's ranges.
  The ranges kept next to the checkpoint (ranges_next_to) come first"""
  keep = ranges_next_to(path)
  if keep: return keep
  h = hashlib.sha1()
  with path.open("rb") as f:
    while chunk := f.read(1 << 20): h.update(chunk)
  h.update(json.dumps([cfg, text]).encode())
  key = h.hexdigest()[:12]
  cache = MODELS / f"calib_reborn_{key}.json"
  MODELS.mkdir(parents=True, exist_ok=True)
  if cache.exists(): return {k: tuple(v) for k, v in json.loads(cache.read_text()).items()}
  from tinygrad import Tensor
  use_compiler()                                   # build() reads tinygrad's extra/models/llama.py: on the path only once this ran (1 December 2026: a checkpoint never calibrated before, in a fine-tune that skips the chip path)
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

def fused_blocks(cfg:dict, w:dict, ranges:dict):
  """tinycoral's fused blocks of every layer in coral.fused's registry, where their programs come from: the q, k, v matmul,
  wo, the FFN. Their quantizations: the calibration ranges, widened by 5 % as tinycoral's examples do"""
  from coral import fused
  pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
  ispan = lambda *ks: pad(min(ranges[k][0] for k in ks), max(ranges[k][1] for k in ks))
  span = lambda *ks: pad(min(ranges[k][2] for k in ks), max(ranges[k][3] for k in ks))
  fq = fused_qkv(w, cfg)
  for l in range(cfg["n_layers"]):
    p, q = f"layers.{l}.", f"{l}."
    fused.conv_block(f"L{l}.qkv", fq[p + "attention.wqkv.weight"], ispan(q + "wqkv"), span(q + "wqkv"))
    fused.conv_block(f"L{l}.wo", w[p + "attention.wo.weight"], ispan(q + "wo"), span(q + "wo"))
    fused.ffn_block(f"L{l}.ffn", w[p + "feed_forward.w1.weight"], w[p + "feed_forward.w3.weight"], w[p + "feed_forward.w2.weight"],
                    ispan(q + "w1", q + "w3"), span(q + "w1"), span(q + "w3"), ispan(q + "w2"), span(q + "w2"))

def quantize(model, cfg:dict, w:dict, ranges:dict, path:str, argmax_on_chip:bool=False):
  """the float model's matmuls become Edge TPU programs: fused blocks (three per layer), or one program each. The classifier
  stays on the PC, or becomes an on-chip block-argmax that answers token ids"""
  from coral.nn import QLinear, FusedBlock, FusedArgmax
  pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
  ispan = lambda *ks: pad(min(ranges[k][0] for k in ks), max(ranges[k][1] for k in ks))
  span = lambda *ks: pad(min(ranges[k][2] for k in ks), max(ranges[k][3] for k in ks))
  fq = fused_qkv(w, cfg)
  if path == "fused": fused_blocks(cfg, w, ranges)
  for l in range(cfg["n_layers"]):
    p, q = f"layers.{l}.", f"{l}."
    if path == "fused":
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

class FusedNumpy:
  """the step of the batch path with tinygrad out of the loop: the three fused programs of every layer on the chip, run as
  coral.nn.FusedBlock runs them (onto the block's input grid, the chip, off its output grid), and what tinygrad did between them
  in numpy: the norms, RoPE, the attention over the memory of the conversation, the classifier. Measured on 29 November 2026 on
  63 rows: a step took 89 ms at the 20th position and 177 at the 200th, of which the chip's 19; the classifier alone took 53 in
  tinygrad's kernels, and the attention's share grew from 17 to 110 with the position"""
  numpy = True                                                   # _batch_stream reads the steps differently
  def __init__(self, cfg:dict, w:dict, ranges:dict, token_ids:np.ndarray|None=None):
    from coral import fused
    from coral.tpu import run_block
    fused_blocks(cfg, w, ranges)
    self._reg, self._run_block = fused.REGISTRY, run_block
    self.cfg, self.L, self.D, self.H = cfg, cfg["n_layers"], cfg["dim"], cfg["n_heads"]
    self.hd, self.rep = self.D // self.H, cfg["n_heads"] // cfg["n_kv_heads"]
    self._inv_sqrt_hd = np.float32(self.hd ** -0.5)
    self.emb = np.ascontiguousarray(w["tok_embeddings.weight"], np.float32)
    self.out, self.norm = np.ascontiguousarray(w["output.weight"].T, np.float32), np.ascontiguousarray(w["norm.weight"], np.float32)
    self.token_ids = token_ids                                  # the checkpoint's tokens (tokens_next_to): the classifier's rows for those only
    self.out_r = None if token_ids is None else np.ascontiguousarray(self.out[:, token_ids].T)
    self.ga = np.stack([w[f"layers.{l}.attention_norm.weight"] for l in range(self.L)]).astype(np.float32, copy=False)
    self.gf = np.stack([w[f"layers.{l}.ffn_norm.weight"] for l in range(self.L)]).astype(np.float32, copy=False)
    self.freqs = (1.0 / (10000.0 ** (np.arange(0, self.hd, 2, dtype=np.float32)[: self.hd // 2] / self.hd))).astype(np.float32)
    angles = np.outer(np.arange(cfg["max_context"], dtype=np.float32), self.freqs)
    self._cos, self._sin = np.cos(angles), np.sin(angles)
    self.K = self.V = None                                       # the memory of the conversation, per layer: [L, B, memory heads, positions, hd]

  @staticmethod
  def rms(x:np.ndarray) -> np.ndarray: return x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(1e-5))

  def block(self, name:str, x:np.ndarray, next_block:str|None=None) -> np.ndarray:
    """a fused block as FusedBlock runs it, optionally prefetching `next_block` over USB while the host computes."""
    b = self._reg[name]
    (si, zi), (so, zo) = b.in_q, b.out_q
    xq = np.clip(np.rint(x / np.float32(si) + np.float32(zi)), 0, 255).astype(np.uint8)
    return (self._run_block(name, xq, next_block=next_block).astype(np.float32) - zo) * np.float32(so)

  def _kv_cap(self, need:int) -> int:
    mc = self.cfg["max_context"]
    cap = 32
    while cap < need and cap < mc: cap <<= 1
    return min(cap, mc)

  def ensure_kv(self, B:int, pos:int=0):
    """Allocate/grow KV cache dynamically in capacity buckets (32->64->128->256).
    K is stored transposed as [L, B, nkv, hd, cap] (contiguous along P for -47% Q@K^T latency at P=200);
    V is stored as [L, B, nkv, cap, hd]."""
    need = pos + 1
    if self.K is None or self.K.shape[1] < B:
      cap = self._kv_cap(need)
      self.K = np.zeros((self.L, B, self.cfg["n_kv_heads"], self.hd, cap), np.float32)
      self.V = np.zeros((self.L, B, self.cfg["n_kv_heads"], cap, self.hd), np.float32)
    elif self.K.shape[-1] < need:
      old_cap = self.K.shape[-1]
      new_cap = self._kv_cap(need)
      Bcur = self.K.shape[1]
      nK = np.zeros((self.L, Bcur, self.cfg["n_kv_heads"], self.hd, new_cap), np.float32)
      nV = np.zeros((self.L, Bcur, self.cfg["n_kv_heads"], new_cap, self.hd), np.float32)
      nK[..., :old_cap] = self.K
      nV[:, :, :, :old_cap, :] = self.V
      self.K, self.V = nK, nV

  def broadcast_kv(self, B:int, pos:int):
    """Copy row 0's K/V at `pos` to rows 1..B-1 (shared prompt prefill)."""
    self.K[:, 1:B, :, :, pos] = self.K[:, 0:1, :, :, pos]
    self.V[:, 1:B, :, pos, :] = self.V[:, 0:1, :, pos, :]

  def __call__(self, tok:np.ndarray, pos:int, logits:bool=True) -> np.ndarray|None:
    """tok [B, 1] -> the logits of every row's next token [B, 1, vocabulary] (or None when logits=False during prefill)"""
    B, D, H, hd, rep = tok.shape[0], self.D, self.H, self.hd, self.rep
    nkv = self.cfg["n_kv_heads"]
    self.ensure_kv(B, pos)
    x = self.emb[tok[:, 0]]                                        # [B, D], already float32
    cs, sn = self._cos[pos], self._sin[pos]
    def rope(u:np.ndarray) -> np.ndarray:                           # llama2.c's pairs (2j, 2j+1), as tinygrad's llama turns them
      a, b = u[..., 0::2], u[..., 1::2]
      out = np.empty_like(u)
      out[..., 0::2] = a * cs - b * sn
      out[..., 1::2] = a * sn + b * cs
      return out
    for l in range(self.L):
      h = self.block(f"L{l}.qkv", self.rms(x) * self.ga[l], next_block=f"L{l}.wo").reshape(B, nkv, rep + 2, hd)
      q, k, v = h[:, :, :rep], h[:, :, rep], h[:, :, rep + 1]
      self.K[l, :B, :, :, pos], self.V[l, :B, :, pos, :] = rope(k), v
      Kt, V = self.K[l, :B, :, :, :pos + 1], self.V[l, :B, :, :pos + 1, :]  # Kt: [B, nkv, hd, P], V: [B, nkv, P, hd]
      # Pre-scale q before matmul (multiplies [B, nkv, rep, hd] instead of [B, nkv, rep, P]) and use contiguous-P Kt.
      s = (rope(q) * self._inv_sqrt_hd) @ Kt                       # [B, nkv, rep, P]
      p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
      x = x + self.block(f"L{l}.wo", (p @ V).reshape(B, D), next_block=f"L{l}.ffn")
      nxt_blk = f"L{l + 1}.qkv" if l + 1 < self.L else ("L0.qkv" if logits else None)
      x = x + self.block(f"L{l}.ffn", self.rms(x) * self.gf[l], next_block=nxt_blk)
    if not logits: return None
    hn = self.rms(x) * self.norm
    if self.token_ids is None: return (hn @ self.out)[:, None, :]
    return (hn @ self.out_r.T)[:, None, :]              # compact: the logits of the checkpoint's tokens, in the order of token_ids


def residual_next_to(path:pathlib.Path) -> list|None:
  """the ranges of the residual stream kept next to a checkpoint (<stem>.res.json: train\\residual_ranges.py writes them), one
  {tensor: [lowest, highest]} a layer for X (the layer's input), a (wo's output), x1 (X + a), y (the FFN's output) and x2
  (x1 + y). The batch path with one program a layer (FusedLayers) needs them: there the residual stream crosses in 8 bits"""
  f = path.with_name(path.stem + ".res.json")
  if not f.is_file(): return None
  return json.loads(f.read_text(encoding="utf-8"))

def layers_next_to(path:pathlib.Path) -> bool:
  """whether the checkpoint was fine-tuned for the batch path with one program a layer: an empty <stem>.layers file next to it
  (train\\qat.py --paths layers writes one), so that every TinyLM takes that path by default: such a model is worth nothing
  under the three-program path (measured on 30 November 2026: 1.049 against 1.188 nats)"""
  return path.with_name(path.stem + ".layers").is_file()


def layer_weights(cfg:dict, w:dict, l:int, fq:dict|None=None) -> tuple[dict, dict]:
  """the matmuls of the fused layer program of layer l in the program's order (wo, w1, w3, w2 and, unless l is the last layer,
  the next layer's q, k, v) and its constant vectors: c1 = sqrt(D) . ffn_norm weight, c2 = sqrt(D) . next attention_norm weight"""
  last, p = l == cfg["n_layers"] - 1, f"layers.{l}."
  Wt = {"wo": w[p + "attention.wo.weight"], "w1": w[p + "feed_forward.w1.weight"], "w3": w[p + "feed_forward.w3.weight"], "w2": w[p + "feed_forward.w2.weight"]}
  c = {"c1": np.sqrt(cfg["dim"]) * w[p + "ffn_norm.weight"].astype(np.float64)}
  if not last:
    Wt["wqkv"] = (fq if fq is not None else fused_qkv(w, cfg))[f"layers.{l + 1}.attention.wqkv.weight"]
    c["c2"] = np.sqrt(cfg["dim"]) * w[f"layers.{l + 1}.attention_norm.weight"].astype(np.float64)
  return Wt, c

def layer_quants(cfg:dict, w:dict, ranges:dict, residual:list, fq:dict|None=None) -> list[dict]:
  """the quantization ((scale, zero point), or (lowest, highest) for the q, k, v of the first layer) of every tensor of the fused
  layer programs, layer by layer: the residual tensors on their calibrated range (widened as every range is), the rest as
  tinycoral's three blocks take it. train\\quant_twin.py's twin of this path and FusedLayers read the same"""
  from coral import fused
  from coral.codegen import fused_layer as G
  pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
  ispan = lambda *ks: pad(min(ranges[k][0] for k in ks), max(ranges[k][1] for k in ks))
  span = lambda *ks: pad(min(ranges[k][2] for k in ks), max(ranges[k][3] for k in ks))
  if fq is None: fq = fused_qkv(w, cfg)
  quants = []
  for l in range(cfg["n_layers"]):
    last, n = l == cfg["n_layers"] - 1, f"{l + 1}."      # n: the next layer's matmuls in the ranges (keys "1.wqkv", ...)
    quant = {k: fused.quantize_params(*pad(*residual[l][k])) for k in ("X", "a", "x1", "y", "x2")}
    if l > 0: quant["X"] = quants[l - 1]["x2"]           # layer l's uint8 X is layer l-1's raw uint8 x2 without requantization
    quant.update(P=fused.quantize_params(*ispan(f"{l}.wo")), n1=G.NORM_Q, r1=fused.quantize_params(*ispan(f"{l}.w1", f"{l}.w3")),
                 h1=fused.quantize_params(*span(f"{l}.w1")), h3=fused.quantize_params(*span(f"{l}.w3")), g=(1 / 256, 0),
                 act=fused.quantize_params(*fused.silu_range(*span(f"{l}.w1"))), m=fused.quantize_params(*ispan(f"{l}.w2")))
    if not last: quant.update(n2=G.NORM_Q, r2=fused.quantize_params(*ispan(n + "wqkv")), qkv=fused.quantize_params(*span(n + "wqkv")))
    Wt, c = layer_weights(cfg, w, l, fq)
    quant.update({k: fused.quantize_params(float(t.min()), float(t.max())) for k, t in Wt.items()})
    quant.update({k: fused.quantize_params(float(t.min()), float(t.max())) for k, t in c.items()})
    quants.append(quant)
  return quants

class FusedLayers(FusedNumpy):
  """the batch path with ONE program a layer, from our generator (tinycoral's coral.codegen.fused_layer: the wo matmul, the
  residual's addition, the norm, the FFN and its activation, the residual again, the norm and the next layer's q, k, v, the
  same bytes as edgetpu_compiler's): six calls to the chip a step instead of eighteen, every layer's weights staying on the
  chip together. What it costs: the residual stream goes through the usb link in 8 bits, so the checkpoint needs the ranges of
  its residual tensors (residual_next_to); the q, k, v of the first layer, read on the embedding that stays on the host, are
  a matmul of the host. Measured on 30 November 2026 on the private French model: the chip's part of a step goes from 8.1 ms
  to 4.4 ms over 16 rows"""
  def __init__(self, cfg:dict, w:dict, ranges:dict, residual:list, token_ids:np.ndarray|None=None):
    from coral import fused
    from coral.codegen import fused_layer as G
    from coral.runtime import run_executable, prepare, prefetch, pending, flush, _async_plan
    from coral.programs import bucket
    from coral.tpu import runner, MOCK_STATS
    self._run_exe, self._bucket, self._runner, self._mock_stats = run_executable, bucket, runner, MOCK_STATS
    self._prepare, self._prefetch, self._pending, self._flush, self._async_plan = prepare, prefetch, pending, flush, _async_plan
    self.cfg, self.L, self.D, self.H = cfg, cfg["n_layers"], cfg["dim"], cfg["n_heads"]
    assert (self.D, cfg["hidden_dim"], self.H == cfg["n_kv_heads"]) == (288, 768, True), "fused_layer is written for 288 / 768"
    self.hd, self.rep = self.D // self.H, 1
    self._inv_sqrt_hd = np.float32(self.hd ** -0.5)
    self.emb = np.ascontiguousarray(w["tok_embeddings.weight"], np.float32)
    self.out, self.norm = np.ascontiguousarray(w["output.weight"].T, np.float32), np.ascontiguousarray(w["norm.weight"], np.float32)
    self.token_ids = token_ids
    self.out_r = None if token_ids is None else np.ascontiguousarray(self.out[:, token_ids].T)
    self.ga = np.stack([w[f"layers.{l}.attention_norm.weight"] for l in range(self.L)]).astype(np.float32, copy=False)
    self.gf = np.stack([w[f"layers.{l}.ffn_norm.weight"] for l in range(self.L)]).astype(np.float32, copy=False)
    self.freqs = (1.0 / (10000.0 ** (np.arange(0, self.hd, 2, dtype=np.float32)[: self.hd // 2] / self.hd))).astype(np.float32)
    angles = np.outer(np.arange(cfg["max_context"], dtype=np.float32), self.freqs)
    self._cos, self._sin = np.cos(angles), np.sin(angles)
    self.K = self.V = None
    pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ispan = lambda *ks: pad(min(ranges[k][0] for k in ks), max(ranges[k][1] for k in ks))
    span = lambda *ks: pad(min(ranges[k][2] for k in ks), max(ranges[k][3] for k in ks))
    fq = fused_qkv(w, cfg)
    self.quants = layer_quants(cfg, w, ranges, residual, fq)
    self.blobs, self.consts = [], []
    for l in range(self.L):
      quant = self.quants[l]; Wt, c = layer_weights(cfg, w, l, fq)
      self.blobs.append(G.layer_params(*[fused.quant(Wt[k], *quant[k]) for k in Wt], zps=tuple(quant[k][1] for k in Wt)))
      self.consts.append(G.layer_constants(fused.quant(c["c1"], *quant["c1"]), quant["c1"], quant["r1"],
                                           *([] if l == self.L - 1 else [fused.quant(c["c2"], *quant["c2"]), quant["c2"], quant["r2"]])))
    self.specs = G.layer_specs(self.L)
    self.plan = G.plan_layers(self.specs)
    assert not (bad := G.check_layer_plan(self.specs, self.plan)), bad
    self.exe: dict[int, list] = {}
    self._inbuf: dict[int, np.ndarray] = {}
    self._w, self._fq = w, fq                                       # kept for MOCKCORAL=1 lazy numpy fallback
    # the first layer's q, k, v on the host, with the quantizations of the chip's block (coral.fused.conv_block): its input is the
    # embedding of the current token, its output the first layer program does not make
    self.qe0 = (fused.quantize_params(*ispan("0.wqkv")), fused.quantize_params(*span("0.wqkv")))
    W0 = fq["layers.0.attention.wqkv.weight"]; qw0 = fused.quantize_params(float(W0.min()), float(W0.max()))
    self.W0 = fused.dequant(fused.quant(W0, *qw0), qw0).astype(np.float32)
    self.W0_T = np.ascontiguousarray(self.W0.T)

  @staticmethod
  def q8(x:np.ndarray, q:tuple) -> np.ndarray: return np.clip(np.rint(x / q[0]) + q[1], 0, 255).astype(np.uint8)
  @staticmethod
  def dq8(x:np.ndarray, q:tuple) -> np.ndarray: return (x.astype(np.float32) - q[1]) * np.float32(q[0])

  def programs(self, Mp:int) -> list:
    """the six layer programs for Mp rows, their weights and constants in place: [(the execution program, [absolute gather index
    into the answer for each output], the caching program), ...]; generated once"""
    if Mp not in self.exe:
      from coral.codegen import fused_layer as G
      exes = G.gen_layer_set(self.specs, Mp, self.plan, {f"L{l}": self.quants[l] for l in range(self.L)})
      self.exe[Mp] = []
      for l, ex in enumerate(exes.values()):
        ex["PARAMETER_CACHING"].parameters, ex["EXECUTION_ONLY"].parameters = self.blobs[l], self.consts[l]
        infer, debut, sorties = ex["EXECUTION_ONLY"], 0, []
        self._prepare(infer)
        plan = self._async_plan(infer)
        infer._rt_can_prefetch = bool(plan and plan[0][0] and plan[0][0][0][0] == "inst")
        for o in infer.outputs:                          # the answer: x2's tile blocks, then qkv's; pre-offset by `debut`
          lay = o.output_layout
          s = np.array([lay["tile_byte_offset"][lay["y_tile"][y] + lay["x_tile"][x]] + lay["y_local_y_offset"][y] * lay["x_local_row_size"][x] + lay["x_local_byte_offset"][x]
                        for y in range(len(lay["y_tile"])) for x in range(len(lay["x_tile"]))], dtype=np.intp)
          sorties.append(debut + s[:, None] + np.arange(o.z, dtype=np.intp))
          debut += o.size_bytes
        self.exe[Mp].append((infer, sorties, ex["PARAMETER_CACHING"]))
    return self.exe[Mp]

  def _pack_in(self, att_q:np.ndarray, zp_p:int, X:np.ndarray, zp_x:int, Mp:int) -> memoryview:
    """pre-allocated (2*Mp, D) uint8 buffer: P padded with zp_p, then X padded with zp_x"""
    buf = self._inbuf.get(Mp)
    if buf is None:
      buf = np.empty((2 * Mp, self.D), np.uint8)
      self._inbuf[Mp] = buf
    B = len(att_q)
    buf[:B] = att_q
    if B < Mp: buf[B:Mp] = zp_p
    buf[Mp:Mp + B] = X
    if B < Mp: buf[Mp + B:] = zp_x
    return memoryview(buf).cast("B")

  def _mock_layer(self, l:int, att_q:np.ndarray, X:np.ndarray) -> tuple[np.ndarray, np.ndarray|None]:
    """uint8-grid numpy fallback of one fused layer when MOCKCORAL=1"""
    if not hasattr(self, "_mock"):
      from coral import fused
      self._mock = []
      for li in range(self.L):
        ql = self.quants[li]; Wt, c = layer_weights(self.cfg, self._w, li, self._fq)
        self._mock.append(({k: fused.dequant(fused.quant(Wt[k], *ql[k]), ql[k]).astype(np.float32) for k in Wt},
                           {k: fused.dequant(fused.quant(c[k], *ql[k]), ql[k]).astype(np.float32) for k in c}))
    Wt, c = self._mock[l]; q = self.quants[l]; nq = (1.0 / 128.0, 128)
    l2 = lambda u: u / np.sqrt((u * u).sum(-1, keepdims=True) + 1e-12)
    o = self.dq8(self.q8(self.dq8(att_q, q["P"]) @ Wt["wo"].T, q["a"]), q["a"])
    x1 = self.dq8(self.q8(self.dq8(X, q["X"]) + o, q["x1"]), q["x1"])
    r1 = self.dq8(self.q8(self.dq8(self.q8(l2(x1), nq), nq) * c["c1"], q["r1"]), q["r1"])
    h1 = self.dq8(self.q8(r1 @ Wt["w1"].T, q["h1"]), q["h1"])
    h3 = self.dq8(self.q8(r1 @ Wt["w3"].T, q["h3"]), q["h3"])
    g = self.dq8(self.q8(1.0 / (1.0 + np.exp(-np.clip(h1, -60.0, 60.0))), q["g"]), q["g"])
    act = self.dq8(self.q8(h1 * g, q["act"]), q["act"])
    m = self.dq8(self.q8(act * h3, q["m"]), q["m"])
    y = self.dq8(self.q8(m @ Wt["w2"].T, q["y"]), q["y"])
    X2 = self.q8(x1 + y, q["x2"])
    if l == self.L - 1: return X2, None
    r2 = self.dq8(self.q8(self.dq8(self.q8(l2(self.dq8(X2, q["x2"])), nq), nq) * c["c2"], q["r2"]), q["r2"])
    return X2, self.q8(r2 @ Wt["wqkv"].T, q["qkv"])

  def __call__(self, tok:np.ndarray, pos:int, logits:bool=True) -> np.ndarray|None:
    """tok [B, 1] -> the logits of every row's next token [B, 1, vocabulary] (or None when logits=False during prefill)"""
    B, D, H, hd = len(tok), self.D, self.H, self.hd
    Mp = self._bucket(max(B, 16))                      # the layer program exists from 16 rows: fewer rows are padded
    self.ensure_kv(B, pos)
    r = self._runner()
    if r is not None:
      exes = self.programs(Mp)
      owner_key = (id(self), "layers")
      if r.owner != owner_key:                         # the weights of the six layers go back on the chip when another path ran
        self._flush(r.tpu)
        r._own(None)                                   # invalidate before upload so a partial failure never looks cached
        for _, _, caching in exes: self._run_exe(r.tpu, caching)
        r._own(owner_key)
      r.stats["calls"] += 1
    else:
      exes = None
      self._mock_stats["calls"] += 1
    x = self.emb[tok[:, 0]]                                        # [B, D]
    cs, sn = self._cos[pos], self._sin[pos]
    def rope(u:np.ndarray) -> np.ndarray:                           # llama2.c's pairs (2j, 2j+1), as tinygrad's llama turns them
      a, b = u[..., 0::2], u[..., 1::2]
      out = np.empty_like(u)
      out[..., 0::2] = a * cs - b * sn
      out[..., 1::2] = a * sn + b * cs
      return out
    X = self.q8(x, self.quants[0]["X"])                             # the residual stream, in 8 bits from here
    for l in range(self.L):
      quant = self.quants[l]
      if l == 0:                                                    # q, k, v of the first layer: a matmul of the host
        h = self.dq8(self.q8(self.dq8(self.q8(self.rms(x) * self.ga[0], self.qe0[0]), self.qe0[0]) @ self.W0_T, self.qe0[1]), self.qe0[1])
      else: h = self.dq8(qkv, self.quants[l - 1]["qkv"])
      hh = h.reshape(B, -1, self.rep + 2, hd); q, k, v = hh[:, :, :self.rep].reshape(B, H, hd), hh[:, :, self.rep], hh[:, :, self.rep + 1]
      self.K[l, :B, :, :, pos], self.V[l, :B, :, pos, :] = rope(k), v
      Kt, V = self.K[l, :B, :, :, :pos + 1], self.V[l, :B, :, :pos + 1, :]  # Kt: [B, H, hd, P], V: [B, H, P, hd]
      s = ((rope(q) * self._inv_sqrt_hd)[:, :, None, :] @ Kt)[:, :, 0]      # [B, H, P]
      p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
      att = (p[:, :, None, :] @ V)[:, :, 0].reshape(B, D)
      att_q = self.q8(att, quant["P"])
      if r is None:
        X, qkv = self._mock_layer(l, att_q, X)
      else:
        infer, sorties, _ = exes[l]
        use_pref = self._pending(r.tpu, infer)
        out = np.frombuffer(self._run_exe(r.tpu, infer, self._pack_in(att_q, quant["P"][1], X, quant["X"][1], Mp), prefetched=use_pref), np.uint8)
        X = out[sorties[0][:B]]                                    # gather only the B active rows (skipping Mp - B padding rows)
        if l < self.L - 1:
          qkv = out[sorties[1][:B]]
          nxt_infer = exes[l + 1][0]
          if getattr(nxt_infer, "_rt_can_prefetch", False): self._prefetch(r.tpu, nxt_infer)
    if not logits: return None
    if r is not None and getattr(exes[0][0], "_rt_can_prefetch", False):
      self._prefetch(r.tpu, exes[0][0])
    x = self.dq8(X, self.quants[self.L - 1]["x2"])
    hn = self.rms(x) * self.norm
    if self.token_ids is None: return (hn @ self.out)[:, None, :]
    return (hn @ self.out_r.T)[:, None, :]              # compact: the logits of the checkpoint's tokens, in the order of token_ids


def _sources_digest(paths) -> str:
  """the bytes of the files, in order, hashed"""
  h = hashlib.sha1()
  for p in paths:
    p = pathlib.Path(p); h.update(p.name.encode()); h.update(p.read_bytes())
  return h.hexdigest()[:12]

def _generator_digest() -> str:
  """the sources of the program generator (coral/codegen, coral/isa): programs kept in a file must not outlive the code that
  made them. The attention's softmax changed on 4 December 2026 with the same weights: same key, other programs"""
  import importlib
  files = []
  for pkg in ("coral.codegen", "coral.isa"):
    files += sorted(pathlib.Path(importlib.import_module(pkg).__file__).parent.glob("*.py"))
  return _sources_digest(files)

def _programs_key(Ps:list[int], qm:list, qb:list, local:bool) -> str:
  """what the kept programs depend on: the quantizations, the number of layers, the number of positions, the kept cache,
  the generator's sources and the softmax the attention is given (a benchmark may swap coral.codegen.attention.softmax_words
  for another function of the same file: other programs — on 4 December 2026 two softmaxes were compared through one cache)"""
  import inspect
  from coral.codegen import attention as A
  try: which = f"{A.softmax_words.__name__}\n{inspect.getsource(A.softmax_words)}"
  except (TypeError, OSError): which = repr(A.softmax_words)
  return hashlib.sha1(json.dumps(["v2", len(qm), qm, qb, Ps, local, A.FIXED, _generator_digest(), which]).encode()).hexdigest()[:12]

def chip_programs(Ps:list[int], qm:list, qb:list, pl:list, workers:int=8, local:bool=False) -> dict:
  """{P: (caching, bitstreams, io, hints)} for every P in Ps: the whole-model generator's programs, one per number of positions.
  Caches one shared PARAMETER_CACHING blob and precomputed DMA hints per P compressed with zlib level 1 (~89 MB -> ~15 MB,
  ~140 ms decompress) so warm loads are fast and compact. Falls back to existing uncompressed .pickle files if present."""
  import pickle, zlib
  from coral.codegen import layer as LY
  from coral.codegen.fused import program_hints
  key = _programs_key(Ps, qm, qb, local)
  cache_z = MODELS / f"chip_programs_{key}.pickle.z"
  cache = MODELS / f"chip_programs_{key}.pickle"
  MODELS.mkdir(parents=True, exist_ok=True)
  if cache_z.exists():
    data = pickle.loads(zlib.decompress(cache_z.read_bytes()))
    pc = data["caching"]
    return {P: (pc, bss, io, hints) for P, (bss, io, hints) in data["items"].items()}
  if cache.exists():
    with cache.open("rb") as f: data = pickle.load(f)
    if isinstance(data, dict) and "caching" in data and "items" in data:
      pc = data["caching"]
      return {P: (pc, bss, io, hints) for P, (bss, io, hints) in data["items"].items()}
    return data
  st, items, pc0 = time.perf_counter(), {}, None
  for P in Ps:
    pc, bss, io = LY.gen_model(P, qb if P == 1 else qm, pl, local=local)
    if pc0 is None: pc0 = pc
    hints = program_hints(bss, "x", "out")
    items[P] = (bss, io, hints)
  payload = zlib.compress(pickle.dumps({"caching": pc0, "items": items}), level=1)
  tmp = cache_z.with_suffix(".tmp")
  tmp.write_bytes(payload)
  tmp.replace(cache_z)
  print(f"{len(Ps)} programs (P = {min(Ps)}..{max(Ps)}) generated in {time.perf_counter() - st:.1f} s "
        f"(kept in {cache_z.name}, {len(payload) / 1e6:.1f} MB)")
  return {P: (pc0, bss, io, hints) for P, (bss, io, hints) in items.items()}


def tokens_next_to(path:pathlib.Path) -> np.ndarray|None:
  """the token ids a checkpoint may write, kept next to it (<stem>.tokens.txt, one a line: train\\used_tokens.py makes it from the
  corpus's token file). The classifier then computes the logits of those only: 30 % of the vocabulary for a corpus of one
  domain, three times fewer weights to read at every step, and a token of another language can no longer come out"""
  f = path.with_name(path.stem + ".tokens.txt")
  if not f.is_file(): return None
  return np.unique(np.array([int(x) for x in f.read_text(encoding="utf-8-sig").split()], np.int64))

def chip_object(lw:dict, qm:list, qb:list, max_context:int, token_ids:np.ndarray|None, mock:bool, tpu, keep:bool=False):
  """the chip object (stories_chip.Chip: the whole model in one program per token), its classifier on the checkpoint's
  tokens only when there is a list of them: works on both the real stick and MOCKCORAL=1"""
  import stories_chip
  from coral.codegen import layer as LY
  from coral.runtime import run_executable
  if token_ids is None: return stories_chip.Chip(lw, qm, qb, max_context, mock=mock, local=True, tpu=tpu, keep=keep)
  class Restricted(stories_chip.Chip):
    def __init__(self, *a, token_ids, **k):
      super().__init__(*a, **k)
      self.token_ids = token_ids
      self.out_r = np.ascontiguousarray(self.out_w[token_ids])         # the classifier's rows for those tokens
      self.hors = np.full(self.out_w.shape[0], -np.inf, np.float32)     # every other logit
      self._run_exe = run_executable
    def step_compact(self, tok:int, pos:int, logits:bool=True) -> np.ndarray|None:
      t0, P, q = time.perf_counter(), pos + 1, self.quants(pos + 1)
      x, cos, sin = self.inputs(tok, pos)
      if self.mock:
        rows = lambda C: [C[l, :, :pos].transpose(1, 0, 2).reshape(pos, 288) if pos else None for l in range(self.L)]
        t1 = time.perf_counter()
        x_out, kv = LY.model_ref(x, cos, sin, rows(self.Kh), rows(self.Vh), self.Ws, q)
      else:
        buf = self._pack_step(x, cos, sin, P)
        t1 = time.perf_counter()
        raw = self._run(P, buf)
        if self._need_kv:
          x_out, kv = LY.model_outputs(raw, self.L)
        else:
          b = np.frombuffer(raw, np.uint8)
          x_out = b[:288] if len(b) == 288 + 2 * 288 * self.L else b[self._x_out_off:]
          kv = None
      t2 = time.perf_counter()
      if self._need_kv:
        self.Kh[:, :, pos], self.Vh[:, :, pos] = kv[:, :288].reshape(self.L, 6, 48), kv[:, 288:].reshape(self.L, 6, 48)
      if not logits:
        self.times["tpu"].append(t2 - t1); self.times["host"].append((t1 - t0) + (time.perf_counter() - t2))
        return None
      qo = q[-1]["out"]
      h = (x_out.astype(np.float32) - qo[1]) * np.float32(qo[0])
      compact = self.out_r @ (h / np.sqrt((h * h).mean() + np.float32(1e-5)) * self.norm_w)
      self.times["tpu"].append(t2 - t1); self.times["host"].append((t1 - t0) + (time.perf_counter() - t2))
      return compact
    def step(self, tok:int, pos:int) -> np.ndarray:
      logits = self.hors.copy()
      logits[self.token_ids] = self.step_compact(tok, pos, logits=True)
      return logits
  return Restricted(lw, qm, qb, max_context, token_ids=token_ids, mock=mock, local=True, tpu=tpu, keep=keep)

# *** the object ***
class TinyLM:
  """a llama2.c checkpoint on the stick. path: "chip" (the whole model in one program per token, one prompt at a time, only for
  CHIP_SHAPE), "fused", "matmuls", or "auto": chip for one prompt when the checkpoint has its shape, fused otherwise (matmuls
  when the layers are too heavy for the chip). One per process"""
  def __init__(self, model:str="tinystories15m", tokenizer:str|None=None, clock:str="max", path:str="auto", argmax_from:int=1 << 30, ranges:dict|None=None,
               calib_text:str|pathlib.Path|None=None, name:str|None=None, lean:bool=True, tokens:bool=True, layers:bool|None=None,
               keep:bool=True):
    """ranges: calibration ranges to use instead of this checkpoint's own (bench/llm_vs_upstream.py compares with tinycoral's).
    calib_text: what the float model is run on to find them, in the checkpoint's language and domain (a few passages
    separated by |, or their file; none: the file next to the checkpoint, see calib_text_for); name: what to call the model
    (its server id), the file name by default. lean: the batch path's steps in numpy between the chip's programs (FusedNumpy);
    False: tinygrad's, as tinycoral's examples do. tokens: False ignores the list of the checkpoint's tokens next to it
    (tokens_next_to), when there is one. layers: the batch path with one program a layer (FusedLayers) when the checkpoint
    has the ranges of its residual stream next to it (residual_next_to); without them, three programs a layer. None (default):
    so when a <stem>.layers file sits next to the checkpoint (layers_next_to), else three programs a layer; True and False decide.
    keep: the chip path keeps the conversation's memory on the chip between two tokens (3 December 2026: byte-identical outputs on
    256 positions, 8.34 -> 5.71 ms a call at the last); False sends it again at every token, as before"""
    self.path_file = model_path(model)
    self.tok_file = model_path(tokenizer) if tokenizer else (tokenizer_next_to(self.path_file) or MODELS / KNOWN.get(model.lower() if isinstance(model, str) else "", ("", "tokenizer.bin"))[1])
    self.cfg, self.w = load_checkpoint(self.path_file)
    self.tok = Tokenizer(self.tok_file, self.cfg["vocab_size"])
    self.name, self.argmax_from, self.lock, self.ranges = name or self.path_file.stem, argmax_from, threading.Lock(), ranges
    self.calib_text = calib_text_for(self.path_file, calib_text)
    self.token_ids = tokens_next_to(self.path_file) if tokens else None
    self._hors = None if self.token_ids is None else np.setdiff1d(np.arange(self.cfg["vocab_size"]), self.token_ids)
    use_stick(clock)
    self.clock, self.fits = clock, layer_bytes(self.cfg, self.w) <= ON_CHIP
    self.chip, self._batches, self.last, self.lean, self._lean = None, {}, {}, lean, None
    if layers is None: layers = layers_next_to(self.path_file)
    self.residual = residual_next_to(self.path_file) if (layers and lean) else None
    if layers and lean and self.residual is None:
      print(f"{self.name}: no {self.path_file.stem}.res.json next to the checkpoint (train\\residual_ranges.py): the batch path keeps three programs a layer")
    if path not in ("auto", "chip", "fused", "matmuls"): raise ValueError(f"path {path!r}: auto, chip, fused or matmuls")
    # tinycoral's fused blocks (three programs a layer) and its whole-model generator were both written for TinyStories-15M's
    # dimensions: another checkpoint goes one matmul per program, when its layers fit the chip
    # With keep_kv enabled, in_kv shrinks from 384 to 8 wide units/tile, lifting the resident limit from 7316 to 7692 units
    # so 7 layers fit completely on-chip (LY.plan(7) and fused_layer.plan_layers(7) both pass with zero overlaps).
    max_layers = 7 if keep else 6
    self.shape_ok = all(self.cfg[k] == v for k, v in CHIP_SHAPE.items()) and 1 <= self.cfg["n_layers"] <= max_layers and self.cfg["max_context"] <= 256
    if path == "fused" and not self.shape_ok: raise ValueError(f"{self.name} is not {CHIP_SHAPE}: the fused blocks were written for that shape (matmuls is)")
    if path == "matmuls" or (path == "auto" and not (self.fits and self.shape_ok)): self.path = "matmuls"
    else: self.path = path
    if self.path in ("auto", "chip"):
      if not self.shape_ok:
        if self.path == "chip": raise ValueError(f"{self.name} is not {CHIP_SHAPE}, the shape the whole-model generator was written for")
      else:
        from coral.tpu import runner
        import stories_chip
        from stories_chip import calibration
        from coral.codegen import layer as LY
        stories_chip.programs = chip_programs            # built here, and kept: see chip_programs
        r = runner()                                     # the device: None with MOCKCORAL=1, then the chip's bit model runs on the PC
        _, lw = LY.load_checkpoint(self.path_file)
        self.chip = chip_object(lw, *calibration(lw), self.cfg["max_context"], self.token_ids, mock=r is None, tpu=r and r.tpu, keep=keep)
    if self.path == "chip" and self.chip is None: self.path = "fused"
    if self.path == "matmuls" and not self.fits:
      print(f"{self.name}: {layer_bytes(self.cfg, self.w) / 1e6:.1f} MB of layer weights, more than the chip keeps: they cross usb on every "
            f"step, so one prompt runs about 35 times slower than TinyStories-15M's on the chip (42M: 9 words per second), and a batch "
            f"pays that once for all its rows")

  @property
  def max_context(self) -> int: return self.cfg["max_context"]

  def _batch(self, B:int):
    """(forward, token ids out?) for B prompts. Lean: the numpy path at every size (FusedNumpy, one program a layer when the
    checkpoint asks for it), which keeps the guide and the token list. Otherwise one tinygrad model per batch size, each with its
    own KV cache, as tinycoral's examples do, and from argmax_from rows the argmax is done on the chip (token ids out, no
    guide there). The default disables it: measured 2027-01-01, the on-chip argmax path is no faster than FusedNumpy in
    steady state (1874 vs 1868 tok/s at B=64) and slower on the first batch; pass argmax_from=64 to re-enable it."""
    if B not in self._batches:
      from tinygrad import nn, TinyJit
      ids = self.path != "matmuls" and B >= self.argmax_from and not self.lean     # 1 December 2026: from 64 rows the page refused to answer (an int array given -inf with a token list) and the guide was ignored
      ranges = self.ranges or calibrate(self.path_file, self.cfg, self.w, self.tok, self.calib_text)
      if self.lean and self.path != "matmuls" and not ids:
        if self._lean is None:
          st = time.perf_counter()
          self._lean = FusedLayers(self.cfg, self.w, ranges, self.residual, self.token_ids) if self.residual is not None else FusedNumpy(self.cfg, self.w, ranges, self.token_ids)
          if self.residual is not None: print(f"{self.name}: one program a layer (coral.codegen.fused_layer), prepared in {time.perf_counter() - st:.1f} s", flush=True)
        self._batches[B] = (self._lean, False)
      else:
        m = build(self.cfg, self.w, nn.Linear, jit=False)
        quantize(m, self.cfg, self.w, ranges, "fused" if self.path == "auto" else self.path, ids)
        self._batches[B] = (TinyJit(lambda t, pos: m.forward(t, pos, float("nan"), 0, 0.8, 0.0, 0.0).realize()), ids)
    return self._batches[B]

  def _chip(self):
    """the chip's weights fill the tiles: tinycoral's runner forgets its own, and will send them again when a batch needs them.
    Quietly: this happens in the middle of a text someone may be printing as it comes"""
    import contextlib, io
    from coral.tpu import runner
    r = runner()
    owner_key = (id(self.chip), "chip")
    if r is not None and r.owner != owner_key:
      r._own(None)
      with contextlib.redirect_stdout(io.StringIO()): self.chip.upload()
      r._own(owner_key)
    return r

  def _chip_lost(self) -> bool:
    """another program took the stick since this object's last call: what it kept there (the weights, the K / V rows) is gone"""
    from coral.tpu import runner
    r = runner()
    return r is not None and r.owner != (id(self.chip), "chip")

  def generate(self, prompt:str, max_new_tokens:int=200, temperature:float=0.0, seed:int|None=None, top_k:int=0, guide=None) -> str:
    """the prompt, continued by the model: a story in llama2.c's TinyStories, up to max_new_tokens or until the model ends it"""
    return "".join(self.stream(prompt, max_new_tokens, temperature, seed, top_k, guide))

  def stream(self, prompt:str, max_new_tokens:int=200, temperature:float=0.0, seed:int|None=None, top_k:int=0, guide=None):
    """generate() as an iterator of text pieces (one per token on the chip path), for a terminal or an http stream"""
    with self.lock:
      if self.chip is not None: yield from self._chip_stream(prompt, max_new_tokens, temperature, seed, top_k, guide)
      else: yield from (piece for _, piece in self._batch_stream([prompt], max_new_tokens, temperature, seed, top_k, guide))

  def _chip_stream(self, prompt:str, steps:int, temperature:float, seed:int|None, top_k:int, guide=None):
    toks = self.tok.encode(prompt)[:self.max_context]
    rng, n, st, plen, texte, attente = np.random.default_rng(seed), 0, None, len(toks), prompt, bytearray()
    self.ended = False
    if steps <= 0:
      self.last = dict(path="chip", tokens=0, seconds=0.0, tok_s=0.0, prompt_tokens=plen, finished=False)
      return
    compact = hasattr(self.chip, "step_compact")
    self._chip()                                                 # first: the batch pass may have put other weights on the chip
    try:
      for pos in range(min(plen + steps - 1, self.max_context)): # at most steps new tokens: the first comes with the prompt's last
        if getattr(self.chip, "keep", False) and pos and self._chip_lost():
          # the memory of the conversation stays on the chip: another program has just overwritten it. The weights again if they were
          # replaced too, then every position passed is played again without a word (2 to 6 ms each)
          self._chip()
          for p in range(pos):
            if compact: self.chip.step_compact(toks[p], p, logits=False)
            else: self.chip.step(toks[p], p)
        if pos == plen - 1: st = time.perf_counter()  # every token of the prompt fills the cache: time what follows it
        if compact:
          lg = self.chip.step_compact(toks[pos], pos, logits=(pos >= plen - 1))
          if pos < plen - 1: continue
          if guide is None: nxt = int(self.chip.token_ids[self.pick(lg, top_k, temperature, rng)])
          else: nxt = self._choose(lg, top_k, temperature, rng, guide, texte, self.chip.token_ids)
        else:
          lg = self.chip.step(toks[pos], pos)
          if pos < plen - 1: continue
          if guide is None: nxt = self.pick(lg, top_k, temperature, rng)
          else: nxt = self._choose(lg, top_k, temperature, rng, guide, texte)   # a guide looks the candidates over before the sample
        if nxt == END: self.ended = True; break
        piece = self.tok.decode(toks[-1], nxt, attente); toks.append(nxt); n += 1; texte += piece
        yield piece
      if (tail := self.tok.flush(attente)):
        texte += tail
        yield tail
    finally:
      dt = (time.perf_counter() - st) if st else 0.0
      self.last = dict(path="chip", tokens=n, seconds=dt, tok_s=n / dt if dt and n else 0.0,
                       prompt_tokens=plen, finished=self.ended)

  @staticmethod
  def pick(lg:np.ndarray, top_k:int, temperature:float, rng) -> int:
    """the next token without a guide: among the best `top_k` (the best CANDIDATS when top_k <= 0), the most likely one at
    temperature 0, else a sample. The best k come from argpartition and get k Gumbel noises. Sampling over the full
    vocabulary cost ~28% of the rate (measured 2027-01-01: 334 vs 460 tok/s); the batch path already draws from CANDIDATS."""
    if temperature <= 0: return int(np.argmax(lg))
    k = min(top_k if top_k > 0 else CANDIDATS, lg.size)
    top = np.argpartition(-lg, k - 1)[:k] if k < lg.size else np.arange(lg.size)
    cand = lg[top].astype(np.float64, copy=False)
    return int(top[int(np.argmax(cand / temperature + rng.gumbel(size=k)))])

  def _choose(self, lg:np.ndarray, top_k:int, temperature:float, rng, guide, texte:str, token_ids:np.ndarray|None=None) -> int:
    """one row's next token under a guide: the best CANDIDATES of the row (what a temperature leaves any chance to), their
    logits plus what the guide has against each (candidate ids, the row's text so far -> a penalty per candidate, -inf: never),
    then top-k and the sample as without a guide"""
    k = min(max(top_k if top_k > 0 else 0, CANDIDATS), lg.size)
    top = np.argpartition(-lg, k - 1)[:k]
    cands = token_ids[top] if token_ids is not None else top
    raw = lg[top].astype(np.float64)
    score = raw + np.asarray(guide(cands.tolist(), texte), np.float64)
    if np.all(np.isneginf(score)): score = raw                   # guard: if the guide bans every candidate, fall back to raw logits
    if top_k > 0 and top_k < k: score[np.argsort(-score)[top_k:]] = -np.inf
    return int(cands[np.argmax(score if temperature <= 0 else score / temperature + rng.gumbel(size=k))])

  def _batch_stream(self, prompts:list[str], steps:int, temperature:float, seed:int|None, top_k:int, guide=None):
    """B prompts in parallel: one decoding step runs the B rows' matmuls together. Yields (row, text piece), '' for a row that
    is still reading its prompt or has finished"""
    from tinygrad import Tensor, Variable
    from coral import fused
    B, rng = len(prompts), np.random.default_rng(seed)
    fwd, ids = self._batch(B)
    lean = getattr(fwd, "numpy", False)
    if ids: fused.SAMPLE.update(temperature=temperature, rng=rng)
    ps = [self.tok.encode(p)[:self.max_context] for p in prompts]
    seqs, done, gen, textes, attentes = [p[:1] for p in ps], [False] * B, [0] * B, list(prompts), [bytearray() for _ in range(B)]
    same_prompt = B > 1 and isinstance(fwd, FusedNumpy) and all(p == ps[0] for p in ps[1:])
    if same_prompt: fwd.ensure_kv(B)
    ts, steps_done = [], 0
    total_pos = min(max(map(len, ps)) + steps - 1, self.max_context) if steps > 0 else 0
    x_buf = np.empty((B, 1), np.int32)
    try:
      for pos in range(total_pos):
        t = time.perf_counter()
        for i, s in enumerate(seqs): x_buf[i, 0] = s[-1]
        need_sample = any(pos + 1 >= len(ps[i]) and not done[i] and gen[i] < steps for i in range(B))
        if same_prompt and pos < len(ps[0]):
          out = fwd(x_buf[:1], pos, logits=need_sample)
          fwd.broadcast_kv(B, pos)
          if out is not None: out = np.repeat(out, B, axis=0)
        elif lean:
          out = fwd(x_buf, pos, logits=need_sample)
        else:
          out = fwd(Tensor(x_buf.copy()), Variable("start_pos", 0, self.max_context - 1).bind(pos)).numpy()
        compact = lean and self.token_ids is not None       # the lean path answers the logits of the checkpoint's tokens only, compact
        if not need_sample:
          nxt = None
        else:
          if self._hors is not None and not lean and not ids: out[..., self._hors] = -np.inf     # tinygrad's steps: the whole vocabulary was computed; token ids out: nothing to mask
          if ids: nxt = out[:, -1]
          elif temperature <= 0 and guide is None: nxt = out[:, -1, :].argmax(1)
          else:
            # a sample is drawn among the CANDIDATES of every row: the best few hundred of 32 000, what a temperature leaves any chance to
            tk = top_k if top_k > 0 else 0
            lg, k = out[:, -1, :], min(max(tk, CANDIDATS) if guide is not None else (tk or CANDIDATS), out.shape[-1])
            top = np.argpartition(-lg, k - 1, axis=1)[:, :k]
            raw = np.take_along_axis(lg, top, 1).astype(np.float64)
            score = raw.copy()
            if guide is not None:                                    # a row still reading its prompt, or finished, is not shown to the guide
              for i in range(B):
                if pos + 1 >= len(ps[i]) and not done[i] and gen[i] < steps:
                  candidats = self.token_ids[top[i]].tolist() if compact else top[i].tolist()
                  score[i] += np.asarray(guide(candidats, textes[i]), np.float64)
                  if np.all(np.isneginf(score[i])): score[i] = raw[i]
              if tk and tk < k:                                      # truncate to top_k after applying the guide, as _choose does
                for i in range(B):
                  if pos + 1 >= len(ps[i]) and not done[i] and gen[i] < steps:
                    score[i, np.argsort(-score[i])[tk:]] = -np.inf
            pick = score.argmax(1) if temperature <= 0 else (score / temperature + rng.gumbel(size=score.shape)).argmax(1)
            nxt = top[np.arange(B), pick]
          if compact and not ids: nxt = self.token_ids[nxt]       # back from the list's ranks to token ids
        ts.append(time.perf_counter() - t)
        for i, s in enumerate(seqs):
          if pos + 1 < len(ps[i]): s.append(ps[i][pos + 1]); yield i, ""; continue      # still reading the prompt
          if done[i] or gen[i] >= steps: yield i, ""; continue
          if int(nxt[i]) == END:
            done[i] = True
            tail = self.tok.flush(attentes[i])
            if tail: textes[i] += tail
            yield i, tail
            continue                                                                    # the model ended this story
          s.append(int(nxt[i])); gen[i] += 1; piece = self.tok.decode(s[-2], s[-1], attentes[i]); textes[i] += piece; yield i, piece
        steps_done += 1
        if all(done[i] or gen[i] >= steps for i in range(B)): break
      for i in range(B):
        if (tail := self.tok.flush(attentes[i])):
          textes[i] += tail; yield i, tail
    finally:
      step = float(np.median(ts[3:])) if len(ts) > 3 else (float(np.mean(ts)) if ts else 0.0)
      self.last = dict(path=self.path, batch=B, tokens=sum(gen), step_ms=step * 1e3, tok_s=B / step if step else 0.0,
                       seconds=sum(ts), steps=steps_done, prompt_tokens=sum(map(len, ps)), finished=list(done), lean=lean)

  def generate_batch(self, prompts:list[str], max_new_tokens:int=200, temperature:float=0.8, seed:int|None=None, top_k:int=0, guide=None) -> list[str]:
    """several continuations at once: 256 TinyStories in parallel run about eight times faster than one by one. guide: see _choose"""
    if not prompts: return []
    if len(prompts) == 1 and self.chip is not None: return [self.generate(prompts[0], max_new_tokens, temperature, seed, top_k, guide)]
    outs: list[list[str]] = [[] for _ in prompts]
    with self.lock:
      for i, piece in self._batch_stream(prompts, max_new_tokens, temperature, seed, top_k, guide):
        if piece: outs[i].append(piece)
    return ["".join(chunks) for chunks in outs]

  def count(self, text:str) -> int: return len(self.tok.encode(text))

def load_guide(path:pathlib.Path|None, lm:TinyLM):
  """a decoding guide from a Python file: the file's guide(lm) returns what TinyLM.generate takes as `guide` (a function of the
  candidate token ids and the text so far, giving a penalty per candidate). None without a file"""
  if path is None: return None
  import importlib.util
  path = pathlib.Path(path)
  if not path.is_file(): raise FileNotFoundError(f"guide file not found: {path}")
  spec = importlib.util.spec_from_file_location(path.stem, path)
  if spec is None or spec.loader is None: raise ValueError(f"cannot load guide module from {path}")
  mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
  return mod.guide(lm)
