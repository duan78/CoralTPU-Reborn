# train a TinyStories-15M-shaped language model (288 dimensions, 6 layers: the shape the Coral runs whole on its chip) on a
# token corpus, on a CPU or on a CUDA GPU (the same recipe on both: a 15M model is a small load for a GPU), and export it in
# llama2.c's format for the stick (llm_reborn.TinyLM reads it as it is).
#   python train\train_model.py --data <a folder with train.bin and val.bin> --out <a run folder> --init stories15M.pt --tokens 150e6
#   python train\train_model.py --data ... --out ... --resume            continues the run in the out folder
#   python train\train_model.py ... --device cuda                       on the GPU (the default when there is one)
# The corpus files come from train\build_tokens.py (or your own code): a header of three uint32 (magic 0xC0A1, vocabulary
# size, number of tokens), then uint16 tokens; every document starts with BOS (1) and the sequences are cut at random offsets.
# --init takes llama2.c's .pt checkpoint (a dict with its model state) or one of its legacy .bin files: TinyStories-15M
# already knows how to read, and adapting it to a language or a domain takes far fewer tokens than starting at random.
# Every --save-every steps the run folder gets model.bin (llama2.c legacy format), ckpt.pt (model and optimizer, to resume)
# and, given a --prompts file (one prompt a line) and a --tokenizer (tokenizer.json), what the model writes after each.
# Given a --tokenizer, model.calib.txt comes first: passages of the corpus, which llm_reborn reads next to model.bin to
# calibrate the checkpoint on the stick (the passages are in the corpus: they stay as private as it is).
import argparse, json, math, pathlib, shutil, struct, sys, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

MAGIC, BOS = 0xC0A1, 1

class Rotary:
  """llama2.c's: at position t the pair (x[2i], x[2i+1]) turns by t * 10000^(-2i / head_dim)"""
  def __init__(self, head_dim:int, seq_len:int):
    freqs = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    self.cis = torch.polar(torch.ones(seq_len, head_dim // 2), torch.outer(torch.arange(seq_len).float(), freqs))   # complex64
  def __call__(self, x:torch.Tensor) -> torch.Tensor:                 # x [B, H, T, head_dim]
    T = x.shape[2]
    if self.cis.device != x.device: self.cis = self.cis.to(x.device)   # the layers share this object: the table follows the model once
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * self.cis[:T].view(1, 1, T, -1)).flatten(3).type_as(x)

class Block(nn.Module):
  def __init__(self, dim:int, hidden:int, n_head:int, n_kv_head:int, rope:Rotary):
    super().__init__()
    self.n_head, self.n_kv_head, self.hd, self.rope = n_head, n_kv_head, dim // n_head, rope
    self.attention = nn.Module()
    self.attention.wq = nn.Linear(dim, n_head * self.hd, bias=False)
    self.attention.wk = nn.Linear(dim, n_kv_head * self.hd, bias=False)
    self.attention.wv = nn.Linear(dim, n_kv_head * self.hd, bias=False)
    self.attention.wo = nn.Linear(n_head * self.hd, dim, bias=False)
    self.attention_norm = nn.Module(); self.attention_norm.weight = nn.Parameter(torch.ones(dim))
    self.feed_forward = nn.Module()
    self.feed_forward.w1 = nn.Linear(dim, hidden, bias=False); self.feed_forward.w2 = nn.Linear(hidden, dim, bias=False)
    self.feed_forward.w3 = nn.Linear(dim, hidden, bias=False)
    self.ffn_norm = nn.Module(); self.ffn_norm.weight = nn.Parameter(torch.ones(dim))
  @staticmethod
  def norm(x:torch.Tensor, w:torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()).type_as(x)
  @staticmethod
  def _sdpa(q:torch.Tensor, k:torch.Tensor, v:torch.Tensor, gqa:bool) -> torch.Tensor:
    if not gqa: return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    try: return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    except TypeError:
      rep = q.shape[1] // k.shape[1]
      return F.scaled_dot_product_attention(q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=True)
  def forward(self, x:torch.Tensor) -> torch.Tensor:
    B, T, _ = x.shape
    h = self.norm(x, self.attention_norm.weight)
    q = self.attention.wq(h).view(B, T, self.n_head, self.hd).transpose(1, 2)
    k = self.attention.wk(h).view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
    v = self.attention.wv(h).view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
    q, k = self.rope(q), self.rope(k)
    a = self._sdpa(q, k, v, self.n_kv_head != self.n_head)
    x = x + self.attention.wo(a.transpose(1, 2).reshape(B, T, -1))
    h = self.norm(x, self.ffn_norm.weight)
    return x + self.feed_forward.w2(F.silu(self.feed_forward.w1(h)) * self.feed_forward.w3(h))

class Model(nn.Module):
  """llama2.c's model, with the names of its checkpoints"""
  def __init__(self, dim:int, hidden:int, n_layers:int, n_heads:int, n_kv_heads:int, vocab:int, seq_len:int):
    super().__init__()
    self.cfg = dict(dim=dim, hidden_dim=hidden, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads, vocab_size=vocab, max_context=seq_len)
    self.seq_len = seq_len
    self.tok_embeddings = nn.Embedding(vocab, dim)
    rope = Rotary(dim // n_heads, seq_len)
    self.layers = nn.ModuleList([Block(dim, hidden, n_heads, n_kv_heads, rope) for _ in range(n_layers)])
    self.norm = nn.Module(); self.norm.weight = nn.Parameter(torch.ones(dim))
    self.head = nn.Linear(dim, vocab, bias=False)
    self.head.weight = self.tok_embeddings.weight                             # tied, as in the TinyStories checkpoints
    nn.init.normal_(self.tok_embeddings.weight, mean=0.0, std=0.02)
    for m in self.modules():
      if isinstance(m, nn.Linear) and m is not self.head: nn.init.normal_(m.weight, mean=0.0, std=0.02)
    resid_std = 0.02 / math.sqrt(2 * n_layers)                                # GPT-2 / llama2.c residual projection scaling
    for blk in self.layers:
      nn.init.normal_(blk.attention.wo.weight, mean=0.0, std=resid_std)
      nn.init.normal_(blk.feed_forward.w2.weight, mean=0.0, std=resid_std)
  def forward(self, tokens:torch.Tensor) -> torch.Tensor:
    x = self.tok_embeddings(tokens)
    for layer in self.layers: x = layer(x)
    return self.head(Block.norm(x, self.norm.weight))
  def loss(self, tokens:torch.Tensor) -> torch.Tensor:
    """mean cross entropy of every next token, the starts of documents (BOS) included"""
    logits = self(tokens[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tokens[:, 1:].reshape(-1))
  @torch.no_grad()
  def generate(self, prompt:list[int], max_new_tokens:int, temperature:float=0.0, seed:int=0, stop:set[int]=frozenset({BOS})) -> list[int]:
    was_training = self.training; self.eval()
    out = list(prompt); device = next(self.parameters()).device
    for _ in range(max_new_tokens):
      logits = self(torch.tensor([out[-self.seq_len:]], dtype=torch.long, device=device))[0, -1].float()
      if temperature > 0:
        g = -torch.log(-torch.log(torch.rand(logits.shape, generator=torch.Generator().manual_seed(seed + 1000 * len(out))).to(device)))
        nxt = int((logits / temperature + g).argmax())
      else: nxt = int(logits.argmax())
      if nxt in stop: break
      out.append(nxt)
    self.train(was_training)
    return out[len(prompt):]

# *** llama2.c's legacy .bin: 7 int32, then float32 grouped by tensor type over the layers (run.c, memory_map_weights) ***
def plan_llama2c(dim:int, hidden:int, n_layers:int, n_kv_heads:int, n_heads:int, vocab:int, seq_len:int) -> list[tuple[str|None, tuple]]:
  """(state dict key, shape): a key with `layers.*.` is one tensor holding every layer's (n_layers first).
  A negative `vocab` encodes an untied classifier head (llama2.c convention)."""
  shared, V = vocab > 0, abs(vocab)
  hd, kv = dim // n_heads, n_kv_heads * (dim // n_heads)
  formes = [("attention_norm.weight", (dim,)), ("attention.wq.weight", (dim, dim)), ("attention.wk.weight", (kv, dim)),
            ("attention.wv.weight", (kv, dim)), ("attention.wo.weight", (dim, dim)), ("ffn_norm.weight", (dim,)),
            ("feed_forward.w1.weight", (hidden, dim)), ("feed_forward.w2.weight", (dim, hidden)), ("feed_forward.w3.weight", (hidden, dim))]
  plan = [("tok_embeddings.weight", (V, dim))] + [("layers.*." + k, (n_layers,) + s) for k, s in formes]
  plan += [("norm.weight", (dim,)), (None, (seq_len, hd // 2)), (None, (seq_len, hd // 2))]     # the RoPE tables: read, never used
  return plan + ([] if shared else [("head.weight", (V, dim))])                                 # negative vocabulary: untied head

def lire_bin(chemin:pathlib.Path, model:Model) -> str:
  raw = chemin.read_bytes()
  if len(raw) < 28: raise ValueError(f"{chemin.name}: truncated header ({len(raw)} bytes)")
  dim, hidden, n_layers, n_heads, n_kv, vocab, seq = struct.unpack("7i", raw[:28])
  got = (dim, hidden, n_layers, n_heads, n_kv, abs(vocab))
  want = (model.cfg["dim"], model.cfg["hidden_dim"], model.cfg["n_layers"], model.cfg["n_heads"], model.cfg["n_kv_heads"], model.cfg["vocab_size"])
  if got != want: raise ValueError(f"{chemin.name} is {got}, the model is {want}")
  plan = plan_llama2c(dim, hidden, n_layers, n_kv, n_heads, vocab, seq)
  need = 28 + 4 * sum(int(np.prod(f)) for _, f in plan)
  if len(raw) < need: raise ValueError(f"{chemin.name}: {len(raw)} bytes, expected at least {need}")
  etat, off = {}, 28
  for nom, forme in plan:
    n = int(np.prod(forme))
    if nom:
      t = torch.from_numpy(np.frombuffer(raw, np.float32, count=n, offset=off).reshape(forme).copy())
      if "layers.*." in nom:
        for l in range(n_layers): etat[nom.replace("layers.*.", f"layers.{l}.")] = t[l]
      else: etat[nom] = t
    off += 4 * n
  if vocab < 0 and model.head.weight is model.tok_embeddings.weight:
    model.head.weight = nn.Parameter(torch.empty_like(model.head.weight))     # untie before loading so head does not overwrite embeddings
  manquantes, _ = model.load_state_dict(etat, strict=False)
  if [k for k in manquantes if k != "head.weight"]: raise ValueError(f"{chemin.name}: missing {manquantes}")   # the head is tied to the embedding
  return f"the weights of {chemin.name}"

def ecrire_bin(chemin:pathlib.Path, model:Model):
  c, hd = model.cfg, model.cfg["dim"] // model.cfg["n_heads"]
  shared = model.head.weight is model.tok_embeddings.weight
  v_signed = c["vocab_size"] if shared else -c["vocab_size"]
  angles = torch.outer(torch.arange(c["max_context"]).float(), 1.0 / (10000.0 ** (torch.arange(0, hd, 2).float() / hd)))
  etat, tables, L = model.state_dict(), iter([torch.cos(angles), torch.sin(angles)]), c["n_layers"]
  tmp = chemin.with_suffix(chemin.suffix + ".tmp")
  try:
    with tmp.open("wb") as f:
      f.write(struct.pack("7i", c["dim"], c["hidden_dim"], c["n_layers"], c["n_heads"], c["n_kv_heads"], v_signed, c["max_context"]))
      for nom, forme in plan_llama2c(c["dim"], c["hidden_dim"], c["n_layers"], c["n_kv_heads"], c["n_heads"], v_signed, c["max_context"]):
        t = torch.stack([etat[nom.replace("layers.*.", f"layers.{l}.")] for l in range(L)]) if nom and "layers.*." in nom else etat[nom] if nom else next(tables)
        f.write(t.detach().float().reshape(-1).cpu().numpy().tobytes())         # the two nameless entries: the RoPE tables
    tmp.replace(chemin)
  except BaseException:
    tmp.unlink(missing_ok=True)
    raise

def lire_jetons(chemin:pathlib.Path) -> tuple[np.ndarray, int]:
  raw = chemin.read_bytes()
  if len(raw) < 12: raise ValueError(f"{chemin.name}: truncated token file")
  magic, vocab, n = struct.unpack("<3I", raw[:12])
  if magic != MAGIC: raise ValueError(f"{chemin.name}: not a token file (magic {magic:#x}, {MAGIC:#x} expected)")
  return np.frombuffer(raw, np.uint16, count=n, offset=12), vocab

def ecrire_calib(chemin:pathlib.Path, jetons:np.ndarray, tok, n:int=6, seed:int=0) -> list[str]:
  """the passages a checkpoint of these tokens is calibrated with on the stick (llm_reborn reads this file next to model.bin):
  n documents of the training tokens, drawn with `seed` among those of 64 tokens or more, a blank line between two. Returns them"""
  debuts = np.flatnonzero(jetons == BOS)
  if not len(debuts): raise ValueError("no BOS token in training tokens to draw calibration passages from")
  fins = np.append(debuts[1:], len(jetons))
  assez = fins - debuts >= 64                                     # a short document shows little of the activations
  longs = np.flatnonzero(assez if assez.any() else np.ones(len(debuts), bool))
  passages = [tok.decode(jetons[debuts[i] + 1:fins[i]].tolist(), skip_special_tokens=True).strip()
              for i in np.sort(np.random.default_rng(seed).choice(longs, min(n, len(longs)), replace=False))]
  tmp = chemin.with_suffix(chemin.suffix + ".tmp")
  tmp.write_text("\n\n".join(passages) + "\n", encoding="utf-8")
  tmp.replace(chemin)
  return passages

def bf16_natif(dev:torch.device) -> bool:
  """whether the CUDA device runs bfloat16 matmuls on its tensor cores. torch.cuda.is_bf16_supported() says yes on a T4 too, where
  they are only emulated: five times slower than float16 there (measured on 1 December 2026: 16,600 tokens/s under bfloat16)"""
  try: return bool(torch.cuda.is_bf16_supported(including_emulation=False))
  except TypeError: return torch.cuda.get_device_capability(dev)[0] >= 8

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="train a TinyStories-15M-shaped model on a token corpus, for the Coral")
  ap.add_argument("--data", required=True, type=pathlib.Path, help="a folder with train.bin and val.bin")
  ap.add_argument("--out", required=True, type=pathlib.Path)
  ap.add_argument("--init", type=pathlib.Path, default=None, help="llama2.c's .pt or legacy .bin to start from")
  ap.add_argument("--resume", action="store_true", help="continue the run found in --out")
  ap.add_argument("--device", default="auto", help="auto (a CUDA GPU if there is one, else the processor), cpu or cuda")
  ap.add_argument("--tokens", type=float, default=150e6, help="tokens to train on in all (150e6: about six hours on a 16-core CPU)")
  ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps to stop at (0: until the tokens are done); the learning rate still follows --tokens")
  ap.add_argument("--dim", type=int, default=288); ap.add_argument("--hidden", type=int, default=768)
  ap.add_argument("--layers", type=int, default=6); ap.add_argument("--heads", type=int, default=6)
  ap.add_argument("--kv-heads", type=int, default=0, help="KV heads for GQA (0: same as --heads)")
  ap.add_argument("--seq", type=int, default=256, help="the context: 256 is what the chip path of the Coral runs")
  ap.add_argument("--micro", type=int, default=32, help="sequences a forward pass")
  ap.add_argument("--accum", type=int, default=2, help="forward passes an optimizer step")
  ap.add_argument("--lr", type=float, default=4e-4); ap.add_argument("--min-lr", type=float, default=4e-5)
  ap.add_argument("--warmup", type=int, default=150, help="optimizer steps")
  ap.add_argument("--wd", type=float, default=0.1); ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--threads", type=int, default=32); ap.add_argument("--bf16", type=int, default=1, help="mixed precision: bfloat16 on a processor that has it and on a GPU that has it (float16 with a gradient scaler on the others); 1.7 times faster on a CPU that has it")
  ap.add_argument("--compile", action="store_true", help="wrap the forward pass with torch.compile (useful on Ampere/Hopper CUDA GPUs)")
  ap.add_argument("--save-every", type=int, default=250); ap.add_argument("--val-every", type=int, default=50)
  ap.add_argument("--garde-derniers", type=int, default=0, metavar="N", help="keep the last N checkpoints as dernier_<step>.bin, to average them (train\\average_models.py)")
  ap.add_argument("--val-seqs", type=int, default=64)
  ap.add_argument("--prompts", type=pathlib.Path, default=None, help="a file with one prompt a line: sampled at every save")
  ap.add_argument("--tokenizer", type=pathlib.Path, default=None, help="tokenizer.json, for the samples and the calibration passages")
  ap.add_argument("--calib", type=int, default=6, help="passages of the training tokens written next to model.bin for the stick's calibration (0: none)")
  a = ap.parse_args()
  if a.device == "auto": a.device = "cuda" if torch.cuda.is_available() else "cpu"
  dev = torch.device(a.device)
  if dev.type not in ("cpu", "cuda"): raise ValueError(f"--device {a.device}: cpu or cuda")
  type_dev = dev.type
  dt = torch.bfloat16 if type_dev == "cpu" or bf16_natif(dev) else torch.float16     # T4 and older: bfloat16 is only emulated there
  torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
  for s in (sys.stdout, sys.stderr):
    if hasattr(s, "reconfigure"): s.reconfigure(encoding="utf-8", errors="replace")
  a.out.mkdir(parents=True, exist_ok=True)
  train, vocab = lire_jetons(a.data / "train.bin")
  val, _ = lire_jetons(a.data / "val.bin")
  if len(train) < a.seq + 1: raise ValueError(f"train.bin has {len(train)} tokens, need at least seq+1={a.seq + 1}")
  if len(val) < a.seq + 1: raise ValueError(f"val.bin has {len(val)} tokens, need at least seq+1={a.seq + 1}")
  kv_heads = a.kv_heads or a.heads
  model = Model(a.dim, a.hidden, a.layers, a.heads, kv_heads, vocab, a.seq)
  depart = "random weights"
  if a.init and not a.resume: depart = lire_bin(a.init, model) if a.init.suffix == ".bin" else None
  if a.init and not a.resume and depart is None:
    ck = torch.load(a.init, map_location="cpu", weights_only=True)
    etat = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    manquantes, _ = model.load_state_dict(etat, strict=False)
    if [k for k in manquantes if k != "head.weight"]: raise ValueError(f"{a.init.name}: missing {manquantes}")
    depart = f"the weights of {a.init.name} ({len(etat)} tensors)"
  model.to(dev)
  raw_model = model
  if a.compile and type_dev == "cuda":
    model = torch.compile(model)
  # the embedding, the attention and the feed-forward weights decay; the norms do not
  matrices = [p for n, p in raw_model.named_parameters() if p.dim() == 2]
  autres = [p for p in raw_model.parameters() if p.dim() != 2]
  opt = torch.optim.AdamW([{"params": matrices, "weight_decay": a.wd}, {"params": autres, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95), fused=True)
  echelle = torch.amp.GradScaler(type_dev, enabled=bool(a.bf16) and dt == torch.float16)   # a pass-through when disabled
  par_pas = a.micro * a.accum * a.seq
  total = int(math.ceil(a.tokens / par_pas))
  pas, faits = 0, 0
  if a.resume:
    ckpt_path = a.out / "ckpt.pt"
    if not ckpt_path.is_file(): raise FileNotFoundError(f"--resume requested but {ckpt_path} does not exist")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "cfg" in ck and ck["cfg"] != raw_model.cfg:
      raise ValueError(f"{ckpt_path} cfg {ck['cfg']} != requested {raw_model.cfg}")
    raw_model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); pas, faits, total = ck["step"], ck["tokens"], max(total, ck["total"])
    rng.bit_generator.state = ck["rng"]
    if "scaler" in ck and echelle.is_enabled(): echelle.load_state_dict(ck["scaler"])
    if "torch_rng" in ck: torch.set_rng_state(ck["torch_rng"])
    if type_dev == "cuda" and "cuda_rng" in ck: torch.cuda.set_rng_state(ck["cuda_rng"], dev)
    depart = f"resumed at step {pas}"
  fin = min(total, a.max_steps) if a.max_steps > 0 else total
  val_pos = np.linspace(0, len(val) - a.seq - 1, a.val_seqs).astype(np.int64)
  lots_val = [torch.from_numpy(np.stack([val[p:p + a.seq + 1] for p in val_pos[i:i + 16]]).astype(np.int64)) for i in range(0, len(val_pos), 16)]
  def lot(positions) -> torch.Tensor:
    t = torch.from_numpy(np.stack([train[p:p + a.seq + 1] for p in positions]).astype(np.int64))
    return t.pin_memory().to(dev, non_blocking=True) if type_dev == "cuda" else t
  def autocast(): return torch.autocast(type_dev, dtype=dt, enabled=bool(a.bf16))
  def validation() -> float:
    """the sequence-weighted loss on val_seqs fixed sequences of the validation tokens"""
    model.eval(); s, n_seq = 0.0, 0
    with torch.no_grad(), autocast():
      for x in lots_val:
        xb = x.to(dev)
        lg = model(xb[:, :-1])
        s += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), xb[:, 1:].reshape(-1))) * len(x); n_seq += len(x)
    model.train()
    return s / max(1, n_seq)
  tok = None
  if a.tokenizer:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.tokenizer))
    if not hasattr(tok, "encode_batch"): tok = tok.compile()   # tokenizers 1.0: Tokenizer builds, CompiledTokenizer encodes
    tok_bin = a.tokenizer.with_suffix(".bin")
    if tok_bin.is_file() and vocab != 32000 and not (a.out / "model.tokenizer.bin").exists():
      shutil.copyfile(tok_bin, a.out / "model.tokenizer.bin")
  prompts = [l.replace("\\n", "\n") for l in a.prompts.read_text(encoding="utf-8-sig").splitlines() if l.strip()] if a.prompts and tok else []   # \n in a line: a new line
  if tok and a.calib and not (a.out / "model.calib.txt").exists():
    n = len(ecrire_calib(a.out / "model.calib.txt", train, tok, a.calib, a.seed))
    print(f"{n} passages of the corpus in model.calib.txt: what the stick calibrates model.bin with", flush=True)
  journal = (a.out / "log.txt").open("a", encoding="utf-8")
  def _step_num(p:pathlib.Path) -> int:
    try: return int(p.stem.split("_")[1])
    except (IndexError, ValueError): return -1
  def sauver():
    ck_tmp = a.out / "ckpt.pt.tmp"
    payload = dict(model=raw_model.state_dict(), optimizer=opt.state_dict(), step=pas, tokens=faits, total=total,
                   rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), cfg=raw_model.cfg)
    if echelle.is_enabled(): payload["scaler"] = echelle.state_dict()
    if type_dev == "cuda": payload["cuda_rng"] = torch.cuda.get_rng_state(dev)
    torch.save(payload, ck_tmp); ck_tmp.replace(a.out / "ckpt.pt")
    ecrire_bin(a.out / "model.bin", raw_model)
    if a.garde_derniers > 0:                            # de quoi faire une moyenne (train\average_models.py)
      garder = a.out / f"dernier_{pas:05d}.bin"
      gtmp = garder.with_suffix(".bin.tmp")
      shutil.copyfile(a.out / "model.bin", gtmp); gtmp.replace(garder)
      anciens = sorted(a.out.glob("dernier_*.bin"), key=_step_num)[:-a.garde_derniers]
      for ancien in anciens: ancien.unlink()
    if prompts:
      with (a.out / "samples.txt").open("a", encoding="utf-8") as f:
        f.write(f"=== step {pas}, {faits / 1e6:.1f} M tokens\n")
        for p in prompts:
          ids = tok.encode(p, add_special_tokens=False).ids
          suite = raw_model.generate([BOS] + ids, 110)
          f.write(tok.decode(ids + suite, skip_special_tokens=True) + "\n---\n")
  def lr_now() -> float:
    if pas < a.warmup: return a.lr * (pas + 1) / a.warmup
    r = min(1.0, (pas - a.warmup) / max(1, total - a.warmup))
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * r))
  print(f"model {a.dim}/{a.hidden}/{a.layers} layers, {sum(p.numel() for p in raw_model.parameters()) / 1e6:.1f} M parameters; {depart}", flush=True)
  ou = "the processor" if type_dev == "cpu" else torch.cuda.get_device_name(dev)
  print(f"on {ou}" + (f", mixed precision {str(dt).removeprefix('torch.')}" if a.bf16 else ", float32") + (", compiled" if a.compile and type_dev == "cuda" else "") + (f"; stopped at step {fin}" if fin < total else ""), flush=True)
  print(f"corpus: {len(train) / 1e6:.1f} M training tokens, {len(val) / 1e3:.0f} k validation tokens; {par_pas} tokens a step, "
        f"{total} steps = {total * par_pas / 1e6:.0f} M tokens", flush=True)
  deb, t10, win_steps = time.perf_counter(), time.perf_counter(), 0
  loss_win = torch.zeros((), device=dev, dtype=torch.float32)
  model.train()
  if pas == 0:
    v0 = validation()                                                  # a fixed point of this run: the starting weights on the validation sequences
    print(f"validation loss before the first step: {v0:.4f}", flush=True); journal.write(f"validation loss before the first step: {v0:.4f}\n")
    with (a.out / "val.tsv").open("a", encoding="utf-8") as vf: vf.write(f"0\t0\t{v0:.4f}\n")
  t10 = time.perf_counter()
  for g in opt.param_groups: g["lr"] = lr_now()
  while pas < fin:
    for i in range(a.accum):
      x = lot(rng.integers(0, len(train) - a.seq, a.micro))
      with autocast():
        lg = model(x[:, :-1])
        perte = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), x[:, 1:].reshape(-1)) / a.accum
      echelle.scale(perte).backward()
      loss_win += perte.detach().float()
    echelle.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
    echelle.step(opt); opt.zero_grad(set_to_none=True); echelle.update()
    pas += 1; faits += par_pas; win_steps += 1
    for g in opt.param_groups: g["lr"] = lr_now()
    if pas % 10 == 0 or pas == fin:
      debit = win_steps * par_pas / max(1e-9, time.perf_counter() - t10)   # pure training throughput over actual steps in window
      mean_loss = float(loss_win.item()) / max(1, win_steps)
      loss_win.zero_(); win_steps = 0
      v = validation() if pas % a.val_every == 0 or pas == fin else None
      reste = (fin - pas) * par_pas / debit
      ligne = (f"step {pas:6d}/{fin}  {faits / 1e6:7.1f} M tokens  loss {mean_loss:.3f}"
               + (f"  val {v:.3f}" if v is not None else "") + f"  lr {lr_now():.2e}  {debit:5.0f} tok/s  "
               f"{(time.perf_counter() - deb) / 60:5.1f} min  reste {reste / 3600:4.1f} h")
      print(ligne, flush=True); journal.write(ligne + "\n"); journal.flush()
      if v is not None:
        with (a.out / "val.tsv").open("a", encoding="utf-8") as vf: vf.write(f"{pas}\t{faits}\t{v:.4f}\n")
      t10 = time.perf_counter()
    if pas % a.save_every == 0 or pas == fin:
      sauver()
      t10 = time.perf_counter()
  journal.close()
  print("done" if fin == total else f"stopped at step {pas} of {total}", flush=True)
