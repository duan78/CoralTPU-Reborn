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
    x = x.float()
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()).type_as(x)
  def forward(self, x:torch.Tensor) -> torch.Tensor:
    B, T, _ = x.shape
    h = self.norm(x, self.attention_norm.weight)
    q = self.attention.wq(h).view(B, T, self.n_head, self.hd).transpose(1, 2)
    k = self.attention.wk(h).view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
    v = self.attention.wv(h).view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
    q, k = self.rope(q), self.rope(k)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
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
    for m in self.modules():
      if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=(0.002 / n_layers ** 0.5) if m.out_features == vocab else 0.02)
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
  """(state dict key, shape): a key with `layers.*.` is one tensor holding every layer's (n_layers first)"""
  hd, kv = dim // n_heads, n_kv_heads * (dim // n_heads)
  formes = [("attention_norm.weight", (dim,)), ("attention.wq.weight", (dim, dim)), ("attention.wk.weight", (kv, dim)),
            ("attention.wv.weight", (kv, dim)), ("attention.wo.weight", (dim, dim)), ("ffn_norm.weight", (dim,)),
            ("feed_forward.w1.weight", (hidden, dim)), ("feed_forward.w2.weight", (dim, hidden)), ("feed_forward.w3.weight", (hidden, dim))]
  plan = [("tok_embeddings.weight", (vocab, dim))] + [("layers.*." + k, (n_layers,) + s) for k, s in formes]
  plan += [("norm.weight", (dim,)), (None, (seq_len, hd // 2)), (None, (seq_len, hd // 2))]     # the RoPE tables: read, never used
  return plan + ([("head.weight", (vocab, dim))] if vocab < 0 else [])                          # negative vocabulary: untied head

def lire_bin(chemin:pathlib.Path, model:Model) -> str:
  raw = chemin.read_bytes()
  dim, hidden, n_layers, n_heads, n_kv, vocab, seq = struct.unpack("7i", raw[:28])
  if (dim, hidden, n_heads, n_kv) != (model.cfg["dim"], model.cfg["hidden_dim"], model.cfg["n_heads"], model.cfg["n_kv_heads"]):
    raise ValueError(f"{chemin.name} is {(dim, hidden, n_heads, n_kv)}, the model is {(model.cfg['dim'], model.cfg['hidden_dim'], model.cfg['n_heads'], model.cfg['n_kv_heads'])}")
  etat, off = {}, 28
  for nom, forme in plan_llama2c(dim, hidden, n_layers, n_kv, n_heads, abs(vocab), seq):
    n = int(np.prod(forme))
    if nom:
      t = torch.from_numpy(np.frombuffer(raw, np.float32, count=n, offset=off).reshape(forme).copy())
      if "layers.*." in nom:
        for l in range(n_layers): etat[nom.replace("layers.*.", f"layers.{l}.")] = t[l]
      else: etat[nom] = t
    off += 4 * n
  manquantes, _ = model.load_state_dict(etat, strict=False)
  if [k for k in manquantes if k != "head.weight"]: raise ValueError(f"{chemin.name}: missing {manquantes}")   # the head is tied to the embedding
  return f"the weights of {chemin.name}"

def ecrire_bin(chemin:pathlib.Path, model:Model):
  c, hd = model.cfg, model.cfg["dim"] // model.cfg["n_heads"]
  angles = torch.outer(torch.arange(c["max_context"]).float(), 1.0 / (10000.0 ** (torch.arange(0, hd, 2).float() / hd)))
  etat, tables, L = model.state_dict(), iter([torch.cos(angles), torch.sin(angles)]), c["n_layers"]
  with chemin.open("wb") as f:
    f.write(struct.pack("7i", c["dim"], c["hidden_dim"], c["n_layers"], c["n_heads"], c["n_kv_heads"], c["vocab_size"], c["max_context"]))
    for nom, forme in plan_llama2c(c["dim"], c["hidden_dim"], c["n_layers"], c["n_kv_heads"], c["n_heads"], c["vocab_size"], c["max_context"]):
      t = torch.stack([etat[nom.replace("layers.*.", f"layers.{l}.")] for l in range(L)]) if nom and "layers.*." in nom else etat[nom] if nom else next(tables)
      f.write(t.detach().float().reshape(-1).cpu().numpy().tobytes())         # the two nameless entries: the RoPE tables

def lire_jetons(chemin:pathlib.Path) -> tuple[np.ndarray, int]:
  raw = chemin.read_bytes()
  magic, vocab, n = struct.unpack("<3I", raw[:12])
  if magic != MAGIC: raise ValueError(f"{chemin.name}: not a token file (magic {magic:#x}, {MAGIC:#x} expected)")
  return np.frombuffer(raw, np.uint16, count=n, offset=12), vocab

def ecrire_calib(chemin:pathlib.Path, jetons:np.ndarray, tok, n:int=6, seed:int=0) -> list[str]:
  """the passages a checkpoint of these tokens is calibrated with on the stick (llm_reborn reads this file next to model.bin):
  n documents of the training tokens, drawn with `seed` among those of 64 tokens or more, a blank line between two. Returns them"""
  debuts = np.flatnonzero(jetons == BOS)
  fins = np.append(debuts[1:], len(jetons))
  assez = fins - debuts >= 64                                     # a short document shows little of the activations
  longs = np.flatnonzero(assez if assez.any() else np.ones(len(debuts), bool))
  passages = [tok.decode(jetons[debuts[i] + 1:fins[i]].tolist(), skip_special_tokens=True).strip()
              for i in np.sort(np.random.default_rng(seed).choice(longs, min(n, len(longs)), replace=False))]
  chemin.write_text("\n\n".join(passages) + "\n", encoding="utf-8")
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
  ap.add_argument("--seq", type=int, default=256, help="the context: 256 is what the chip path of the Coral runs")
  ap.add_argument("--micro", type=int, default=32, help="sequences a forward pass")
  ap.add_argument("--accum", type=int, default=2, help="forward passes an optimizer step")
  ap.add_argument("--lr", type=float, default=4e-4); ap.add_argument("--min-lr", type=float, default=4e-5)
  ap.add_argument("--warmup", type=int, default=150, help="optimizer steps")
  ap.add_argument("--wd", type=float, default=0.1); ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--threads", type=int, default=32); ap.add_argument("--bf16", type=int, default=1, help="mixed precision: bfloat16 on a processor that has it and on a GPU that has it (float16 with a gradient scaler on the others); 1.7 times faster on a CPU that has it")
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
  a.out.mkdir(parents=True, exist_ok=True)
  train, vocab = lire_jetons(a.data / "train.bin")
  val, _ = lire_jetons(a.data / "val.bin")
  model = Model(a.dim, a.hidden, a.layers, a.heads, a.heads, vocab, a.seq)
  depart = "random weights"
  if a.init and not a.resume: depart = lire_bin(a.init, model) if a.init.suffix == ".bin" else None
  if a.init and not a.resume and depart is None:
    ck = torch.load(a.init, map_location="cpu", weights_only=True)
    etat = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    manquantes, _ = model.load_state_dict(etat, strict=False)
    if [k for k in manquantes if k != "head.weight"]: raise ValueError(f"{a.init.name}: missing {manquantes}")
    depart = f"the weights of {a.init.name} ({len(etat)} tensors)"
  model.to(dev)
  # the embedding, the attention and the feed-forward weights decay; the norms do not
  matrices = [p for n, p in model.named_parameters() if p.dim() == 2]
  autres = [p for p in model.parameters() if p.dim() != 2]
  opt = torch.optim.AdamW([{"params": matrices, "weight_decay": a.wd}, {"params": autres, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95), fused=True)
  par_pas = a.micro * a.accum * a.seq
  total = int(math.ceil(a.tokens / par_pas))
  pas, faits = 0, 0
  if a.resume and (a.out / "ckpt.pt").exists():
    ck = torch.load(a.out / "ckpt.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); pas, faits, total = ck["step"], ck["tokens"], max(total, ck["total"])
    rng.bit_generator.state = ck["rng"]
    depart = f"resumed at step {pas}"
  fin = min(total, a.max_steps) if a.max_steps > 0 else total
  val_pos = np.linspace(0, max(0, len(val) - a.seq - 1), a.val_seqs).astype(np.int64)
  def lot(positions) -> torch.Tensor:
    return torch.from_numpy(np.stack([train[p:p + a.seq + 1] for p in positions]).astype(np.int64)).to(dev)
  def autocast(): return torch.autocast(type_dev, dtype=dt, enabled=bool(a.bf16))
  echelle = torch.amp.GradScaler(type_dev, enabled=bool(a.bf16) and dt == torch.float16)   # a pass-through when disabled
  def validation() -> float:
    """the loss on val_seqs fixed sequences of the validation tokens"""
    model.eval()
    with torch.no_grad(), autocast():
      lots = [np.stack([val[p:p + a.seq + 1] for p in val_pos[i:i + 16]]).astype(np.int64) for i in range(0, len(val_pos), 16)]
      s = sum(float(model.loss(torch.from_numpy(x).to(dev))) for x in lots)
    model.train()
    return s / len(lots)
  tok = None
  if a.tokenizer:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.tokenizer))
  prompts = [l.replace("\\n", "\n") for l in a.prompts.read_text(encoding="utf-8").splitlines() if l.strip()] if a.prompts and tok else []   # \n in a line: a new line
  if tok and a.calib and not (a.out / "model.calib.txt").exists():
    n = len(ecrire_calib(a.out / "model.calib.txt", train, tok, a.calib, a.seed))
    print(f"{n} passages of the corpus in model.calib.txt: what the stick calibrates model.bin with", flush=True)
  journal = (a.out / "log.txt").open("a", encoding="utf-8")
  def sauver():
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), step=pas, tokens=faits, total=total, rng=rng.bit_generator.state, cfg=model.cfg), a.out / "ckpt.pt")
    ecrire_bin(a.out / "model.bin", model)
    if a.garde_derniers > 0:                            # de quoi faire une moyenne (train\average_models.py)
      garder = a.out / f"dernier_{pas:05d}.bin"
      shutil.copyfile(a.out / "model.bin", garder)
      anciens = sorted(a.out.glob("dernier_*.bin"))[:-a.garde_derniers]
      for ancien in anciens: ancien.unlink()
    if prompts:
      with (a.out / "samples.txt").open("a", encoding="utf-8") as f:
        f.write(f"=== step {pas}, {faits / 1e6:.1f} M tokens\n")
        for p in prompts:
          ids = tok.encode(p, add_special_tokens=False).ids
          suite = model.generate([BOS] + ids, 110)
          f.write(p + tok.decode(suite, skip_special_tokens=True) + "\n---\n")
  def lr_now() -> float:
    if pas < a.warmup: return a.lr * (pas + 1) / a.warmup
    r = min(1.0, (pas - a.warmup) / max(1, total - a.warmup))
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * r))
  print(f"model {a.dim}/{a.hidden}/{a.layers} layers, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters; {depart}", flush=True)
  ou = "the processor" if type_dev == "cpu" else torch.cuda.get_device_name(dev)
  print(f"on {ou}" + (f", mixed precision {str(dt).removeprefix('torch.')}" if a.bf16 else ", float32") + (f"; stopped at step {fin}" if fin < total else ""), flush=True)
  print(f"corpus: {len(train) / 1e6:.1f} M training tokens, {len(val) / 1e3:.0f} k validation tokens; {par_pas} tokens a step, "
        f"{total} steps = {total * par_pas / 1e6:.0f} M tokens", flush=True)
  pertes, deb, t10 = [], time.perf_counter(), time.perf_counter()
  model.train()
  v0 = validation()                                                  # a fixed point of this run: the starting weights on the validation sequences
  print(f"validation loss before the first step: {v0:.4f}", flush=True); journal.write(f"validation loss before the first step: {v0:.4f}\n")
  (a.out / "val.tsv").open("a", encoding="utf-8").write(f"0\t0\t{v0:.4f}\n")
  for g in opt.param_groups: g["lr"] = lr_now()
  while pas < fin:
    st = time.perf_counter()
    for i in range(a.accum):
      x = lot(rng.integers(0, max(1, len(train) - a.seq - 1), a.micro))
      with autocast():
        perte = model.loss(x) / a.accum
      echelle.scale(perte).backward()
      pertes.append(float(perte.detach()) * a.accum)
    echelle.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    echelle.step(opt); opt.zero_grad(set_to_none=True); echelle.update()
    pas += 1; faits += par_pas
    for g in opt.param_groups: g["lr"] = lr_now()
    if pas % 10 == 0 or pas == fin:
      v = validation() if pas % a.val_every == 0 or pas == fin else None
      debit = 10 * par_pas / max(1e-9, time.perf_counter() - t10); t10 = time.perf_counter()     # over the last 10 steps
      reste = (fin - pas) * par_pas / debit
      ligne = (f"step {pas:6d}/{fin}  {faits / 1e6:7.1f} M tokens  loss {np.mean(pertes[-10:]):.3f}"
               + (f"  val {v:.3f}" if v is not None else "") + f"  lr {lr_now():.2e}  {debit:5.0f} tok/s  "
               f"{(time.perf_counter() - deb) / 60:5.1f} min  reste {reste / 3600:4.1f} h")
      print(ligne, flush=True); journal.write(ligne + "\n"); journal.flush()
      if v is not None: (a.out / "val.tsv").open("a", encoding="utf-8").write(f"{pas}\t{faits}\t{v:.4f}\n")
    if pas % a.save_every == 0 or pas == fin: sauver()
  journal.close()
  print("done" if fin == total else f"stopped at step {pas} of {total}", flush=True)
