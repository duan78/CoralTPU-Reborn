# fine-tune a checkpoint under the stick's quantization (quantization-aware training): the loss is measured on the float twin of
# what the Coral computes (train\quant_twin.py: every weight and activation on its uint8 grid, gradients straight through), so the
# weights learn to lose less there. The result is a llama2.c checkpoint like any other: llm_reborn.TinyLM reads it as it is, the
# stick calibrates it again on its own calibration.
#   python train\qat.py --init model.bin --data <a folder with train.bin and val.bin> --out <a run folder> --tokens 4e6
# The defaults are what was measured on a private 15M model (docs\results.md): 4 million tokens at a learning rate of 1e-5
# falling to 1e-6. A rate of 1e-4, that of a warm restart, damaged that model within a hundred steps.
# --chip-quants: the chip path's quantization (a json file from a calibration run; default: tinycoral's own, on float stories);
# the fused path's ranges come from the calibration file next to the checkpoint (model.calib.txt: see train_model.py); the
# layers path's (one program a layer) from the residual ranges next to it (model.res.json: train\residual_ranges.py).
# --paths ...,float: one batch in two goes through the model itself, so that its float loss does not drift while it learns the grids
# (measured on 30 November 2026 with the float twin on 64 page-like passages: 12 million tokens under the layers path alone gained 0.026 nats there and cost the float model 0.092)
# --device cuda: on a GPU (the default when there is one). With --ranges and --layer-quants (json files, the ones a run writes next to
# its checkpoint: model.ranges.json and model.layer-quants.json) nothing here needs the stick's toolchain: the fine-tune runs on any
# machine with PyTorch.
import argparse, json, math, pathlib, shutil, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import train.train_model as tm
import train.quant_twin as qt
import llm_reborn as lr

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="fine-tune a checkpoint under the stick's uint8 quantization")
  ap.add_argument("--init", required=True, type=pathlib.Path, help="the checkpoint to start from (.bin)")
  ap.add_argument("--data", required=True, type=pathlib.Path, help="a folder with train.bin and val.bin")
  ap.add_argument("--out", required=True, type=pathlib.Path)
  ap.add_argument("--tokens", type=float, default=4e6)
  ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps to stop at (0: until the tokens are done); the learning rate still follows --tokens")
  ap.add_argument("--device", default="auto", help="auto (a CUDA GPU if there is one, else the processor), cpu or cuda")
  ap.add_argument("--val", type=pathlib.Path, default=None, help="validation tokens (default: the data folder's val.bin)")
  ap.add_argument("--paths", default="chip,fused", help="what to train for, comma separated: chip (one prompt), fused (batches, three programs a layer), layers (batches, one program a layer: llm_reborn.FusedLayers), float (the model itself: one batch in two, so that its float loss does not drift); the steps alternate")
  ap.add_argument("--chip-quants", type=pathlib.Path, default=None, help="the chip path's quantization as json; default: tinycoral's own calibration")
  ap.add_argument("--stories", type=int, default=8, help="float stories of tinycoral's calibration, without --chip-quants")
  ap.add_argument("--calib", type=pathlib.Path, default=None, help="calibration passages of the fused path (default: <init>.calib.txt)")
  ap.add_argument("--res", type=pathlib.Path, default=None, help="the residual ranges the layers path trains under (default: <init>.res.json, train\\residual_ranges.py)")
  ap.add_argument("--ranges", type=pathlib.Path, default=None, help="the fused path's ranges as json, as a run keeps them (model.ranges.json; default: a calibration of the checkpoint: llm_reborn.calibrate, which needs the stick's toolchain)")
  ap.add_argument("--layer-quants", type=pathlib.Path, default=None, help="the quantization of the layer programs as json, as a run keeps it (model.layer-quants.json; default: computed from the ranges and the residual ranges, which needs the stick's toolchain)")
  ap.add_argument("--tokenizer", type=pathlib.Path, default=None, help="tokenizer.bin (default: tinycoral's)")
  ap.add_argument("--seq", type=int, default=128); ap.add_argument("--micro", type=int, default=16, help="sequences a forward pass")
  ap.add_argument("--accum", type=int, default=2, help="forward passes an optimizer step")
  ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--min-lr", type=float, default=1e-6)     # 1e-4 damaged a 15M model in a hundred steps
  ap.add_argument("--warmup", type=int, default=50, help="optimizer steps"); ap.add_argument("--wd", type=float, default=0.01)
  ap.add_argument("--threads", type=int, default=32); ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--save-every", type=int, default=500); ap.add_argument("--val-every", type=int, default=100); ap.add_argument("--val-seqs", type=int, default=32)
  ap.add_argument("--garde-derniers", type=int, default=4, metavar="N", help="keep the last N checkpoints as dernier_<step>.bin, to average them")
  ap.add_argument("--depuis-debut", action="store_true", help="train and validate on sequences that start where a document starts (a BOS token), as the page does on the stick (default: anywhere in the text)")
  ap.add_argument("--resume", action="store_true", help="resume an interrupted QAT run from --out/ckpt.pt")
  a = ap.parse_args()
  if a.device == "auto": a.device = "cuda" if torch.cuda.is_available() else "cpu"
  dev = torch.device(a.device)
  if dev.type not in ("cpu", "cuda"): raise ValueError(f"--device {a.device}: cpu or cuda")
  torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
  for s in (sys.stdout, sys.stderr):
    if hasattr(s, "reconfigure"): s.reconfigure(encoding="utf-8", errors="replace")
  chemins = [c.strip() for c in a.paths.split(",") if c.strip()]
  if not chemins or any(c not in ("chip", "fused", "layers", "float") for c in chemins):
    raise ValueError(f"--paths {a.paths!r}: expected comma-separated subset of chip, fused, layers, float")
  a.out.mkdir(parents=True, exist_ok=True)
  tok_src = a.init.with_name(a.init.stem + ".tokens.txt")
  if tok_src.is_file() and not (a.out / "model.tokens.txt").exists(): shutil.copyfile(tok_src, a.out / "model.tokens.txt")
  tokbin_src = a.tokenizer if (a.tokenizer is not None and a.tokenizer.is_file()) else lr.tokenizer_next_to(a.init)
  if tokbin_src is not None and tokbin_src.is_file() and not (a.out / "model.tokenizer.bin").exists():
    shutil.copyfile(tokbin_src, a.out / "model.tokenizer.bin")
  calib_src = a.calib if (a.calib is not None and a.calib.is_file()) else a.init.with_name(a.init.stem + ".calib.txt")
  if calib_src.is_file() and (a.calib is not None or not (a.out / "model.calib.txt").exists()):
    shutil.copyfile(calib_src, a.out / "model.calib.txt")
  train, vocab_t = tm.lire_jetons(a.data / "train.bin"); val, vocab_v = tm.lire_jetons(a.val or a.data / "val.bin")
  model = qt.charger(a.init); model.to(dev)
  if a.seq > model.seq_len: raise ValueError(f"--seq {a.seq} exceeds model max_context {model.seq_len}")
  if vocab_t != model.cfg["vocab_size"] or vocab_v != model.cfg["vocab_size"]:
    raise ValueError(f"token vocab ({vocab_t}/{vocab_v}) != model vocab ({model.cfg['vocab_size']})")
  if len(train) < a.seq + 1 or len(val) < a.seq + 1:
    raise ValueError(f"corpus too short for seq={a.seq} (train={len(train)}, val={len(val)})")
  layers_marker = a.out / "model.layers"
  if "layers" in chemins: layers_marker.touch()                    # llm_reborn.layers_next_to: the batch path with one program a layer, by default, for this model
  elif layers_marker.exists(): layers_marker.unlink()
  chip, chip_bos = qt.quantifications_split(a.init, a.chip_quants, a.stories) if "chip" in chemins else (None, None)
  ranges = couches = None
  cfg, w = lr.load_checkpoint(a.init)
  def _write_json(path:pathlib.Path, obj, **kw):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, **kw), encoding="utf-8"); tmp.replace(path)
  if "fused" in chemins or "layers" in chemins:
    if a.ranges:
      ranges = qt.en_tuples(json.loads(a.ranges.read_text(encoding="utf-8")))
    elif a.calib is not None:
      # Explicit --calib must calibrate on a.calib instead of short-circuiting on <init>.ranges.json.
      from tinygrad import Tensor
      lr.use_compiler()
      tok_c = lr.Tokenizer(a.tokenizer or lr.tokenizer_next_to(a.init) or lr.MODELS / "tokenizer.bin", cfg["vocab_size"])
      ctext = lr.calib_text_for(a.init, a.calib)
      calib_m = lr.build(cfg, w, lr.RangeLinear)
      cout = lr.RangeLinear(cfg["dim"], cfg["vocab_size"]); cout.weight = calib_m.output.weight; calib_m.output = cout
      for part in ctext.split("|"):
        toks_p = tok_c.encode(part)[:96]
        for cl in calib_m.layers:
          if hasattr(cl.attention, "cache_kv"): cl.attention.cache_kv = Tensor.zeros_like(cl.attention.cache_kv).contiguous().realize()
        calib_m(Tensor([toks_p]), 0, float("nan"), 0, 0.8, 0.0, 0.0)
      rmap = {"output": cout}
      for l_i, cl in enumerate(calib_m.layers):
        rmap.update({f"{l_i}.wqkv": cl.attention.wqkv, f"{l_i}.wo": cl.attention.wo, f"{l_i}.w1": cl.feed_forward.w1, f"{l_i}.w3": cl.feed_forward.w3, f"{l_i}.w2": cl.feed_forward.w2})
      ranges = {k: (c.lo_in, c.hi_in, c.lo_out, c.hi_out) for k, c in rmap.items()}
    else:
      ranges = lr.calibrate(a.init, cfg, w, lr.Tokenizer(a.tokenizer or lr.tokenizer_next_to(a.init) or lr.MODELS / "tokenizer.bin", cfg["vocab_size"]), lr.calib_text_for(a.init, None))
    _write_json(a.out / "model.ranges.json", ranges)   # what it trained under: the stick's batch path reads them next to model.bin
  if "layers" in chemins:
    residual = json.loads(a.res.read_text(encoding="utf-8")) if a.res else lr.residual_next_to(a.init)
    if residual is None: sys.exit(f"{a.init}: no {a.init.stem}.res.json next to it (train\\residual_ranges.py writes it), or --res")
    couches = qt.en_tuples(json.loads(a.layer_quants.read_text(encoding="utf-8"))) if a.layer_quants else lr.layer_quants(cfg, w, ranges, residual)
    _write_json(a.out / "model.res.json", residual)     # what it trained under: llm_reborn.FusedLayers reads it next to model.bin
    _write_json(a.out / "model.layer-quants.json", couches, default=lambda o: float(o) if isinstance(o, np.floating) else int(o))
  # "float" calls `model` directly (fast SDPA + eps=1e-5 matching validation) instead of 5D manual attention in Twin("chip").
  jumeaux = [model if p == "float" else qt.Twin(model, p, chip, ranges, couches=couches, chip_bos=chip_bos) for p in chemins]
  noms = list(chemins)
  # the embedding, the attention and the feed-forward weights decay; the norms do not
  matrices = [p for n, p in model.named_parameters() if p.dim() == 2]
  autres = [p for p in model.parameters() if p.dim() != 2]
  opt = torch.optim.AdamW([{"params": matrices, "weight_decay": a.wd}, {"params": autres, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95), fused=True)
  par_pas = a.micro * a.accum * a.seq
  total = int(math.ceil(a.tokens / par_pas))
  pas, faits = 0, 0
  if a.resume:
    ck_path = a.out / "ckpt.pt"
    if not ck_path.is_file(): raise FileNotFoundError(f"--resume requested but {ck_path} does not exist")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); pas, faits, total = ck["step"], ck["tokens"], max(total, ck["total"])
    rng.bit_generator.state = ck["rng"]
    if "torch_rng" in ck: torch.set_rng_state(ck["torch_rng"])
    if dev.type == "cuda" and "cuda_rng" in ck: torch.cuda.set_rng_state(ck["cuda_rng"], dev)
  fin = min(total, a.max_steps) if a.max_steps > 0 else total
  def debuts(jetons:np.ndarray, nom_f:str) -> np.ndarray:
    """where the documents of at least seq + 1 tokens start (their BOS)"""
    bos = np.flatnonzero(jetons == 1)
    if not len(bos): raise ValueError(f"{nom_f}: no BOS token found for --depuis-debut")
    fins = np.append(bos[1:], len(jetons))
    res = bos[fins - bos - 1 >= a.seq]
    if not len(res): raise ValueError(f"{nom_f}: no document of at least {a.seq} tokens for --depuis-debut (try smaller --seq)")
    return res
  debuts_train, debuts_val = (debuts(train, "train.bin"), debuts(val, "val.bin")) if a.depuis_debut else (None, None)
  val_pos = (debuts_val[np.linspace(0, len(debuts_val) - 1, a.val_seqs).astype(int)] if a.depuis_debut else
             np.linspace(0, len(val) - a.seq - 1, a.val_seqs).astype(np.int64))
  lots_val = [torch.from_numpy(np.stack([val[p:p + a.seq + 1] for p in val_pos[i:i + 8]]).astype(np.int64)) for i in range(0, len(val_pos), 8)]
  def lot(positions) -> torch.Tensor:
    t = torch.from_numpy(np.stack([train[p:p + a.seq + 1] for p in positions]).astype(np.int64))
    return t.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else t
  def perte(j, x:torch.Tensor) -> torch.Tensor:
    """the cross entropy of a twin or float model on a batch [B, seq + 1]"""
    if j is model: return model.loss(x)
    lg = j(x[:, :-1])
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), x[:, 1:].reshape(-1))
  def validation() -> dict:
    """sequence-weighted float loss and each twin's loss on val_seqs fixed sequences"""
    model.eval(); out = {"float": 0.0, **{n: 0.0 for n in noms if n != "float"}}; n_seq = 0
    with torch.no_grad():
      for x in lots_val:
        x = x.to(dev); bs = len(x); n_seq += bs
        out["float"] += float(model.loss(x)) * bs
        for n, j in zip(noms, jumeaux):
          if n != "float": out[n] += float(perte(j, x)) * bs
    model.train()
    return {k: v / max(1, n_seq) for k, v in out.items()}
  def _step_num(p:pathlib.Path) -> int:
    try: return int(p.stem.split("_")[1])
    except (IndexError, ValueError): return -1
  def sauver():
    ck_tmp = a.out / "ckpt.pt.tmp"
    payload = dict(model=model.state_dict(), optimizer=opt.state_dict(), step=pas, tokens=faits, total=total,
                   rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), cfg=model.cfg)
    if dev.type == "cuda": payload["cuda_rng"] = torch.cuda.get_rng_state(dev)
    torch.save(payload, ck_tmp); ck_tmp.replace(a.out / "ckpt.pt")
    tm.ecrire_bin(a.out / "model.bin", model)
    if a.garde_derniers > 0:
      garder = a.out / f"dernier_{pas:05d}.bin"
      gtmp = garder.with_suffix(".bin.tmp")
      shutil.copyfile(a.out / "model.bin", gtmp); gtmp.replace(garder)
      for ancien in sorted(a.out.glob("dernier_*.bin"), key=_step_num)[:-a.garde_derniers]: ancien.unlink()
    else:
      for ancien in a.out.glob("dernier_*.bin"): ancien.unlink()
  def lr_now() -> float:
    if pas < a.warmup: return a.lr * (pas + 1) / a.warmup
    r = min(1.0, (pas - a.warmup) / max(1, total - a.warmup))
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * r))
  print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters from {a.init.name}; paths {chemins}; corpus {len(train) / 1e6:.1f} M tokens; "
        f"{par_pas} tokens a step, {fin} steps = {fin * par_pas / 1e6:.0f} M tokens"
        + (f"; resumed at step {pas}" if a.resume else "")
        + (f"; every sequence starts where a document does ({len(debuts_train)} such documents)" if a.depuis_debut else "")
        + ("" if fin == total else f"; stopped there (--max-steps), the learning rate following {total}")
        + "; on " + ("the processor" if dev.type == "cpu" else torch.cuda.get_device_name(dev)), flush=True)
  journal = (a.out / "log.txt").open("a", encoding="utf-8")
  def dire(s:str): print(s, flush=True); journal.write(s + "\n"); journal.flush()
  if pas == 0:
    v = validation(); dire("before: " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()))
  deb, t10, win_steps = time.perf_counter(), time.perf_counter(), 0
  loss_win = torch.zeros((), device=dev, dtype=torch.float32)
  model.train()
  for g in opt.param_groups: g["lr"] = lr_now()
  while pas < fin:
    for i in range(a.accum):
      x = lot(rng.choice(debuts_train, a.micro) if a.depuis_debut else rng.integers(0, len(train) - a.seq, a.micro))
      with torch.autocast(dev.type, enabled=False):
        p = perte(jumeaux[(pas * a.accum + i) % len(jumeaux)] if "float" in chemins else jumeaux[pas % len(jumeaux)], x) / a.accum   # with float: each optimizer step mixes
      p.backward(); loss_win += p.detach().float()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    pas += 1; faits += par_pas; win_steps += 1
    for g in opt.param_groups: g["lr"] = lr_now()
    if pas % 10 == 0 or pas == fin:
      debit = win_steps * par_pas / max(1e-9, time.perf_counter() - t10)
      mean_loss = float(loss_win.item()) / max(1, win_steps)
      loss_win.zero_(); win_steps = 0
      ligne = f"step {pas:5d}/{fin}  {faits / 1e6:6.2f} M tokens  loss {mean_loss:.3f}  lr {lr_now():.2e}  {debit:5.0f} tok/s  {(time.perf_counter() - deb) / 60:5.1f} min  reste {(fin - pas) * par_pas / debit / 60:4.0f} min"
      if pas % a.val_every == 0 or pas == fin:
        v = validation(); ligne += "  val " + " ".join(f"{k[:2]} {x:.4f}" for k, x in v.items())
        with (a.out / "val.tsv").open("a", encoding="utf-8") as vf:
          vf.write(f"{pas}\t{faits}\t" + "\t".join(f"{v[k]:.4f}" for k in ["float"] + [n for n in noms if n != "float"]) + "\n")
      dire(ligne)
      t10 = time.perf_counter()
    if pas % a.save_every == 0 or pas == fin:
      sauver()
      t10 = time.perf_counter()
  journal.close()
  print("done" if fin == total else f"stopped at step {pas} of {total}", flush=True)
