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
  a = ap.parse_args()
  if a.device == "auto": a.device = "cuda" if torch.cuda.is_available() else "cpu"
  dev = torch.device(a.device)
  if dev.type not in ("cpu", "cuda"): raise ValueError(f"--device {a.device}: cpu or cuda")
  torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
  for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8", errors="replace")
  a.out.mkdir(parents=True, exist_ok=True)
  for voisin in ("tokens.txt", "calib.txt"):                     # what the checkpoint may write, and what it is calibrated with: keep them next to model.bin
    src, dst = a.init.with_name(a.init.stem + "." + voisin), a.out / f"model.{voisin}"
    if src.is_file() and not dst.exists(): shutil.copyfile(src, dst)
  train, _ = tm.lire_jetons(a.data / "train.bin"); val, _ = tm.lire_jetons(a.val or a.data / "val.bin")
  model = qt.charger(a.init); model.to(dev)
  chemins = [c.strip() for c in a.paths.split(",") if c.strip()]
  if "layers" in chemins: (a.out / "model.layers").touch()                    # llm_reborn.layers_next_to: the batch path with one program a layer, by default, for this model
  chip = qt.quantifications(a.init, a.chip_quants, a.stories) if "chip" in chemins else None
  ranges = couches = None
  cfg, w = lr.load_checkpoint(a.init)
  if "fused" in chemins or "layers" in chemins:
    ranges = qt.en_tuples(json.loads(a.ranges.read_text(encoding="utf-8"))) if a.ranges else \
             lr.calibrate(a.init, cfg, w, lr.Tokenizer(a.tokenizer or lr.MODELS / "tokenizer.bin", cfg["vocab_size"]), lr.calib_text_for(a.init, a.calib))
    (a.out / "model.ranges.json").write_text(json.dumps(ranges), encoding="utf-8")   # what it trained under: the stick's batch path reads them next to model.bin
  if "layers" in chemins:
    residual = json.loads(a.res.read_text(encoding="utf-8")) if a.res else lr.residual_next_to(a.init)
    if residual is None: sys.exit(f"{a.init}: no {a.init.stem}.res.json next to it (train\\residual_ranges.py writes it), or --res")
    couches = qt.en_tuples(json.loads(a.layer_quants.read_text(encoding="utf-8"))) if a.layer_quants else lr.layer_quants(cfg, w, ranges, residual)
    (a.out / "model.res.json").write_text(json.dumps(residual), encoding="utf-8")     # what it trained under: llm_reborn.FusedLayers reads it next to model.bin
    (a.out / "model.layer-quants.json").write_text(json.dumps(couches, default=lambda o: float(o) if isinstance(o, np.floating) else int(o)), encoding="utf-8")   # and what train.quant_twin's twin of this path read: a run on a machine without the toolchain takes it back (--layer-quants)
  jumeaux = [qt.Twin(model, "chip", [{} for _ in model.layers], None, False, False, False) if p == "float" else qt.Twin(model, p, chip, ranges, couches=couches) for p in chemins]   # "float": the model itself, nothing on a grid
  noms = list(chemins)
  # the embedding, the attention and the feed-forward weights decay; the norms do not
  matrices = [p for n, p in model.named_parameters() if p.dim() == 2]
  autres = [p for p in model.parameters() if p.dim() != 2]
  opt = torch.optim.AdamW([{"params": matrices, "weight_decay": a.wd}, {"params": autres, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95), fused=True)
  par_pas = a.micro * a.accum * a.seq
  total = int(math.ceil(a.tokens / par_pas))
  fin = min(total, a.max_steps) if a.max_steps > 0 else total
  def debuts(jetons:np.ndarray) -> np.ndarray:
    """where the documents of at least seq + 1 tokens start (their BOS)"""
    bos = np.flatnonzero(jetons == 1); fins = np.append(bos[1:], len(jetons))
    return bos[fins - bos - 1 >= a.seq]
  debuts_train, debuts_val = (debuts(train), debuts(val)) if a.depuis_debut else (None, None)
  val_pos = (debuts_val[np.linspace(0, len(debuts_val) - 1, a.val_seqs).astype(int)] if a.depuis_debut else
             np.linspace(0, max(0, len(val) - a.seq - 1), a.val_seqs).astype(np.int64))
  lots_val = [torch.from_numpy(np.stack([val[p:p + a.seq + 1] for p in val_pos[i:i + 8]]).astype(np.int64)) for i in range(0, len(val_pos), 8)]
  def lot(positions) -> torch.Tensor: return torch.from_numpy(np.stack([train[p:p + a.seq + 1] for p in positions]).astype(np.int64)).to(dev)
  def perte(j:qt.Twin, x:torch.Tensor) -> torch.Tensor:
    """the cross entropy of a twin on a batch [B, seq + 1]"""
    lg = j(x[:, :-1])
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), x[:, 1:].reshape(-1))
  def validation() -> dict:
    """float loss and each twin's loss on val_seqs fixed sequences"""
    model.eval(); out = {"float": 0.0, **{n: 0.0 for n in noms if n != "float"}}
    with torch.no_grad():
      for x in lots_val:
        x = x.to(dev); out["float"] += float(model.loss(x))
        for n, j in zip(noms, jumeaux):
          if n != "float": out[n] += float(perte(j, x))
    model.train()
    return {k: v / len(lots_val) for k, v in out.items()}
  def sauver():
    tm.ecrire_bin(a.out / "model.bin", model)
    if a.garde_derniers > 0:
      garder = a.out / f"dernier_{pas:05d}.bin"
      shutil.copyfile(a.out / "model.bin", garder)
      for ancien in sorted(a.out.glob("dernier_*.bin"))[:-a.garde_derniers]: ancien.unlink()
    else:
      for ancien in a.out.glob("dernier_*.bin"): ancien.unlink()
  def lr_now() -> float:
    if pas < a.warmup: return a.lr * (pas + 1) / a.warmup
    r = min(1.0, (pas - a.warmup) / max(1, total - a.warmup))
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * r))
  print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters from {a.init.name}; paths {chemins}; corpus {len(train) / 1e6:.1f} M tokens; "
        f"{par_pas} tokens a step, {fin} steps = {fin * par_pas / 1e6:.0f} M tokens"
        + (f"; every sequence starts where a document does ({len(debuts_train)} such documents)" if a.depuis_debut else "")
        + ("" if fin == total else f"; stopped there (--max-steps), the learning rate following {total}")
        + "; on " + ("the processor" if dev.type == "cpu" else torch.cuda.get_device_name(dev)), flush=True)
  journal = (a.out / "log.txt").open("a", encoding="utf-8")
  def dire(s:str): print(s, flush=True); journal.write(s + "\n"); journal.flush()
  v = validation(); dire("before: " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()))
  pertes, deb, t10, pas, faits = [], time.perf_counter(), time.perf_counter(), 0, 0
  model.train()
  for g in opt.param_groups: g["lr"] = lr_now()
  while pas < fin:
    for i in range(a.accum):
      x = lot(rng.choice(debuts_train, a.micro) if a.depuis_debut else rng.integers(0, max(1, len(train) - a.seq - 1), a.micro))
      with torch.autocast(dev.type, enabled=False):
        p = perte(jumeaux[(pas * a.accum + i) % len(jumeaux)] if "float" in chemins else jumeaux[pas % len(jumeaux)], x) / a.accum   # with float: each optimizer step mixes
      p.backward(); pertes.append(float(p.detach()) * a.accum)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    pas += 1; faits += par_pas
    for g in opt.param_groups: g["lr"] = lr_now()
    if pas % 10 == 0 or pas == fin:
      debit = 10 * par_pas / max(1e-9, time.perf_counter() - t10); t10 = time.perf_counter()
      ligne = f"step {pas:5d}/{fin}  {faits / 1e6:6.2f} M tokens  loss {np.mean(pertes[-10:]):.3f}  lr {lr_now():.2e}  {debit:5.0f} tok/s  {(time.perf_counter() - deb) / 60:5.1f} min  reste {(fin - pas) * par_pas / debit / 60:4.0f} min"
      if pas % a.val_every == 0 or pas == fin:
        v = validation(); ligne += "  val " + " ".join(f"{k[:2]} {x:.4f}" for k, x in v.items())
        (a.out / "val.tsv").open("a", encoding="utf-8").write(f"{pas}\t{faits}\t" + "\t".join(f"{v[k]:.4f}" for k in ["float"] + [n for n in noms if n != "float"]) + "\n")
      dire(ligne)
    if pas % a.save_every == 0 or pas == fin: sauver()
  journal.close()
  print("done" if fin == total else f"stopped at step {pas} of {total}", flush=True)
