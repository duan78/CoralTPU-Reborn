# online logit (KL) + cross-entropy distillation for a TinyStories-15M-shaped llama2.c student, on a CUDA GPU or CPU.
# The teacher can be:
#   - a Hugging Face causal LM sharing the student's vocabulary (--teacher bofenghuang/vigogne-2-13b-instruct, bf16 in VRAM), or
#   - another llama2.c .bin checkpoint (--teacher-bin teacher.bin), usable offline and in CI tests without transformers.
# Sparse top-K teacher KL (--top-k 64) keeps full-vocab normalization on the student (so no mass can leak outside top-K)
# while avoiding giant float32 [B, T, V] teacher probability tensors in VRAM.
#   python train\distill_kl.py --init student.bin --teacher bofenghuang/vigogne-2-13b-instruct --data data_dir --out run_dir --tokens 25e6
import argparse, math, pathlib, shutil, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import train.train_model as tm
import train.quant_twin as qt
import llm_reborn as lr

BOS = 1


def kl_ce_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, targets: torch.Tensor,
               alpha: float = 0.5, temperature: float = 2.0, top_k: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """combined (1 - alpha) * CE + alpha * T^2 * KL(p_teacher || p_student).
  When top_k > 0 and top_k < V, teacher probabilities are renormalized over the teacher's top-k logits while the student
  log-probabilities remain normalized over the FULL vocabulary (via log_softmax + gather): strictly non-negative, prevents
  probability leakage outside top-k, and equals exact full KL when top_k == 0 or top_k >= V."""
  V = student_logits.shape[-1]
  if teacher_logits.shape[-1] != V:
    raise ValueError(f"teacher vocab {teacher_logits.shape[-1]} != student vocab {V}")
  s_flat = student_logits.reshape(-1, V).float()
  t_flat = teacher_logits.reshape(-1, V)
  ce = F.cross_entropy(s_flat, targets.reshape(-1))
  if alpha <= 0.0:
    return ce, ce.detach(), torch.zeros_like(ce)
  inv_T = 1.0 / temperature
  s_logp = F.log_softmax(s_flat * inv_T, dim=-1)
  if 0 < top_k < V:
    t_vals, t_idx = torch.topk(t_flat.float(), top_k, dim=-1)
    t_logp = F.log_softmax(t_vals * inv_T, dim=-1)
    t_p = t_logp.exp()
    s_logp_k = s_logp.gather(-1, t_idx)
    kl = (t_p * (t_logp - s_logp_k)).sum(dim=-1).mean() * (temperature * temperature)
  else:
    t_logp = F.log_softmax(t_flat.float() * inv_T, dim=-1)
    kl = F.kl_div(s_logp, t_logp, log_target=True, reduction="batchmean") * (temperature * temperature)
  total = (1.0 - alpha) * ce + alpha * kl
  return total, ce.detach(), kl.detach()


def load_teacher(teacher_id: str | None, teacher_bin: pathlib.Path | None, dev: torch.device, dtype: torch.dtype):
  """returns (callable(tokens_in) -> logits, vocab_size, label)"""
  if teacher_bin is not None:
    m = qt.charger(teacher_bin).to(dev)
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return (lambda x: m(x)), m.cfg["vocab_size"], f"bin:{teacher_bin.name}"
  if not teacher_id:
    raise ValueError("pass either --teacher <hf_model_id> or --teacher-bin <path.bin>")
  from transformers import AutoModelForCausalLM
  kw = {}
  if dev.type == "cuda": kw["device_map"] = {"": dev.index or 0}
  try:
    m = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=dtype, **kw)
  except TypeError:
    m = AutoModelForCausalLM.from_pretrained(teacher_id, torch_dtype=dtype, **kw)
  if dev.type != "cuda": m.to(dev)
  m.eval()
  for p in m.parameters(): p.requires_grad_(False)
  return (lambda x: m(input_ids=x, use_cache=False).logits), int(m.config.vocab_size), teacher_id


def main():
  ap = argparse.ArgumentParser(description="online KL + CE distillation from a teacher LM into a llama2.c student")
  ap.add_argument("--init", required=True, type=pathlib.Path, help="starting student checkpoint (.bin)")
  ap.add_argument("--data", required=True, type=pathlib.Path, help="folder with train.bin and val.bin")
  ap.add_argument("--out", required=True, type=pathlib.Path)
  ap.add_argument("--teacher", default=None, help="Hugging Face causal LM id sharing the student's tokenizer")
  ap.add_argument("--teacher-bin", type=pathlib.Path, default=None, help="local llama2.c .bin teacher (offline / CI)")
  ap.add_argument("--tokens", type=float, default=25e6)
  ap.add_argument("--max-steps", type=int, default=0)
  ap.add_argument("--device", default="auto")
  ap.add_argument("--seq", type=int, default=192)
  ap.add_argument("--micro", type=int, default=16)
  ap.add_argument("--accum", type=int, default=4)
  ap.add_argument("--lr", type=float, default=1.5e-4)
  ap.add_argument("--min-lr", type=float, default=1.5e-5)
  ap.add_argument("--warmup", type=int, default=100)
  ap.add_argument("--wd", type=float, default=0.05)
  ap.add_argument("--alpha", type=float, default=0.5, help="weight of KL loss vs CE loss (0..1)")
  ap.add_argument("--temperature", type=float, default=2.0, help="distillation softmax temperature")
  ap.add_argument("--top-k", type=int, default=0, help="top-k teacher logits per position (0: exact full-vocab KL)")
  ap.add_argument("--depuis-debut", action="store_true", help="start training sequences at BOS document starts")
  ap.add_argument("--bf16", type=int, default=1)
  ap.add_argument("--compile", action="store_true", help="torch.compile the student on CUDA")
  ap.add_argument("--threads", type=int, default=32)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--save-every", type=int, default=250)
  ap.add_argument("--val-every", type=int, default=50)
  ap.add_argument("--val-seqs", type=int, default=64)
  ap.add_argument("--garde-derniers", type=int, default=4)
  ap.add_argument("--resume", action="store_true")
  a = ap.parse_args()
  if a.device == "auto": a.device = "cuda" if torch.cuda.is_available() else "cpu"
  dev = torch.device(a.device)
  if dev.type not in ("cpu", "cuda"): raise ValueError(f"--device {a.device}: cpu or cuda")
  type_dev = dev.type
  dt = torch.bfloat16 if type_dev == "cpu" or tm.bf16_natif(dev) else torch.float16
  torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
  for s in (sys.stdout, sys.stderr):
    if hasattr(s, "reconfigure"): s.reconfigure(encoding="utf-8", errors="replace")
  a.out.mkdir(parents=True, exist_ok=True)

  # Propagate sidecar metadata next to the student checkpoint.
  for suffix in (".tokens.txt", ".calib.txt", ".tokenizer.bin"):
    src = a.init.with_name(a.init.stem + suffix)
    dst = a.out / ("model" + suffix)
    if src.is_file() and not dst.exists(): shutil.copyfile(src, dst)

  train, vocab_t = tm.lire_jetons(a.data / "train.bin")
  val, vocab_v = tm.lire_jetons(a.data / "val.bin")
  raw_student = qt.charger(a.init).to(dev)
  if a.seq > raw_student.seq_len: raise ValueError(f"--seq {a.seq} exceeds student max_context {raw_student.seq_len}")
  if vocab_t != raw_student.cfg["vocab_size"] or vocab_v != raw_student.cfg["vocab_size"]:
    raise ValueError(f"token vocab ({vocab_t}/{vocab_v}) != student vocab ({raw_student.cfg['vocab_size']})")
  if len(train) < a.seq + 1 or len(val) < a.seq + 1:
    raise ValueError(f"corpus too short for seq={a.seq}")

  t0_load = time.perf_counter()
  teacher_fn, t_vocab, t_label = load_teacher(a.teacher, a.teacher_bin, dev, dt if a.bf16 else torch.float32)
  if t_vocab != raw_student.cfg["vocab_size"]:
    raise ValueError(f"teacher vocab {t_vocab} != student vocab {raw_student.cfg['vocab_size']}")
  print(f"teacher {t_label} loaded in {time.perf_counter() - t0_load:.1f} s (vocab {t_vocab})", flush=True)

  student = torch.compile(raw_student) if (a.compile and type_dev == "cuda") else raw_student
  matrices = [p for _, p in raw_student.named_parameters() if p.dim() == 2]
  autres = [p for p in raw_student.parameters() if p.dim() != 2]
  opt = torch.optim.AdamW([{"params": matrices, "weight_decay": a.wd}, {"params": autres, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95), fused=True)
  echelle = torch.amp.GradScaler(type_dev, enabled=bool(a.bf16) and dt == torch.float16)

  par_pas = a.micro * a.accum * a.seq
  total = int(math.ceil(a.tokens / par_pas))
  pas, faits = 0, 0
  if a.resume:
    ck_path = a.out / "ckpt.pt"
    if not ck_path.is_file(): raise FileNotFoundError(f"--resume requested but {ck_path} does not exist")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    raw_student.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
    pas, faits, total = ck["step"], ck["tokens"], max(total, ck["total"])
    rng.bit_generator.state = ck["rng"]
    if "scaler" in ck and echelle.is_enabled(): echelle.load_state_dict(ck["scaler"])
    if "torch_rng" in ck: torch.set_rng_state(ck["torch_rng"])
    if type_dev == "cuda" and "cuda_rng" in ck: torch.cuda.set_rng_state(ck["cuda_rng"], dev)
  fin = min(total, a.max_steps) if a.max_steps > 0 else total

  bos_starts = None
  if a.depuis_debut:
    bos = np.flatnonzero(train == BOS)
    bos = bos[bos + a.seq + 1 <= len(train)]
    if not len(bos): raise ValueError("no BOS position with seq+1 tokens remaining for --depuis-debut")
    bos_starts = bos

  val_pos = np.linspace(0, len(val) - a.seq - 1, a.val_seqs).astype(np.int64)
  lots_val = [torch.from_numpy(np.stack([val[p:p + a.seq + 1] for p in val_pos[i:i + 16]]).astype(np.int64)) for i in range(0, len(val_pos), 16)]

  def lot(positions) -> torch.Tensor:
    t = torch.from_numpy(np.stack([train[p:p + a.seq + 1] for p in positions]).astype(np.int64))
    return t.pin_memory().to(dev, non_blocking=True) if type_dev == "cuda" else t

  def autocast(): return torch.autocast(type_dev, dtype=dt, enabled=bool(a.bf16))

  def validation() -> float:
    raw_student.eval(); s, n_seq = 0.0, 0
    with torch.no_grad(), autocast():
      for x in lots_val:
        xb = x.to(dev)
        lg = raw_student(xb[:, :-1])
        s += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), xb[:, 1:].reshape(-1))) * len(x)
        n_seq += len(x)
    raw_student.train()
    return s / max(1, n_seq)

  def _step_num(p: pathlib.Path) -> int:
    try: return int(p.stem.split("_")[1])
    except (IndexError, ValueError): return -1

  def sauver():
    ck_tmp = a.out / "ckpt.pt.tmp"
    payload = dict(model=raw_student.state_dict(), optimizer=opt.state_dict(), step=pas, tokens=faits, total=total,
                   rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), cfg=raw_student.cfg)
    if echelle.is_enabled(): payload["scaler"] = echelle.state_dict()
    if type_dev == "cuda": payload["cuda_rng"] = torch.cuda.get_rng_state(dev)
    torch.save(payload, ck_tmp); ck_tmp.replace(a.out / "ckpt.pt")
    tm.ecrire_bin(a.out / "model.bin", raw_student)
    if a.garde_derniers > 0:
      garder = a.out / f"dernier_{pas:05d}.bin"
      gtmp = garder.with_suffix(".bin.tmp")
      shutil.copyfile(a.out / "model.bin", gtmp); gtmp.replace(garder)
      for ancien in sorted(a.out.glob("dernier_*.bin"), key=_step_num)[:-a.garde_derniers]: ancien.unlink()

  def lr_now() -> float:
    if pas < a.warmup: return a.lr * (pas + 1) / max(1, a.warmup)
    r = min(1.0, (pas - a.warmup) / max(1, total - a.warmup))
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1.0 + math.cos(math.pi * r))

  journal = (a.out / "log.txt").open("a", encoding="utf-8")
  ou = "the processor" if type_dev == "cpu" else torch.cuda.get_device_name(dev)
  print(f"distill_kl on {ou}, alpha={a.alpha}, T={a.temperature}, top_k={a.top_k}, seq={a.seq}, {par_pas} tok/step, {fin}/{total} steps", flush=True)
  if pas == 0:
    v0 = validation()
    print(f"validation loss before the first step: {v0:.4f}", flush=True)
    journal.write(f"validation loss before the first step: {v0:.4f}\n")
    with (a.out / "val.tsv").open("a", encoding="utf-8") as vf: vf.write(f"0\t0\t{v0:.4f}\n")

  deb, t10, win_steps = time.perf_counter(), time.perf_counter(), 0
  ce_win = torch.zeros((), device=dev, dtype=torch.float32)
  kl_win = torch.zeros((), device=dev, dtype=torch.float32)
  raw_student.train()
  for g in opt.param_groups: g["lr"] = lr_now()
  while pas < fin:
    for _ in range(a.accum):
      pos = bos_starts[rng.integers(0, len(bos_starts), a.micro)] if bos_starts is not None else rng.integers(0, len(train) - a.seq, a.micro)
      x = lot(pos)
      x_in, tgt = x[:, :-1], x[:, 1:]
      with torch.no_grad(), autocast():
        t_logits = teacher_fn(x_in)
      with autocast():
        s_logits = student(x_in)
        perte, ce_v, kl_v = kl_ce_loss(s_logits, t_logits, tgt, alpha=a.alpha, temperature=a.temperature, top_k=a.top_k)
        perte = perte / a.accum
      del t_logits, s_logits
      echelle.scale(perte).backward()
      ce_win += ce_v / a.accum
      kl_win += kl_v / a.accum
    echelle.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(raw_student.parameters(), 1.0)
    echelle.step(opt); opt.zero_grad(set_to_none=True); echelle.update()
    pas += 1; faits += par_pas; win_steps += 1
    for g in opt.param_groups: g["lr"] = lr_now()
    if pas % 10 == 0 or pas == fin:
      debit = win_steps * par_pas / max(1e-9, time.perf_counter() - t10)
      ce_m = float(ce_win.item()) / max(1, win_steps)
      kl_m = float(kl_win.item()) / max(1, win_steps)
      ce_win.zero_(); kl_win.zero_(); win_steps = 0
      v = validation() if pas % a.val_every == 0 or pas == fin else None
      reste = (fin - pas) * par_pas / debit
      ligne = (f"step {pas:6d}/{fin}  {faits / 1e6:7.2f} M tokens  ce {ce_m:.3f}  kl {kl_m:.3f}"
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


if __name__ == "__main__":
  main()
