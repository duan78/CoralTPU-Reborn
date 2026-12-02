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
  # the two batch paths agree without a stick (bench\paths_agree.py under MOCKCORAL=1): the lean one in numpy, tinygrad's steps
  r = subprocess.run([sys.executable, str(HERE / "bench" / "paths_agree.py"), "4", "24"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                     env={**os.environ, "MOCKCORAL": "1"})
  check("the lean batch path (numpy) and tinygrad's steps give the same logits, MOCKCORAL=1", r.returncode == 0,
        (r.stderr.strip().splitlines() if r.returncode else r.stdout.strip().splitlines() or [""])[-1][:160])   # a failure ends in stderr: its last line says why
  print("ALL PASS" if ok else "FAILURES", flush=True)
  sys.exit(0 if ok else 1)
