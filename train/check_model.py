# the model and the llama2.c export of train\train_model.py, against two references:
#   - tinygrad running the same weights (what runs on the stick, through llm_reborn): the logits must agree;
#   - the checkpoint in llama2.c's .pt form, when stories15M.pt is next to the repository: the same logits as the .bin.
#   .venv\Scripts\python train\check_model.py
import pathlib, sys, tempfile, importlib.util
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "tinycoral" / "tinygrad-src"))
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
  lr.use_stick("high")
  ref = lr.build(cfg, w, nn.Linear, jit=False)(Tensor([toks]), 0, float("nan"), 0, 0.8, 0.0, 0.0).numpy()[0, -1]
  ecart = float(np.abs(dernieres(modele, toks) - ref).max())
  check("against tinygrad on the same weights: the same logits", ecart < 0.05, f"largest gap {ecart:.4f} over {len(toks)} tokens")
  with tempfile.TemporaryDirectory() as d:
    out = pathlib.Path(d) / "export.bin"
    tm.ecrire_bin(out, modele)
    check("export has the size of the checkpoint it came from", out.stat().st_size == ck.stat().st_size, f"{out.stat().st_size} bytes")
    autre = neuf()
    tm.lire_bin(out, autre)
    check("written, read again: the same logits", float(np.abs(dernieres(modele, toks) - dernieres(autre, toks)).max()) == 0.0)
  pt = HERE.parent / "fr-model" / "models" / "stories15M.pt"
  if pt.exists():
    ckpt = torch.load(pt, map_location="cpu", weights_only=True)
    etat = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    depuis_pt = neuf()
    manquantes, _ = depuis_pt.load_state_dict(etat, strict=False)
    ecart = float(np.abs(dernieres(depuis_pt, toks) - dernieres(modele, toks)).max())
    check("llama2.c's .pt checkpoint loads into the model: the same logits as the .bin", not [k for k in manquantes if k != "head.weight"] and ecart < 0.05, f"largest gap {ecart:.4f}")
  else: print("INFO  no stories15M.pt here: the .pt path not tried")
  print("ALL PASS" if ok else "FAILURES", flush=True)
  sys.exit(0 if ok else 1)
