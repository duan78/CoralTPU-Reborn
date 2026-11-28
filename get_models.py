# the model files TinyLM needs, fetched where tinycoral's examples look for them (tinycoral/models): TinyStories and its
# vocabulary, from karpathy's repositories. Downloaded once; anything already there is left alone.
#   .venv\Scripts\python get_models.py [tinystories15m tinystories260k ...]        default: TinyStories-15M
#   .venv\Scripts\python get_models.py --all                                       with the 260K and 42M checkpoints
import sys, hashlib, pathlib, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
MODELS = HERE / "tinycoral" / "models"
TOKENIZER = "tokenizer.bin"
# file in tinycoral/models -> (url, size in bytes as fetched on 2026-11-28): what comes with another size is refused
FILES = {
  "stories15M.bin": ("https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin", 60816028),
  "stories42M.bin": ("https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin", 167020572),
  "stories260K.bin": ("https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin", 1056540),
  "tok512.bin": ("https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin", 6227),
  # llama2.c's tokenizer: the Hugging Face copy of the llama2.c repository refuses anonymous downloads, GitHub's does not
  TOKENIZER: ("https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin", 433869),
  # the same vocabulary in the form a fast tokenizer reads (train\build_tokens.py, train\train_model.py): a public mirror of Llama-2's
  "llama2-tokenizer.json": ("https://huggingface.co/NousResearch/Llama-2-7b-hf/resolve/main/tokenizer.json", 1842764),
}
MODELS_WANT = {"tinystories15m": ("stories15M.bin", TOKENIZER, "llama2-tokenizer.json"), "tinystories260k": ("stories260K.bin", "tok512.bin"), "tinystories42m": ("stories42M.bin", TOKENIZER)}

def fetch(name:str) -> bool:
  """one file, whole: False when what came is not the expected size. Nothing partial is kept"""
  url, size = FILES[name]
  dst = MODELS / name
  if dst.is_file() and dst.stat().st_size == size: return True
  MODELS.mkdir(parents=True, exist_ok=True)
  tmp = dst.with_suffix(dst.suffix + ".part")
  print(f"fetching {name} ({size / 1e6:.1f} MB) from {url.split('/')[2]} ...", flush=True)
  try:
    with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
      while chunk := r.read(1 << 20): f.write(chunk)
  except Exception as e:
    tmp.unlink(missing_ok=True)
    print(f"  failed: {e}")
    return False
  if tmp.stat().st_size != size:
    bad = tmp.stat().st_size
    tmp.unlink()
    print(f"  refused: {bad} bytes came, {size} expected")
    return False
  tmp.replace(dst)
  print(f"  kept in {dst}")
  return True

if __name__ == "__main__":
  args = [a for a in sys.argv[1:] if not a.startswith("--")]
  if "--all" in sys.argv: args += list(MODELS_WANT)
  want = sorted({f for m in (args or ["tinystories15m"]) for f in MODELS_WANT.get(m.lower(), (m,))})
  ok = all(fetch(name) for name in want)
  print("done" if ok else "SOME FILES ARE MISSING")
  sys.exit(0 if ok else 1)
