# the model files TinyLM needs, fetched where tinycoral's examples look for them (tinycoral/models): TinyStories and its
# vocabulary, from karpathy's repositories. Downloaded once; anything already there is left alone.
#   .venv\Scripts\python get_models.py [tinystories15m tinystories260k ...]        default: TinyStories-15M
#   .venv\Scripts\python get_models.py --all                                       with the 260K and 42M checkpoints
#   .venv\Scripts\python get_models.py --fr                                        the French models: tinystories-fr-11m (and its
#                                                                                "-layers" form for batches), fr-base-16k, their vocabulary
import sys, hashlib, pathlib, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
MODELS = HERE / "tinycoral" / "models"
TOKENIZER = "tokenizer.bin"
# file in tinycoral/models -> (url, size in bytes, sha256): any mismatch is refused
FILES = {
  "stories15M.bin": ("https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin", 60816028,
                     "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a"),
  "stories42M.bin": ("https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin", 167020572,
                     "9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b"),
  "stories260K.bin": ("https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin", 1056540,
                      "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"),
  "tok512.bin": ("https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin", 6227,
                 "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312"),
  # llama2.c's tokenizer: the Hugging Face copy of the llama2.c repository refuses anonymous downloads, GitHub's does not
  TOKENIZER: ("https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin", 433869,
              "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361"),
  # the same vocabulary in the form a fast tokenizer reads (train\build_tokens.py, train\train_model.py): a public mirror of Llama-2's
  "llama2-tokenizer.json": ("https://huggingface.co/NousResearch/Llama-2-7b-hf/resolve/main/tokenizer.json", 1842764,
                            "f7b50bcf6d6672eade5e43514d48e9c1e4e63a56aef7b14acdaca94ce93436f7"),
}
MODELS_WANT = {"tinystories15m": ("stories15M.bin", TOKENIZER, "llama2-tokenizer.json"), "tinystories260k": ("stories260K.bin", "tok512.bin"), "tinystories42m": ("stories42M.bin", TOKENIZER)}
# the French models (docs\llm.md, "A French model, ready to run"), on Hugging Face: TinyStories-FR-11M, its form adjusted for
# the batch path with one program a layer, and the French base it was fine-tuned from. Their vocabulary is French, 16 384
# tokens (train\train_tokenizer.py): it sits next to each checkpoint as <its name>.tokenizer.bin, which llm_reborn reads
HF_FR = "https://huggingface.co/Arnaud7513/TinyStories-FR-11M/resolve/main/"
FR_FILES = {  # file in tinycoral/models -> (size in bytes, sha256); the url is HF_FR + the file's name
  "tinystories-fr-11m.bin": (42826396, "90496de625b668078be95097a318f3a9ee0645f0f26fbcf37639ce3664a0be8f"),
  "tinystories-fr-11m.calib.txt": (5329, "f839000c9f55274cc7de110ac2108a8bbd64a2fdcc4b4935d1450bca5f79067f"),
  "tinystories-fr-11m.tokens.txt": (41442, "cf8471623417753c1e14791b592bb182eccc92ecd16dae9f6819850571cbf408"),
  "tinystories-fr-11m.tokenizer.bin": (228330, "e1666e8423c38e25a1fa230411614f42126266610751e69e87c9f55a694c2d3f"),
  "tinystories-fr-11m-layers.bin": (42826396, "8e186a06fbe3823d2c1354067dbb5ee8a1bb6e82c82c0e7a224fa2203398738e"),
  "tinystories-fr-11m-layers.calib.txt": (5329, "f839000c9f55274cc7de110ac2108a8bbd64a2fdcc4b4935d1450bca5f79067f"),
  "tinystories-fr-11m-layers.res.json": (1454, "4572f70dba221905239b9f550f279e1948b20e87afb3122ea55a299c89397709"),
  "tinystories-fr-11m-layers.ranges.json": (2793, "b1a7a5ef9a570e7038487f7a21c36376b198f53e3d4e8964793fa5d94f4bd00c"),
  "tinystories-fr-11m-layers.tokens.txt": (41442, "cf8471623417753c1e14791b592bb182eccc92ecd16dae9f6819850571cbf408"),
  "tinystories-fr-11m-layers.tokenizer.bin": (228330, "e1666e8423c38e25a1fa230411614f42126266610751e69e87c9f55a694c2d3f"),
  "fr-base-16k.bin": (42826396, "7e6575b4cf3636c307c8be1867a973ae7172ca419e2576da295c4251d92899a8"),
  "fr-base-16k.calib.txt": (4487, "11411b3a4b6fb3aa8ad6b540e32d6267a7a69cedd46079a30cee822e80f7a26a"),
  "fr-base-16k.tokenizer.bin": (228330, "e1666e8423c38e25a1fa230411614f42126266610751e69e87c9f55a694c2d3f"),
  "tokenizer-fr-16k.json": (1870711, "80c6cd57e3ab96d6bcf617a9127a357d2bc59727eedee3bbe76aa63a0f2fee33"),
}
FILES.update({name: (HF_FR + name, size, sha) for name, (size, sha) in FR_FILES.items()})
FR_WANT = {"tinystories-fr-11m": ("tinystories-fr-11m.bin", "tinystories-fr-11m.calib.txt", "tinystories-fr-11m.tokens.txt", "tinystories-fr-11m.tokenizer.bin", "tokenizer-fr-16k.json"),
           "tinystories-fr-11m-layers": ("tinystories-fr-11m-layers.bin", "tinystories-fr-11m-layers.calib.txt", "tinystories-fr-11m-layers.res.json", "tinystories-fr-11m-layers.ranges.json",
                                         "tinystories-fr-11m-layers.tokens.txt", "tinystories-fr-11m-layers.tokenizer.bin"),
           "fr-base-16k": ("fr-base-16k.bin", "fr-base-16k.calib.txt", "fr-base-16k.tokenizer.bin", "tokenizer-fr-16k.json")}
MARQUE_LAYERS = "tinystories-fr-11m-layers.layers"   # the empty file that makes every TinyLM take the batch path with one program a layer

def _sha256(path:pathlib.Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    while chunk := f.read(1 << 20): h.update(chunk)
  return h.hexdigest()

def fetch(name:str) -> bool:
  """one file, whole: False when size or SHA-256 differs from expected. Nothing partial or corrupt is kept"""
  if name not in FILES:
    print(f"  unknown file {name!r}: expected one of {sorted(FILES)} or {sorted(MODELS_WANT)}")
    return False
  url, size, want_sha = FILES[name]
  dst = MODELS / name
  if dst.is_file() and dst.stat().st_size == size and _sha256(dst) == want_sha: return True
  MODELS.mkdir(parents=True, exist_ok=True)
  tmp = dst.with_suffix(dst.suffix + ".part")
  print(f"fetching {name} ({size / 1e6:.1f} MB) from {url.split('/')[2]} ...", flush=True)
  h, written = hashlib.sha256(), 0
  try:
    with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
      while chunk := r.read(1 << 20):
        written += len(chunk)
        if written > size: raise ValueError(f"stream exceeded expected {size} bytes")
        h.update(chunk)
        f.write(chunk)
  except Exception as e:
    tmp.unlink(missing_ok=True)
    print(f"  failed: {e}")
    return False
  if written != size:
    tmp.unlink(missing_ok=True)
    print(f"  refused: {written} bytes came, {size} expected")
    return False
  got_sha = h.hexdigest()
  if got_sha != want_sha:
    tmp.unlink(missing_ok=True)
    print(f"  refused: SHA-256 {got_sha[:16]}... != expected {want_sha[:16]}...")
    return False
  tmp.replace(dst)
  print(f"  kept in {dst}")
  return True

if __name__ == "__main__":
  args = [a for a in sys.argv[1:] if not a.startswith("--")]
  if "--all" in sys.argv: args += list(MODELS_WANT)
  if "--fr" in sys.argv: args += list(FR_WANT)
  tous = {**MODELS_WANT, **FR_WANT}
  by_lower = {k.lower(): k for k in FILES}
  want = sorted({by_lower.get(f.lower(), f) for m in (args or ["tinystories15m"]) for f in tous.get(m.lower(), (m,))})
  ok = all([fetch(name) for name in want])
  marque = MODELS / MARQUE_LAYERS
  if ok and (MODELS / "tinystories-fr-11m-layers.bin").is_file() and not marque.exists():
    marque.touch()                                            # written here: an empty file travels badly
  print("done" if ok else "SOME FILES ARE MISSING")
  sys.exit(0 if ok else 1)
