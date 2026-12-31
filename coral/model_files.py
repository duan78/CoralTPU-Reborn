# the model files, and how those that are missing are fetched: TinyStories and its vocabulary from karpathy's repositories, the
# French models from Hugging Face. Known by size and SHA-256: a file that differs is refused and fetched again.
#   coral.model_files.ensure_model("tinystories15m")     the model's files are in the models folder when this answers True
#   python get_models.py tinystories15m --fr --all      the same from a console
#   coral.model_files.vision_path("mobilenet_v2_1.0_224_quant_edgetpu.tflite")    Google's vision models, the examples' defaults
# Where the models folder is: coral.paths.models_dir().
from __future__ import annotations
import hashlib, os, pathlib, time, urllib.request
from coral import paths

TOKENIZER = "tokenizer.bin"
# file in the models folder -> (url, size in bytes, sha256): any mismatch is refused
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
# what a model needs, by the name llm_reborn knows it under
WANT = {"tinystories15m": ("stories15M.bin", TOKENIZER, "llama2-tokenizer.json"), "tinystories260k": ("stories260K.bin", "tok512.bin"),
        "tinystories42m": ("stories42M.bin", TOKENIZER)}
# the French models (docs\llm.md, "A French model, ready to run"), on Hugging Face: TinyStories-FR-11M, its form adjusted for
# the batch path with one program a layer, and the French base it was fine-tuned from. Their vocabulary is French, 16 384
# tokens (train\train_tokenizer.py): it sits next to each checkpoint as <its name>.tokenizer.bin, which llm_reborn reads
HF_FR = "https://huggingface.co/Arnaud7513/TinyStories-FR-11M/resolve/main/"
FR_FILES = {  # file in the models folder -> (size in bytes, sha256); the url is HF_FR + the file's name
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
WANT.update({"tinystories-fr-11m": ("tinystories-fr-11m.bin", "tinystories-fr-11m.calib.txt", "tinystories-fr-11m.tokens.txt",
                                    "tinystories-fr-11m.tokenizer.bin", "tokenizer-fr-16k.json"),
             "tinystories-fr-11m-layers": ("tinystories-fr-11m-layers.bin", "tinystories-fr-11m-layers.calib.txt", "tinystories-fr-11m-layers.res.json",
                                           "tinystories-fr-11m-layers.ranges.json", "tinystories-fr-11m-layers.tokens.txt",
                                           "tinystories-fr-11m-layers.tokenizer.bin"),
             "fr-base-16k": ("fr-base-16k.bin", "fr-base-16k.calib.txt", "fr-base-16k.tokenizer.bin", "tokenizer-fr-16k.json")})
# Google's compiled vision models, the examples' defaults (examples\classify.py, examples\detect.py), with the classifier's labels:
# in a checkout they are in tinycoral's clone of its test data; installed by pip, they are fetched the first time they are asked
# for, into test_data under the models folder (vision_path). The labels are known by the bytes GitHub serves: a clone made on
# Windows has them with CRLF line endings
VISION_URL = "https://raw.githubusercontent.com/google-coral/edgetpu/master/test_data/"
VISION = {"mobilenet_v2_1.0_224_quant_edgetpu.tflite": (4067888, "a20b5112542b2e14e46a30c365ba03f25deb1c81b9ea42ec7b7dc2a59620f267"),
          "imagenet_labels.txt": (27691, "50f42753c6c6a76d4257b5f72cb506e6b8f7266cf8819edf7d3812cf549c4d41"),
          "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite": (6927320, "232775917b5e0162b25c07bb1502ec3bbdeb5d0f1a835aba3097d5a2f4fc11e1"),
          "ssd_mobilenet_v2_face_quant_postprocess_edgetpu.tflite": (6677928, "cce17f7c3c5bb8cbb885db916edbeb273240a7e58348aa0f9c07dbebdbd31fd9")}
FILES.update({name: (VISION_URL + name, size, sha) for name, (size, sha) in VISION.items()})
MARQUE_LAYERS = "tinystories-fr-11m-layers.layers"   # the empty file that makes every TinyLM take the batch path with one program a layer
_BY_LOWER = {k.lower(): k for k in FILES}

def _sha256(path:pathlib.Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    while chunk := f.read(1 << 20): h.update(chunk)
  return h.hexdigest()

def fetch(name:str, folder:pathlib.Path|None=None) -> bool:
  """one file, whole: False when its name is unknown or its size or SHA-256 differs from expected. Nothing partial or corrupt
  is kept. A file already there and whole is left alone"""
  folder = paths.models_dir() if folder is None else folder
  if name.lower() not in _BY_LOWER:
    print(f"  unknown file {name!r}: expected one of {sorted(FILES)} or {sorted(WANT)}")
    return False
  name = _BY_LOWER[name.lower()]
  url, size, want_sha = FILES[name]
  dst = folder / name
  if dst.is_file() and dst.stat().st_size == size and _sha256(dst) == want_sha: return True
  folder.mkdir(parents=True, exist_ok=True)
  tmp = folder / f"{dst.name}.{os.getpid()}.part"
  print(f"fetching {name} ({size / 1e6:.1f} MB) from {url.split('/')[2]} ..." if size >= 1e6 else f"fetching {name} ({size / 1e3:.0f} KB) from {url.split('/')[2]} ...", flush=True)
  for attempt in range(1, 4):
    h, written = hashlib.sha256(), 0
    try:
      with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
          written += len(chunk)
          if written > size: raise ValueError(f"stream exceeded expected {size} bytes")
          h.update(chunk)
          f.write(chunk)
      break
    except Exception as e:
      tmp.unlink(missing_ok=True)
      if attempt == 3:
        print(f"  failed after 3 attempts: {e}")
        return False
      print(f"  attempt {attempt} failed ({e}), retrying ...", flush=True)
      time.sleep(attempt)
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

def files_of(model:str) -> list[str]:
  """the files `model` needs in the models folder: every file of a name llm_reborn knows (tinystories15m, tinystories-fr-11m,
  ...: WANT), or `model` itself when it is a file's name; [] when it is neither"""
  if (files := WANT.get(model.lower())): return list(files)
  return [_BY_LOWER[model.lower()]] if model.lower() in _BY_LOWER else []

def ensure_model(model:str) -> bool:
  """every file `model` needs is in the models folder: those that were missing or truncated are fetched (size and SHA-256 checked).
  False when `model` is unknown to this (a checkpoint of one's own: nothing is fetched) or a file could not be fetched"""
  files = files_of(model)
  if not files: return False
  folder = paths.models_dir()
  missing = [f for f in files if not (folder / f).is_file() or (folder / f).stat().st_size != FILES[f][1]]
  if missing: print(f"{model}: {len(missing)} of its {len(files)} files to fetch into {folder}", flush=True)
  ok = all([fetch(f, folder) for f in missing])
  if ok and model.lower() == "tinystories-fr-11m-layers":
    mark_layers(folder)
  return ok

def vision_path(name:str) -> pathlib.Path:
  """one of Google's compiled vision models or its labels (VISION): where it is, fetched if it was not there — in tinycoral's
  clone of the test data when there is one, else in test_data under the models folder. Another name: its path in the clone.
  FileNotFoundError when it is neither there nor could be fetched"""
  local = paths.ROOT / "tinycoral" / "ref" / "edgetpu" / "test_data" / name
  if local.is_file(): return local
  if name not in VISION or not fetch(name, paths.models_dir() / "test_data"):
    raise FileNotFoundError(f"{name} is not in {local.parent} and it could not be fetched")
  return paths.models_dir() / "test_data" / name

def mark_layers(folder:pathlib.Path|None=None) -> bool:
  """the empty file that makes every TinyLM take the batch path with one program a layer, once the checkpoint it goes with is
  there (written here: an empty file travels badly)"""
  folder = paths.models_dir() if folder is None else folder
  if not (folder / "tinystories-fr-11m-layers.bin").is_file(): return False
  (folder / MARQUE_LAYERS).touch()
  return True
