# the model files TinyLM needs, fetched where they are looked for (coral.paths.models_dir: tinycoral\models in a checkout of the
# repository): TinyStories and its vocabulary, the French models. Downloaded once; anything already there is left alone.
# The list of files, their fingerprints and the download are in the package (coral\model_files.py): the language model fetches
# what it misses the first time it is asked for a model it knows; this is the same from a console.
#   .venv\Scripts\python get_models.py [tinystories15m tinystories260k ...]        default: TinyStories-15M
#   .venv\Scripts\python get_models.py --all                                       with the 260K and 42M checkpoints
#   .venv\Scripts\python get_models.py --fr                                        the French models: tinystories-fr-11m (and its
#                                                                                "-layers" form for batches), fr-base-16k, their vocabulary
import sys
from coral import model_files as MF, paths

if __name__ == "__main__":
  args = [a for a in sys.argv[1:] if not a.startswith("--")]
  if "--all" in sys.argv: args += [m for m in MF.WANT if m.startswith("tinystories")]
  if "--fr" in sys.argv: args += [m for m in MF.WANT if not m.startswith("tinystories")]
  want = sorted({MF._BY_LOWER.get(f.lower(), f) for m in (args or ["tinystories15m"]) for f in MF.WANT.get(m.lower(), (m,))})
  ok = all([MF.fetch(name) for name in want])
  marque = paths.models_dir() / MF.MARQUE_LAYERS
  if ok and (paths.models_dir() / "tinystories-fr-11m-layers.bin").is_file() and not marque.exists():
    marque.touch()                                            # written here: an empty file travels badly
  print("done" if ok else "SOME FILES ARE MISSING")
  sys.exit(0 if ok else 1)
