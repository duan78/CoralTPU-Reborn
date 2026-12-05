# where the package's files live: in a checkout of the repository (tinycoral's folders next to it, as setup.cmd makes them) or
# installed by pip, with nothing next to it. 4 December 2026: installed alone, the driver looked for its lock in the package's
# folder and the language model for its checkpoints in a tinycoral folder that was not there
from __future__ import annotations
import os, pathlib, tempfile
PACKAGE = pathlib.Path(__file__).resolve().parent
ROOT = PACKAGE.parent                                   # the repository in a checkout; site-packages when installed
NAME = "CoralTPU-Reborn" if os.name == "nt" else "coraltpu-reborn"

def _writable(folder: pathlib.Path) -> bool:
  """a file can be made there (the folder too, if it was missing)"""
  try:
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".coral-", suffix=".probe"): pass
    return True
  except OSError:
    return False

def user_dir(what: str) -> pathlib.Path:
  """a folder of the user's, for what the package writes outside a checkout: %LOCALAPPDATA%\\CoralTPU-Reborn\\<what> on Windows,
  $XDG_DATA_HOME/coraltpu-reborn/<what> (else ~/.local/share/...) elsewhere. Made by whoever puts a file in it"""
  if os.name == "nt": base = pathlib.Path(os.environ.get("LOCALAPPDATA") or pathlib.Path.home() / "AppData" / "Local")
  else: base = pathlib.Path(os.environ.get("XDG_DATA_HOME") or pathlib.Path.home() / ".local" / "share")
  return base / NAME / what

_state: pathlib.Path|None = None
def state_dir() -> pathlib.Path:
  """the lock and the hung marker: the package's folder when a file can be made there (a checkout, a virtual environment: as
  always), else a folder of the user's (an installation for every account)"""
  global _state
  if _state is None:
    _state = PACKAGE if _writable(PACKAGE) else user_dir("state")
    _state.mkdir(parents=True, exist_ok=True)
  return _state

def _checkout() -> bool:
  """the repository's own files sit next to the package (a checkout, an editable install), not the folder where every installed
  package is: decided when asked, from ROOT"""
  return (ROOT / "pyproject.toml").is_file() and (ROOT / "coral_reborn.py").is_file()

def models_dir() -> pathlib.Path:
  """where the model files are. CORALTPU_MODELS, if it is set; in a checkout of the repository, its models folder (tinycoral\\models:
  where setup.cmd and get_models.py put it, made or not yet — 5 December 2026: a clone without it yet was answered the user's
  folder); installed by pip without either, a folder of the user's, made when coral.model_files fetches the first file into it"""
  if (m := os.environ.get("CORALTPU_MODELS")): return pathlib.Path(m)
  if _checkout(): return ROOT / "models" if (ROOT / "models").is_dir() else ROOT / "tinycoral" / "models"
  return user_dir("models")
