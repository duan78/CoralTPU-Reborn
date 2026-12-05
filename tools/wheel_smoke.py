# the package as `pip install dist\coraltpu_reborn-*.whl` gives it, alone: no tinygrad, no torch, no checkout of the repository.
# What a first use does, without a stick (MOCKCORAL=1: the language model runs its bit model on the processor):
#   . the driver, the runtime and the modules import;
#   . the language model, asked for TinyStories-15M, fetches its files and tells a story;
#   . Google's classifier, the vision examples' default, asked for by its name: fetched too, then read (its graph, its Edge TPU
#     program) — the stick would run it.
# The models go where a user's go by default: a folder of the user's (coral.paths), the given empty folder standing for it.
#   .venv\Scripts\python tools\wheel_smoke.py <an empty folder to stand for the user's>
import os, pathlib, shutil, sys, time
HERE = pathlib.Path(__file__).resolve().parent.parent
home = pathlib.Path(sys.argv[1])
os.environ.pop("CORALTPU_MODELS", None)
os.environ["LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME"] = str(home)
os.environ.setdefault("MOCKCORAL", "1")
t0 = time.perf_counter()
import coral, coral.runtime, coral.device, coral_reborn, llm_reborn, stories_chip
if os.name == "nt": import coral.usbwin               # elsewhere the libusb bindings come through tinygrad: not alone there
from coral import paths, model_files
where = pathlib.Path(coral.__file__).resolve().parent
assert where.parent.name == "site-packages" and where != (HERE / "coral").resolve(), f"the package does not come from what pip installed ({where}): this checks the installed one"
print(f"the package from {where}", flush=True)
fw = where / "firmware" / "apex_latest_single_ep.bin"
assert fw.is_file() and fw.stat().st_size == 10783, f"the USB firmware does not travel with the installed package ({fw})"
print("the USB firmware is there: 10,783 bytes", flush=True)

models = paths.models_dir()
assert models == home / paths.NAME / "models", f"installed alone, the models were looked for in {models}"
print(f"the models will go to {models} (a folder of the user's: no CORALTPU_MODELS)", flush=True)
if models.is_dir():
  for f in models.iterdir(): shutil.rmtree(f) if f.is_dir() else f.unlink()
st = time.perf_counter()
lm = llm_reborn.TinyLM("tinystories15m", path="chip", keep=True)
files = sorted(p.name for p in models.iterdir())
print(f"first use: {len(files)} files in {models} in {time.perf_counter() - st:.1f} s: {files}", flush=True)
assert {"stories15M.bin", "tokenizer.bin"} <= set(files), files
st = time.perf_counter()
text = "".join(lm.stream("Once upon a time", 16))
print(f"a story ({lm.last['tokens']} tokens in {time.perf_counter() - st:.1f} s): 'Once upon a time' + {text!r}", flush=True)
assert text.startswith(", there was a little girl named Lily") and lm.last["tokens"] >= 10, text

from coral.executable import load_edgetpu_tflite
name = "mobilenet_v2_1.0_224_quant_edgetpu.tflite"
st = time.perf_counter()
model = model_files.vision_path(name)                  # what examples\classify.py asks for when there is no clone of tinycoral
kept = models / "test_data" / name
print(f"first use, vision: {name} in {time.perf_counter() - st:.1f} s, {model.stat().st_size / 1e6:.1f} MB, kept in {model.parent}", flush=True)
assert model == kept and model_files._sha256(model) == model_files.VISION[name][1], model
labels = coral_reborn.read_labels(model_files.vision_path("imagenet_labels.txt"))
assert len(labels) == 1001, len(labels)
g = coral_reborn.Graph(model)
exes = load_edgetpu_tflite(model)
n = sum(len(b.data) for e in exes for b in e.bitstreams)
print(f"{name}: {len(g.ops)} operators in its graph, {len(exes)} Edge TPU program(s), {n / 1e6:.1f} MB of instructions; {len(labels)} labels", flush=True)
assert exes and n > 0
assert "tinygrad" not in sys.modules, "tinygrad was imported: the package is not alone"
print(f"OK: the installed package alone, no tinygrad, in {time.perf_counter() - t0:.1f} s", flush=True)
