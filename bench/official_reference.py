# The raw bytes of every output of the Edge TPU operation, this runtime against Google's (libedgetpu in a Python of its own),
# model by model, the same input on both sides. Those outputs are not always the graph's (a postprocess, an arg max, may
# follow on the host): a copy of the model is written whose graph outputs they are (the copy's `outputs` vector is rewritten
# in place), and Google's interpreter is given the copy. No stick for the first role, the stick alone for the next two.
#   python bench\official_reference.py prepare <models folder> <work folder> [model_edgetpu.tflite ...]
#   python bench\official_reference.py ours <work folder>
#   python bench\official_reference.py official <work folder> <python.exe of Google's stack>   (edgetpu.dll next to it)
#   python bench\official_reference.py compare <work folder>
# Each model runs as the first program after a reset on both sides. A model with several inputs gets its other inputs at
# their zero point, as Program.run_bytes() leaves them. On 4 December 2026, with pycoral's 14 models that have one Edge TPU
# operation: every byte identical (a signed tensor's differ by 0x80, the chip's being unsigned). The same comparison found
# two things that day: run_bytes() used to feed the first bytes of the picture as the traffic model's LSTM states, and MobileDet
# answers one way the first time it runs after a reset and another way from then on (the program reads chip memory before
# writing it) — in Google's runtime as well as here.
import json, pathlib, sys
import numpy as np

MODELES = ["mobilenet_v2_1.0_224_inat_plant_quant_edgetpu", "efficientnet-edgetpu-M_quant_edgetpu", "mobilenet_v1_1.0_224_quant_embedding_extractor_edgetpu",
           "mobilenet_v2_1.0_224_quant_edgetpu", "efficientnet-edgetpu-S_quant_edgetpu", "mobilenet_v2_1.0_224_inat_bird_quant_edgetpu",
           "mobilenet_v1_1.0_224_l2norm_quant_edgetpu", "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu", "ssd_mobilenet_v2_face_quant_postprocess_edgetpu",
           "ssdlite_mobiledet_edgetpu_320x320_coco_full_integer_quant_edgetpu", "deeplabv3_mnv2_pascal_quant_edgetpu", "deeplab_cityscapes_edgetpu",
           "efficientdet_lite0_320_ptq_edgetpu", "traffic_model_edgetpu"]


def prepare(dossier:pathlib.Path, travail:pathlib.Path, modeles:list[str]) -> None:
  import tflite.Model as TM
  from PIL import Image
  from coral.executable import load_edgetpu_tflite
  (travail / "copies").mkdir(parents=True, exist_ok=True)
  photo = Image.open(dossier / "parrot.jpg").convert("RGB")
  entrees, manifeste = {}, {}
  for nom in modeles:
    src = dossier / f"{nom}.tflite"
    data = bytearray(src.read_bytes())
    m = TM.GetRootAs(bytes(data), 0)
    g = m.Subgraphs(0)
    noms = [g.Tensors(i).Name().decode() for i in range(g.TensorsLength())]
    sorties = [g.Outputs(i) for i in range(g.OutputsLength())]
    k = next(i for i in range(g.OperatorsLength()) if g.Operators(i).OpcodeIndex() >= 0 and m.OperatorCodes(g.Operators(i).OpcodeIndex()).CustomCode() == b"edgetpu-custom-op")
    op = g.Operators(k)
    de_la_puce = [op.Outputs(j) for j in range(op.OutputsLength())]
    copie, visibles = src, [noms[i] for i in de_la_puce if i in sorties]
    if len(visibles) < len(de_la_puce):
      # as many graph outputs as there are entries to overwrite: the operation's first tensors
      n = min(len(sorties), len(de_la_puce))
      premier = g._tab.Vector(g._tab.Offset(8))                    # the file index of the first element of that vector
      assert data[premier - 4:premier] == len(sorties).to_bytes(4, "little"), nom
      assert data[premier:premier + 4 * len(sorties)] == b"".join(int(v).to_bytes(4, "little") for v in sorties), nom
      data[premier:premier + 4 * n] = b"".join(int(v).to_bytes(4, "little") for v in de_la_puce[:n])
      copie = travail / "copies" / src.name
      copie.write_bytes(bytes(data))
      visibles = [noms[i] for i in de_la_puce[:n]]
    inf = [e for e in load_edgetpu_tflite(src) if e.type != "PARAMETER_CACHING"][0]
    h, w = inf.inputs[0].y, inf.inputs[0].x
    entrees[nom] = np.asarray(photo.resize((w, h), Image.LANCZOS), np.uint8)
    manifeste[nom] = {"original": str(src), "officiel": str(copie), "sorties": visibles, "copie": copie != src}
    print(f"{nom}: {w}x{h}, {len(visibles)} of the operation's {len(de_la_puce)} outputs made graph outputs" + (" (copy)" if copie != src else ""))
  np.savez(travail / "entrees.npz", **entrees)
  (travail / "manifeste.json").write_text(json.dumps(manifeste, indent=1), encoding="utf-8")


def ours(travail:pathlib.Path) -> None:
  import coral_reborn as cr
  manifeste = json.loads((travail / "manifeste.json").read_text(encoding="utf-8"))
  entrees = np.load(travail / "entrees.npz")
  (travail / "nous").mkdir(exist_ok=True)
  for nom, info in manifeste.items():
    prog = cr.Program(info["original"], "max")
    o = prog(entrees[nom])
    prog.close()
    np.savez(travail / "nous" / f"{nom}.npz", **{n: o[n] for n in info["sorties"]})
    print(f"ours: {nom}: {len(info['sorties'])} outputs")


def officiel(travail:pathlib.Path) -> None:
  # under Google's Python: pycoral's packages, edgetpu.dll beside python.exe
  from pycoral.adapters import common  # noqa: F401  (imported first: the environment loads edgetpu.dll then)
  from tflite_runtime.interpreter import Interpreter, load_delegate
  dll = pathlib.Path(sys.executable).parent / "edgetpu.dll"
  manifeste = json.loads((travail / "manifeste.json").read_text(encoding="utf-8"))
  entrees = np.load(travail / "entrees.npz")
  (travail / "officiel").mkdir(exist_ok=True)
  for nom, info in manifeste.items():
    delegate = load_delegate(str(dll), {"device": "usb"})       # a delegate of its own: the model runs first, after a reset
    it = Interpreter(model_path=info["officiel"], experimental_delegates=[delegate])
    it.allocate_tensors()
    for k, d in enumerate(it.get_input_details()):
      arr = entrees[nom] if k == 0 else np.zeros(d["shape"], d["dtype"])
      if d["dtype"] != np.uint8: arr = (arr.astype(np.float32) / 127.5 - 1.0).astype(d["dtype"])
      it.set_tensor(d["index"], np.ascontiguousarray(arr.reshape(d["shape"])))
    it.invoke()
    out = {}
    for d in it.get_output_details():
      name = d["name"].decode() if isinstance(d["name"], bytes) else d["name"]
      if name in info["sorties"] and name not in out: out[name] = np.array(it.get_tensor(d["index"]))
    del it, delegate
    np.savez(travail / "officiel" / f"{nom}.npz", **out)
    print(f"Google's: {nom}: {len(out)} outputs")


def compare(travail:pathlib.Path) -> None:
  manifeste = json.loads((travail / "manifeste.json").read_text(encoding="utf-8"))
  total = differents = 0
  for nom, info in manifeste.items():
    f_n, f_o = travail / "nous" / f"{nom}.npz", travail / "officiel" / f"{nom}.npz"
    if not (f_n.is_file() and f_o.is_file()):
      print(f"{nom}: not run on both sides"); continue
    n, o = np.load(f_n), np.load(f_o)
    for name in o.files:
      # the chip's bytes are unsigned; Google's runtime hands a signed tensor back in two's complement (its byte xor 0x80)
      a = np.ascontiguousarray(n[name]).reshape(-1).view(np.uint8).astype(np.int16)
      b = (np.ascontiguousarray(o[name]).reshape(-1).view(np.uint8) ^ (0x80 if o[name].dtype == np.int8 else 0)).astype(np.int16)
      d = a - b
      total += d.size; differents += int((d != 0).sum())
      if (d != 0).any(): print(f"{nom} [{name[:40]}]: {int((d != 0).sum())} of {d.size} bytes differ, by {int(np.abs(d).max())} at most")
  print(f"{total - differents} of {total} bytes identical to Google's runtime" + ("" if differents else f", {len(manifeste)} models"))


if __name__ == "__main__":
  role, args = sys.argv[1], sys.argv[2:]
  if role == "prepare":
    dossier, travail = pathlib.Path(args[0]), pathlib.Path(args[1])
    prepare(dossier, travail, args[2:] or [n for n in MODELES if (dossier / f"{n}.tflite").is_file()])
  elif role == "ours": ours(pathlib.Path(args[0]))
  elif role == "official":
    travail = pathlib.Path(args[0])
    if len(args) > 1:                                    # this stack's Python: Google's runs the child role
      import subprocess
      r = subprocess.run([args[1], "-X", "utf8", __file__, "official-child", str(travail)], cwd=str(travail), capture_output=True, text=True, encoding="utf-8", errors="replace")
      print(r.stdout, r.stderr[-2000:], sep="\n"); sys.exit(r.returncode)
    officiel(travail)
  elif role == "official-child": officiel(pathlib.Path(args[0]))
  elif role == "compare": compare(pathlib.Path(args[0]))
  else: sys.exit(__doc__)
