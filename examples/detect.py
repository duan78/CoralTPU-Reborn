# objects in a picture with an SSD compiled for the Edge TPU: the stick runs the model's Edge TPU program, the boxes are
# decoded and filtered here in numpy (coral_reborn). Python 3.12, no tflite interpreter, no libedgetpu.
#   .venv\Scripts\python examples\detect.py picture.jpg [picture ...] [--clock high|max] [--score 0.5] [--out folder]
# The default models are Google's own: in tinycoral/ref/edgetpu/test_data (cloned by setup.cmd), or fetched the first time they
# are asked for (coral.model_files: the package alone needs no clone). The COCO one numbers its classes as TensorFlow's COCO
# label map does: labels/coco_ssd.txt, not the 80 names of coco_labels.txt.
import argparse, pathlib, sys, time
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import coral_reborn as cr
from coral import model_files

MODELS = {"coco": ("ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", HERE / "labels" / "coco_ssd.txt"),
          "face": ("ssd_mobilenet_v2_face_quant_postprocess_edgetpu.tflite", HERE / "labels" / "face.txt")}

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="objects in a picture with an SSD compiled for the Edge TPU, on the stick")
  ap.add_argument("pictures", nargs="+")
  ap.add_argument("--model", default="coco", help="coco, face, or the path of another SSD compiled for the Edge TPU")
  ap.add_argument("--clock", default="max", choices=("high", "max"), help="250 or 500 MHz (default)")
  ap.add_argument("--score", type=float, default=0.5, help="detections below this score are dropped")
  ap.add_argument("--out", default=str(HERE / "detections"), help="where the annotated pictures go ('' for none)")
  a = ap.parse_args()
  name, labels_path = MODELS.get(a.model, (a.model, None))
  # a name Google published: in tinycoral's clone of the test data, or fetched the first time it is asked for
  try: model = model_files.vision_path(name) if name in model_files.VISION else pathlib.Path(name)
  except FileNotFoundError as e: sys.exit(str(e))
  with cr.Detector(model, a.clock, score=a.score) as det:
    raw_labels = cr.read_labels(labels_path) if (labels_path is not None and labels_path.is_file()) else None
    labels = raw_labels if (raw_labels is not None and len(raw_labels) == det.classes) else [f"class {i}" for i in range(det.classes)]
    print(f"{model.name}: {det.classes} classes, {det.input.y}x{det.input.x} input, {det.tpu.clock} clock")
    used_names: dict[str, int] = {}
    for picture in a.pictures:
      image = cr.load_image(picture, det.shape[:2])
      st = time.perf_counter()
      found = det.detect(image)
      ms = (time.perf_counter() - st) * 1e3
      print(f"{pathlib.Path(picture).name}: {len(found)} object(s) in {ms:.1f} ms")
      for d in found:
        name = str(labels[d.cls] if d.cls < len(labels) else d.cls)
        print(f"  {name:14s} {d.score:.3f}  y {d.box[0]:.3f}..{d.box[2]:.3f}  x {d.box[1]:.3f}..{d.box[3]:.3f}")
      if a.out and found:
        stem = pathlib.Path(picture).stem
        used_names[stem] = used_names.get(stem, 0) + 1
        fname = f"{stem}.jpg" if used_names[stem] == 1 else f"{stem}_{used_names[stem]}.jpg"
        out = pathlib.Path(a.out) / fname
        out.parent.mkdir(parents=True, exist_ok=True)
        cr.draw(picture, found, labels).save(out, quality=90)
        print(f"  drawn in {out}")
