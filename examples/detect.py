# objects in a picture with an SSD compiled for the Edge TPU: the stick runs the model's Edge TPU program, the boxes are
# decoded and filtered here in numpy (coral_reborn). Python 3.12, no tflite interpreter, no libedgetpu.
#   .venv\Scripts\python examples\detect.py picture.jpg [picture ...] [--clock high|max] [--score 0.5] [--out folder]
# The default model is Google's own, in tinycoral/ref/edgetpu/test_data (cloned by setup.cmd). This model numbers its classes
# as TensorFlow's COCO label map does: labels/coco_ssd.txt, not the 80 names of coco_labels.txt.
import argparse, pathlib, sys, time
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import coral_reborn as cr

TEST_DATA = HERE / "tinycoral" / "ref" / "edgetpu" / "test_data"
MODELS = {"coco": (TEST_DATA / "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", HERE / "labels" / "coco_ssd.txt"),
          "face": (TEST_DATA / "ssd_mobilenet_v2_face_quant_postprocess_edgetpu.tflite", HERE / "labels" / "face.txt")}

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="objects in a picture with an SSD compiled for the Edge TPU, on the stick")
  ap.add_argument("pictures", nargs="+")
  ap.add_argument("--model", default="coco", help="coco, face, or the path of another SSD compiled for the Edge TPU")
  ap.add_argument("--clock", default="max", choices=("high", "max"), help="250 or 500 MHz (default)")
  ap.add_argument("--score", type=float, default=0.5, help="detections below this score are dropped")
  ap.add_argument("--out", default=str(HERE / "detections"), help="where the annotated pictures go ('' for none)")
  a = ap.parse_args()
  model, labels = MODELS.get(a.model, (pathlib.Path(a.model), None))
  det = cr.Detector(model, a.clock, score=a.score)
  if labels is None or len(cr.read_labels(labels)) != det.classes: labels = [f"class {i}" for i in range(det.classes)]
  else: labels = cr.read_labels(labels)
  print(f"{model.name}: {det.classes} classes, {det.input.y}x{det.input.x} input, {det.tpu.clock} clock")
  for picture in a.pictures:
    st = time.perf_counter()
    image = cr.load_image(picture, det.shape[:2])
    found = det.detect(image)
    ms = (time.perf_counter() - st) * 1e3
    print(f"{pathlib.Path(picture).name}: {len(found)} object(s) in {ms:.1f} ms")
    for d in found:
      print(f"  {labels[d.cls] if d.cls < len(labels) else d.cls:14s} {d.score:.3f}  y {d.box[0]:.3f}..{d.box[2]:.3f}  x {d.box[1]:.3f}..{d.box[3]:.3f}")
    if a.out and found:
      out = pathlib.Path(a.out) / (pathlib.Path(picture).stem + ".jpg")
      out.parent.mkdir(parents=True, exist_ok=True)
      cr.draw(picture, found, labels).save(out, quality=90)
      print(f"  drawn in {out}")
