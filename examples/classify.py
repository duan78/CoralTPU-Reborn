# what a picture shows, with a quantized classifier compiled for the Edge TPU: the stick runs its one program, the scores
# are read here. Python 3.12, no tflite interpreter, no libedgetpu.
#   .venv\Scripts\python examples\classify.py picture.jpg [picture ...] [--clock high|max] [--model path]
# The default model is Google's own: in tinycoral/ref/edgetpu/test_data (cloned by setup.cmd), or fetched the first time it is
# asked for (coral.model_files: the package alone needs no clone). Its labels start with a background line, as its 1001 scores do.
import argparse, pathlib, sys, time
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import coral_reborn as cr
from coral import model_files

MODEL, LABELS = "mobilenet_v2_1.0_224_quant_edgetpu.tflite", "imagenet_labels.txt"

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="what a picture shows, with a classifier compiled for the Edge TPU, on the stick")
  ap.add_argument("pictures", nargs="+")
  ap.add_argument("--clock", default="max", choices=("high", "max"), help="250 or 500 MHz (default)")
  ap.add_argument("--model", default=MODEL, help="the path of a classifier compiled for the Edge TPU (default: Google's MobileNet V2)")
  ap.add_argument("--labels", default=LABELS, help="its labels (default: Google's ImageNet labels)")
  a = ap.parse_args()
  # a name Google published: in tinycoral's clone of the test data, or fetched the first time it is asked for
  try:
    model = model_files.vision_path(a.model) if a.model in model_files.VISION else pathlib.Path(a.model)
    labels_path = model_files.vision_path(a.labels) if a.labels in model_files.VISION else pathlib.Path(a.labels)
  except FileNotFoundError as e: sys.exit(str(e))
  labels = cr.read_labels(labels_path)
  with cr.Classifier(model, a.clock) as clf:
    print(f"{model.name}: {'x'.join(str(v) for v in clf.shape)} input, {clf.tpu.clock} clock")
    warmed = False
    for picture in a.pictures:
      image = cr.load_image(picture, clf.shape[:2])
      if not warmed:
        for _ in range(3): clf.classify(image, 1)
        warmed = True
      st = time.perf_counter()
      best = clf.classify(image)
      ms = (time.perf_counter() - st) * 1e3
      print(f"{pathlib.Path(picture).name}: {ms:.2f} ms")
      for score, i in best: print(f"  {score:6.1%}  {labels[i] if i < len(labels) else i}")
