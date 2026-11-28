# what a picture shows, with a quantized classifier compiled for the Edge TPU: the stick runs its one program, the scores
# are read here. Python 3.12, no tflite interpreter, no libedgetpu.
#   .venv\Scripts\python examples\classify.py picture.jpg [picture ...] [--clock high|max] [--model path]
# The default model is Google's own, in tinycoral/ref/edgetpu/test_data (cloned by setup.cmd); its labels start with a
# background line, as its 1001 scores do.
import argparse, pathlib, sys, time
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import coral_reborn as cr

TEST_DATA = HERE / "tinycoral" / "ref" / "edgetpu" / "test_data"
MODEL, LABELS = TEST_DATA / "mobilenet_v2_1.0_224_quant_edgetpu.tflite", TEST_DATA / "imagenet_labels.txt"

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="what a picture shows, with a classifier compiled for the Edge TPU, on the stick")
  ap.add_argument("pictures", nargs="+")
  ap.add_argument("--clock", default="max", choices=("high", "max"), help="250 or 500 MHz (default)")
  ap.add_argument("--model", default=str(MODEL))
  ap.add_argument("--labels", default=str(LABELS))
  a = ap.parse_args()
  clf, labels = cr.Classifier(a.model, a.clock), cr.read_labels(a.labels)
  print(f"{pathlib.Path(a.model).name}: {'x'.join(str(v) for v in clf.shape)} input, {clf.tpu.clock} clock")
  for picture in a.pictures:
    image = cr.load_image(picture, clf.shape[:2])
    for _ in range(3): clf.classify(image, 1)
    st = time.perf_counter()
    best = clf.classify(image)
    ms = (time.perf_counter() - st) * 1e3
    print(f"{pathlib.Path(picture).name}: {ms:.2f} ms")
    for score, i in best: print(f"  {score:6.1%}  {labels[i] if i < len(labels) else i}")
