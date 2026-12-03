# objects in a picture with an Ultralytics YOLO compiled for the Edge TPU: one chip program, the letterbox and the decoding of
# its boxes are done here in numpy (coral_reborn.Yolo). Python 3.12, no tflite interpreter, no libedgetpu.
#   .venv\Scripts\python examples\yolo.py picture.jpg [picture ...] --model yolov8n_full_integer_quant_edgetpu_160.tflite
# The model is not in get_models.py: `yolov8n_full_integer_quant_edgetpu_160.tflite` comes from jveitchmichaelis/edgetpu-yolo
# on GitHub (third party, trained on COCO). Its 80 classes are numbered as Ultralytics numbers them.
import argparse, pathlib, sys, time
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import numpy as np
from PIL import Image
import coral_reborn as cr

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
        "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
        "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
        "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="objects in a picture with an Ultralytics YOLO compiled for the Edge TPU, on the stick")
  ap.add_argument("pictures", nargs="+")
  ap.add_argument("--model", required=True, help="the .tflite of a YOLO (detect) compiled for the Edge TPU")
  ap.add_argument("--clock", default="max", choices=("high", "max"), help="250 or 500 MHz (default)")
  ap.add_argument("--score", type=float, default=0.25, help="detections below this score are dropped")
  ap.add_argument("--out", default=str(HERE / "detections"), help="where the annotated pictures go ('' for none)")
  a = ap.parse_args()
  model = pathlib.Path(a.model)
  with cr.Yolo(model, a.clock) as y:
    print(f"{model.name}: {y.classes} classes, {y.shape[1]}x{y.shape[0]} input, {y.tpu.clock} clock")
    for picture in a.pictures:
      image = np.asarray(Image.open(picture).convert("RGB"), np.uint8)
      st = time.perf_counter()
      found = y.detect(image, score=a.score)
      ms = (time.perf_counter() - st) * 1e3
      print(f"{pathlib.Path(picture).name}: {len(found)} object(s) in {ms:.1f} ms")
      for d in found:
        print(f"  {COCO[d.cls] if d.cls < len(COCO) else d.cls:14s} {d.score:.3f}  x {d.box[0]:.0f}..{d.box[2]:.0f}  y {d.box[1]:.0f}..{d.box[3]:.0f}")
      if a.out and found:
        cr.draw(picture, found, COCO).save(pathlib.Path(a.out) / (pathlib.Path(picture).stem + ".jpg"))
