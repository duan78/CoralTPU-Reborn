# Google's stack (the August py39 environment) on one picture: what its tflite detection postprocess answers, to check
# coral_reborn.Detector against.
#   py39\python.exe bench\ssd_reference.py model_edgetpu.tflite picture.jpg [score]
import sys
from PIL import Image
from pycoral.adapters import detect
from pycoral.adapters import common
from pycoral.utils.edgetpu import make_interpreter

if __name__ == "__main__":
  it = make_interpreter(sys.argv[1])
  it.allocate_tensors()
  image = Image.open(sys.argv[2]).convert("RGB")
  common.set_resized_input(it, image.size, lambda size: image.resize(size, Image.LANCZOS))
  for _ in range(3): it.invoke()
  for o in detect.get_objects(it, float(sys.argv[3]) if len(sys.argv) > 3 else 0.0):
    b = o.bbox
    print(f"class {o.id} score {o.score:.6f} box {b.ymin:.6f} {b.xmin:.6f} {b.ymax:.6f} {b.xmax:.6f}")
