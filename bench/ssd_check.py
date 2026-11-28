# detections of an SSD compiled for the Edge TPU, from the new runtime on the stick, against the tflite detection postprocess
# of the current TFLite runtime on the CPU: the same model without its Edge TPU op (the int8 file of the same name in the
# same folder or in tinycoral/ref/edgetpu/test_data) run by ai-edge-litert. The two models quantize a few layers differently,
# so scores and boxes agree within a few steps, not to the bit.
#   .venv\Scripts\python bench\ssd_check.py model_edgetpu.tflite picture [picture ...] [--max] [--draw]
import sys, time, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import coral_reborn as cr
from ai_edge_litert.interpreter import Interpreter

HERE = pathlib.Path(__file__).resolve().parent.parent

def official(model:pathlib.Path, image:np.ndarray) -> list[cr.Detection]:
  """what TFLite_Detection_PostProcess answers in the current TFLite runtime, on the model's int8 twin"""
  name = model.name.replace("_edgetpu.tflite", ".tflite")
  cpu = [p for p in (model.with_name(name), HERE / "tinycoral" / "ref" / "edgetpu" / "test_data" / name) if p.exists()]
  if not cpu: return []
  it = Interpreter(str(cpu[0]))
  it.allocate_tensors()
  it.set_tensor(it.get_input_details()[0]["index"], image[None])
  it.invoke()
  boxes, classes, scores, num = (it.get_tensor(t["index"]) for t in it.get_output_details())
  return [cr.Detection(scores[0][i], classes[0][i], boxes[0][i]) for i in range(int(num[0]))]

if __name__ == "__main__":
  args = [a for a in sys.argv[1:] if not a.startswith("--")]
  model, pictures = pathlib.Path(args[0]), args[1:]
  clock = "max" if "--max" in sys.argv else "high"
  det = cr.Detector(model, clock)
  print(f"{model.name} at {clock} clock: {det.max_detections} detections at most, overlap threshold {det.iou:g}, {len(det.anchors)} anchors")
  worst_score = worst_box = 0.0
  # this model numbers its classes as TensorFlow's COCO label map does (90 slots, 10 unused)
  labels = cr.read_labels(HERE / "labels" / ("coco_ssd.txt" if det.classes == 90 else "face.txt"))
  for picture in pictures:
    image = cr.load_image(picture, det.shape[:2])
    det.detect(image, 0.0)
    st = time.perf_counter()
    mine = det.detect(image, 0.0)
    ms = (time.perf_counter() - st) * 1e3
    theirs = official(model, image)
    # the tail of the list is noise at a few percent, one that a quantization step reorders: compare what is clearly detected
    sure = 0.2
    mine_s = [d for d in mine if d.score >= sure]
    theirs_s = [d for d in theirs if d.score >= sure]
    same = [m.cls for m in mine_s] == [int(t.cls) for t in theirs_s]
    ds = max((abs(m.score - t.score) for m, t in zip(mine_s, theirs_s)), default=0.0)
    db = max((np.abs(m.box - t.box).max() for m, t in zip(mine_s, theirs_s)), default=0.0)
    worst_score, worst_box = max(worst_score, ds), max(worst_box, db)
    print(f"  {pathlib.Path(picture).name:18s} new runtime: {len(mine):2d} detections in {ms:5.1f} ms, {len(mine_s)} with a score >= {sure:g} | "
          f"official op: {len(theirs):2d}, {len(theirs_s)} | same classes in the same order: {'yes' if same else 'NO'} | "
          f"largest score difference {ds:.3f}, box difference {db:.3f}")
    for m in mine_s[:4]: print(f"      {labels[m.cls] if m.cls < len(labels) else m.cls} {m.score:.3f} box {np.round(m.box, 3).tolist()}")
    if "--draw" in sys.argv and theirs:
      out = HERE / "results" / "2026-11-28" / "images" / f"{pathlib.Path(picture).stem}_{model.name.split('_edgetpu')[0][:26]}.jpg"
      out.parent.mkdir(parents=True, exist_ok=True)
      cr.draw(picture, [d for d in mine if d.score >= 0.3], labels).save(out, quality=88)
  print(f"largest differences over these pictures, detections with a score >= 0.2: score {worst_score:.3f}, box {worst_box:.3f} (of the picture's size)")
