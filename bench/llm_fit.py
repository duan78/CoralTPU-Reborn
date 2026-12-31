# Tells whether a llama2.c checkpoint keeps all its layer weights on the Coral (7.4 MB) and whether
# tinycoral's placement accepts them. No stick needed: only reads the checkpoint and runs the placement planner.
#   python bench/llm_fit.py tinystories15m tinystories42m
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import llm_reborn as lr
from coral.codegen import attention as A, layer as LY

def main(names):
  for name in names:
    p = lr.model_path(name)
    cfg, w = lr.load_checkpoint(p)
    lb = lr.layer_bytes(cfg, w)
    fits = lb <= lr.ON_CHIP
    total = sum(v.size for v in {id(v): v for v in w.values()}.values())
    status = []
    for keep in (False, True):
      A.keep_kv(keep)
      try:
        LY.plan(cfg["n_layers"]); status.append(f"keep={keep}: ok")
      except ValueError as e:
        status.append(f"keep={keep}: refused ({e})")
    A.keep_kv(False)
    print(f"{p.name}: {cfg['n_layers']} layers, {lb:,} B of layer weights ({lb/1e6:.2f} MB), "
          f"{total:,} parameters in all | budget {lr.ON_CHIP:,} B: {'fits' if fits else 'too big'} | " + " ; ".join(status))

if __name__ == "__main__":
  if len(sys.argv) < 2: raise SystemExit("usage: python bench/llm_fit.py <checkpoint or known name> [...]")
  main(sys.argv[1:])
