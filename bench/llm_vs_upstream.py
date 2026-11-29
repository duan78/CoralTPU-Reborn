# strict comparison of the batch path with tinycoral: given tinycoral's own calibration ranges, TinyLM(path="fused") must give
# exactly the stories of tinycoral's examples/stories_batch.py on its own prompts, greedy decoding.
#   .venv\Scripts\python bench\llm_vs_upstream.py
# With the checkpoint's own calibration instead (what TinyLM does by default) the stories differ on a few of the prompts: two
# float runs of the calibration disagree at the sixth digit, a few weights round the other way, and greedy decoding turns
# at the first token that flips. tinycoral's script runs first, alone: the stick belongs to one process at a time.
import sys, os, json, time, pathlib, hashlib, subprocess, itertools
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import llm_reborn as lr

B, STEPS = 16, 50
NAMES = ["Lily", "Tom", "Ben", "Sue", "Max", "Mia", "Sam", "Anna", "Tim", "Lucy", "Jack", "Emma", "Leo", "Zoe", "Bob", "Kate"]
WHO = ["a little girl", "a little boy", "a small dog", "a big cat", "a happy bird", "a shy bunny", "a brave frog", "a kind bear"]

if __name__ == "__main__":
  ps = [f"Once upon a time, there was {w} named {n}." for w, n in itertools.islice(itertools.cycle(itertools.product(WHO, NAMES)), B)]
  env = dict(os.environ, DEV="CORAL", CC="clang", CORAL_CLOCK="max")
  r = subprocess.run([sys.executable, str(HERE / "tinycoral" / "examples" / "stories_batch.py"), "--batch", str(B), "--steps", str(STEPS), "--show", str(B)],
                     cwd=HERE / "tinycoral", env=env, capture_output=True, text=True, timeout=1800)
  if r.returncode != 0: print(r.stderr[-1500:]); sys.exit(1)
  theirs = [l.split(": ", 1)[1] for l in r.stdout.splitlines() if l.startswith("--- story ")]
  # the script just wrote (or found) its calibration: one file for the text, whoever the model
  cache = HERE / "tinycoral" / "models" / f"calib_{hashlib.sha1(lr.CALIB.encode()).hexdigest()[:12]}.json"
  ranges = {k: tuple(v) for k, v in json.loads(cache.read_text()).items()}
  if len(ranges) != 1 + 5 * 6: print(f"not TinyStories-15M's ranges in {cache.name}: {len(ranges)} entries"); sys.exit(1)
  lm = lr.TinyLM("tinystories15m", clock="max", path="fused", ranges=ranges, lean=False)   # tinygrad's steps, as tinycoral's
  st = time.perf_counter()
  mine = [(p + o).split("\n")[0].rstrip() for p, o in zip(ps, lm.generate_batch(ps, STEPS, temperature=0.0))]
  same = [m == t.rstrip() or m.startswith(t.rstrip()) for m, t in zip(mine, theirs)]   # the script counts its steps from the prompt's first token
  for i in [i for i, s in enumerate(same) if not s][:3]:
    k = len(os.path.commonprefix([mine[i], theirs[i].rstrip()]))
    print(f"  story {i} differs at character {k}:\n    mine:   {mine[i][max(0, k - 40):k + 50]}\n    theirs: {theirs[i][max(0, k - 40):k + 50]}")
  print(f"{'PASS' if len(theirs) == B and all(same) else 'FAIL'}  batch path with tinycoral's calibration: {sum(same)} of {len(theirs)} stories "
        f"begin exactly as tinycoral's stories_batch.py gives them ({time.perf_counter() - st:.1f} s)")
  sys.exit(0 if len(theirs) == B and all(same) else 1)
