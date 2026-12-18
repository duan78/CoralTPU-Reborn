# the language model paths of llm_reborn.py on the stick, and what they are worth.
#   .venv\Scripts\python bench\llm_check.py [model] [--no-upstream] [--no-batch]
# With the default model, what this project's object gives must be what tinycoral's own scripts give: the chip path the text
# of examples/stories_chip.py on the same prompt (greedy decoding is deterministic), the batch path the stories of
# examples/stories_batch.py. Those scripts run first, alone: the stick belongs to one process at a time.
import sys, time, pathlib, subprocess, os, itertools
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import llm_reborn as lr

PROMPT = "Once upon a time"
B, STEPS = 16, 50
ok = True
def check(name:str, good:bool, detail:str=""):
  global ok
  ok &= bool(good)
  print(f"{'PASS' if good else 'FAIL'}  {name}" + (f": {detail}" if detail else ""), flush=True)

def upstream(script:str, *args:str) -> str:
  """what a tinycoral example prints (its stdout), run alone on the stick"""
  env = dict(os.environ, DEV="CORAL", CC="clang", CORAL_CLOCK="max")
  r = subprocess.run([sys.executable, str(HERE / "tinycoral" / "examples" / script), *args], cwd=HERE / "tinycoral", env=env, capture_output=True, text=True, timeout=1800)
  if r.returncode != 0: print(r.stderr[-1500:], flush=True)
  return r.stdout

if __name__ == "__main__":
  argv = sys.argv[1:]
  nb = int(argv[argv.index("--batch") + 1]) if "--batch" in argv else 128      # the batch to time
  skip = {"--batch", str(nb)} if "--batch" in argv else set()
  clock = "max"
  if "--clock" in argv:
    clock = argv[argv.index("--clock") + 1]
    skip |= {"--clock", clock}
  args = [a for a in argv if not a.startswith("--") and a not in skip]
  model = args[0] if args else "tinystories15m"
  tok = args[1] if len(args) > 1 else None
  with_upstream = model.lower() in lr.KNOWN and model.lower() == "tinystories15m" and "--no-upstream" not in sys.argv
  theirs = {}
  if with_upstream:
    # tinycoral's own prompts (examples/stories_batch.py), not its module: importing it would load tinygrad before TinyLM does
    names = ["Lily", "Tom", "Ben", "Sue", "Max", "Mia", "Sam", "Anna", "Tim", "Lucy", "Jack", "Emma", "Leo", "Zoe", "Bob", "Kate"]
    who = ["a little girl", "a little boy", "a small dog", "a big cat", "a happy bird", "a shy bunny", "a brave frog", "a kind bear"]
    ps = [f"Once upon a time, there was {w} named {n}." for w, n in itertools.islice(itertools.cycle(itertools.product(who, names)), B)]
    out = upstream("stories_batch.py", "--batch", str(B), "--steps", str(STEPS), "--show", str(B))
    theirs["batch"] = [l.split(": ", 1)[1] for l in out.splitlines() if l.startswith("--- story ")]
    print(f"tinycoral's stories_batch.py: {len(theirs['batch'])} stories of {B}; {[l for l in out.splitlines() if 'ms per step' in l][:1]}", flush=True)
  st = time.perf_counter()
  lm = lr.TinyLM(model, tok, clock=clock)
  print(f"{lm.name}: {lm.cfg}; {lr.layer_bytes(lm.cfg, lm.w) / 1e6:.2f} MB of layer weights; path {lm.path}; ready in {time.perf_counter() - st:.1f} s", flush=True)

  if lm.chip is not None:
    first = lm.generate(PROMPT, 80)
    print(f"chip, greedy: {lm.last['tok_s']:.0f} tok/s over {lm.last['tokens']} tokens\n  {first[:300]}", flush=True)
    check("chip: two greedy runs give the same text", first == lm.generate(PROMPT, 80), f"{lm.last['tok_s']:.0f} tok/s the second time")
    a, b = lm.generate(PROMPT, 60, temperature=0.9, seed=3), lm.generate(PROMPT, 60, temperature=0.9, seed=3)
    c = lm.generate(PROMPT, 60, temperature=0.9, seed=4)
    check("chip: a seed gives the same sampled text, another seed another one", a == b and a != c,
          f"\n  seed 3: {a[:170]}\n  seed 4: {c[:170]}")
    ref = HERE / "results" / "2026-11-28" / "stories_chip.txt"
    if lm.name == "stories15M" and ref.exists():
      lines = ref.read_text(encoding="utf-8").splitlines()
      text = "\n".join(lines[lines.index(next(l for l in lines if l.startswith("--- all 6 layers"))) + 1:-1])
      check("chip: the text is what tinycoral's own stories_chip.py gave on this prompt", text.startswith(PROMPT + first.rstrip("\n")),
            f"{len(first)} characters against {len(text)}")
  else:
    text = lm.generate(PROMPT, 80)
    print(f"{lm.path}, greedy: {lm.last.get('tok_s', 0):.1f} tok/s\n  {text[:300]}", flush=True)
    check("one prompt: two greedy runs give the same text", text == lm.generate(PROMPT, 80))
    # no script of tinycoral for this shape: the reference is the float model on the PC, whose story this one must begin like
    if "--no-float" in sys.argv:
      print("INFO  float reference skipped (--no-float)")
    else:
      from tinygrad import nn, Tensor
      lr.use_stick("high")
      os.environ["DEV"] = "CPU"
      from tinygrad.helpers import DEV
      DEV.value = "CPU"
      fm, ptoks, seq, story = lr.build(lm.cfg, lm.w, nn.Linear, jit=False), lm.tok.encode(PROMPT), None, ""
      seq = list(ptoks)
      for pos in range(len(ptoks) + 80):
        nxt = int(fm(Tensor([[seq[pos]]]), pos, 0.0).item())
        if pos < len(ptoks) - 1: continue                 # still the prompt: seq already holds its next token
        if nxt == 1: break
        story += lm.tok.decode(seq[-1], nxt); seq.append(nxt)
      DEV.value = "CORAL"
      common = len(os.path.commonprefix([story, text]))
      print(f"  float model on the PC: {story[:300]}")
      check("matmuls: the story on the stick begins like the float model's on the PC", common >= 40, f"{common} identical characters at the start")

  if "--no-batch" not in sys.argv:
    who = ("little girl", "little boy", "small dog", "big cat", "happy bird", "shy bunny", "brave frog", "kind bear")
    names = ("Lily", "Tom", "Ben", "Sue", "Max", "Mia", "Sam", "Anna", "Tim", "Lucy", "Jack", "Emma", "Leo", "Zoe", "Bob", "Kate")
    ps2 = [f"Once upon a time, there was a {w} named {n}." for w, n in itertools.product(who, names)]
    ps2 = (ps2 * ((nb + len(ps2) - 1) // len(ps2)))[:nb]
    st, outs = time.perf_counter(), lm.generate_batch(ps2, 80, temperature=0.8, seed=0)
    print(f"batch of {len(ps2)}: {lm.last['tok_s']:.0f} tok/s together, {lm.last['step_ms']:.1f} ms per step ({time.perf_counter() - st:.1f} s incl. the build)\n  {ps2[0]}{outs[0][:200]}", flush=True)
    check("batch: every prompt got a non-empty continuation", all(o.strip() for o in outs), f"{min(map(len, outs))}..{max(map(len, outs))} characters")
    if theirs:
      # information, not a test: with the checkpoint's own calibration the stories differ on some prompts (two float runs of the
      # calibration disagree at the sixth digit, and greedy decoding turns at the first token that flips). The strict test,
      # with tinycoral's calibration, is bench/llm_vs_upstream.py
      mine = [(p + o).split("\n")[0].rstrip() for p, o in zip(ps, lm.generate_batch(ps, STEPS, temperature=0.0))]
      same = [m.startswith(t.rstrip()) for m, t in zip(mine, theirs["batch"])]
      print(f"INFO  batch path with its own calibration: {sum(same)} of {len(theirs['batch'])} stories begin as tinycoral's stories_batch.py gives them")
    if lm.chip is not None:
      again = lm.generate(PROMPT, 80)
      check("chip again after the batch (its weights were overwritten on the chip): the same text", again == first, f"{lm.last['tok_s']:.0f} tok/s")
  print("ALL PASS" if ok else "FAILURES", flush=True)
  sys.exit(0 if ok else 1)
