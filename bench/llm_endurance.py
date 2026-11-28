# the language model on the stick, for minutes on end: stories one after the other on the chip, then in batches. Words per
# second window by window (a falling curve would be heat), the stories that came out, and whether anything failed.
#   .venv\Scripts\python bench\llm_endurance.py [seconds on the chip] [seconds in batches of 128] [model]
import sys, time, pathlib, numpy as np
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import llm_reborn as lr

WHO = ("little girl", "little boy", "small dog", "big cat", "happy bird", "shy bunny", "brave frog", "kind bear", "tiny boat", "old wizard")
NAMES = ("Lily", "Tom", "Ben", "Sue", "Max", "Mia", "Sam", "Anna", "Tim", "Lucy", "Jack", "Emma", "Leo", "Zoe", "Bob", "Kate")
def prompt(i:int) -> str: return f"Once upon a time, there was a {WHO[i % len(WHO)]} named {NAMES[(i // len(WHO)) % len(NAMES)]}."
KNOWN = ", there was a little girl named Lily. She loved to play outside and pick flowers. One day, she saw a big, red strawberry"

if __name__ == "__main__":
  args = [a for a in sys.argv[1:] if not a.startswith("--")]
  t_chip, t_batch = float(args[0]) if len(args) > 0 else 120.0, float(args[1]) if len(args) > 1 else 60.0
  lm = lr.TinyLM(args[2] if len(args) > 2 else "tinystories15m", clock="max")
  ok, texts = True, []
  print(f"{lm.name}, {lm.clock} clock: stories until {t_chip:.0f} s have gone by, then batches of 128 until {t_batch:.0f} s more", flush=True)
  if lm.chip is not None:
    st, t0, n, i, rates, lens = time.perf_counter(), time.perf_counter(), 0, 0, [], []
    while time.perf_counter() - st < t_chip:
      i += 1
      texts.append(lm.generate(prompt(i), 220, temperature=0.8, seed=i))
      n += lm.last["tokens"]; lens.append(lm.last["tokens"])
      if time.perf_counter() - t0 >= 20:
        rates.append(n / (time.perf_counter() - t0)); n, t0 = 0, time.perf_counter()
        print(f"  {time.perf_counter() - st:4.0f} s: {rates[-1]:5.0f} tok/s over the last window", flush=True)
    total = time.perf_counter() - st
    ok &= min(lens) >= 20 and all(t.strip() for t in texts)
    print(f"chip: {i} stories in {total:.0f} s, {sum(lens)} words: {sum(lens) / total:.0f} tok/s on average over stories of up to 220 words; "
          f"per 20 s window {min(rates):.0f}..{max(rates):.0f}, first {rates[0]:.0f}, last {rates[-1]:.0f}; every story has text: {all(t.strip() for t in texts)}")
    print(f"  first: {texts[0][:150]}\n  last:  {texts[-1][:150]}")
  st, rounds, words = time.perf_counter(), 0, 0
  ps = [prompt(i + 1000) for i in range(128)]
  outs = []
  while time.perf_counter() - st < t_batch or rounds < 1:
    outs = lm.generate_batch(ps, 120, temperature=0.8, seed=rounds)
    rounds += 1; words += 128 * lm.last["steps"]
    print(f"  batch {rounds}: {lm.last['tok_s']:.0f} tok/s together, {lm.last['step_ms']:.0f} ms per step, every row has text: {all(o.strip() for o in outs)}", flush=True)
  ok &= all(o.strip() for o in outs)
  print(f"batches: {rounds} rounds of 128 stories, {words} words in {time.perf_counter() - st:.0f} s")
  if lm.chip is not None:                      # after all that: the story of the checks, unchanged
    again = lm.generate("Once upon a time", 40)
    ok &= again.startswith(KNOWN)
    print(f"after the run, the chip gives the usual story again: {again.startswith(KNOWN)}")
  print("ALL PASS" if ok else "FAILURES", flush=True)
  sys.exit(0 if ok else 1)
