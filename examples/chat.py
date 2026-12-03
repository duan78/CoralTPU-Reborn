# TinyStories on the Coral stick, in a terminal: type the beginning of a story, the model writes the rest, word by word.
#   .venv\Scripts\python examples\chat.py "Once upon a time, there was a dragon"     one story
#   .venv\Scripts\python examples\chat.py                                           then type beginnings, one a line
#     +        go on with the last story          /t 0.8   temperature (0: always the same story)
#     /s 120   the most tokens a story may have    /q       leave
# The model (llama2.c's TinyStories) writes children's stories in English: it continues a text, it does not answer questions.
# A model of yours (docs\llm.md): --model its checkpoint. The passages it is calibrated with are read next to it
# (model.calib.txt for model.bin) or given: --calib passages.txt. Another vocabulary: --tokenizer.
import argparse, pathlib, sys, time
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

def run(lm, prompt:str, steps:int, temperature:float, seed:int|None, guide=None) -> str:
  st = time.perf_counter()
  print(prompt, end="", flush=True)
  parts = []
  for piece in lm.stream(prompt, steps, temperature, seed, 0, guide):
    print(piece, end="", flush=True)
    parts.append(piece)
  text = "".join(parts)
  ended = lm.last.get("finished")
  ended = ended[0] if isinstance(ended, list) else ended
  ntoks = lm.last.get("tokens", 0)
  print(f"\n  [{ntoks} tokens in {time.perf_counter() - st:.2f} s: "
        f"{lm.last.get('tok_s', 0):.0f} tok/s, {lm.path} path" + (", the model ended the text" if ended else ", cut by the token limit") + "]\n", flush=True)
  return prompt + text

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="TinyStories on the Coral stick, in a terminal")
  ap.add_argument("prompt", nargs="*", help="the beginning of a story; none for a session")
  ap.add_argument("--model", default="tinystories15m", help="tinystories15m, tinystories260k, a French model of get_models.py --fr (tinystories-fr-11m), or a llama2.c checkpoint")
  ap.add_argument("--tokenizer", default=None, help="with a checkpoint of another vocabulary")
  ap.add_argument("--calib", type=pathlib.Path, default=None, help="a file with passages of what the model writes, a blank line between two: "
                   "what it is calibrated with (default: the file next to the checkpoint, model.calib.txt for model.bin)")
  ap.add_argument("--clock", default="max", choices=("high", "max"), help="250 or 500 MHz (default)")
  ap.add_argument("--path", default="auto", choices=("auto", "chip", "fused", "matmuls"))
  ap.add_argument("--steps", type=int, default=200, help="the most tokens a text may get after its beginning")
  ap.add_argument("--temperature", type=float, default=0.0, help="0: always the same story; try 0.8")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--guide", type=pathlib.Path, default=None, help="a Python file whose guide(lm) returns a decoding guide (docs\\llm.md); /g toggles it")
  a = ap.parse_args()
  for s in (sys.stdout, sys.stderr):
    if hasattr(s, "reconfigure"): s.reconfigure(encoding="utf-8", errors="replace")
  import llm_reborn as lr
  st = time.perf_counter()
  lm = lr.TinyLM(a.model, a.tokenizer, clock=a.clock, path=a.path, calib_text=a.calib)
  guide = lr.load_guide(a.guide, lm)
  print(f"# {lm.name}, {lm.path} path, {lm.clock} clock, ready in {time.perf_counter() - st:.1f} s; {lm.max_context} tokens of context at most"
        + ("; guided decoding, /g toggles it" if guide is not None else ""))
  temp, steps, last, on = a.temperature, a.steps, "", guide is not None
  if a.prompt:
    run(lm, " ".join(a.prompt).replace("\\n", "\n"), steps, temp, a.seed, guide if on else None)
    sys.exit(0)
  print("# type the beginning of a text, the model goes on with it (an empty line leaves), + goes on with the last one, /t TEMPERATURE, /s TOKENS")
  print("# \\n in a line makes a new line: a beginning on several lines")
  while True:
    try: line = input("> ").strip()
    except (EOFError, KeyboardInterrupt): break
    if not line or line == "/q": break
    if line.startswith("/t "):
      try:
        v = float(line[3:].replace(",", "."))
        if v < 0: raise ValueError
        temp = v; print(f"# temperature {temp}")
      except ValueError: print("# expected a non-negative number after /t")
      continue
    if line.startswith("/s "):
      try:
        v = int(line[3:])
        if v < 1: raise ValueError
        steps = v; print(f"# at most {steps} tokens")
      except ValueError: print("# expected a positive integer after /s")
      continue
    if line == "/g" and guide is not None: on = not on; print(f"# guided decoding {'on' if on else 'off'}"); continue
    line = line.replace("\\n", "\n")
    story = last if line == "+" else line
    if line == "+" and not story: print("# nothing to go on with"); continue
    room = lm.max_context - 1 - lm.count(story) - 1
    if room < 8: print(f"# the text fills the {lm.max_context} tokens of context: start another one"); continue
    last = run(lm, story, min(steps, room), temp, None if temp > 0 else a.seed, guide if on else None)
