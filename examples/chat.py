# TinyStories on the Coral stick, in a terminal: type the beginning of a story, the model writes the rest, word by word.
#   .venv\Scripts\python examples\chat.py "Once upon a time, there was a dragon"     one story
#   .venv\Scripts\python examples\chat.py                                           then type beginnings, one a line
#     +        go on with the last story          /t 0.8   temperature (0: always the same story)
#     /s 120   the most tokens a story may have    /q       leave
# The model (llama2.c's TinyStories) writes children's stories in English: it continues a text, it does not answer questions.
import argparse, pathlib, sys, time
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

def run(lm, prompt:str, steps:int, temperature:float, seed:int|None) -> str:
  st = time.perf_counter()
  print(prompt, end="", flush=True)
  text = ""
  for piece in lm.stream(prompt, steps, temperature, seed):
    print(piece, end="", flush=True)
    text += piece
  ended = lm.last.get("finished")
  ended = ended[0] if isinstance(ended, list) else ended
  print(f"\n  [{len(text and text) and lm.last.get('tokens', lm.last.get('steps', 0)) or 0} tokens in {time.perf_counter() - st:.2f} s: "
        f"{lm.last.get('tok_s', 0):.0f} tok/s, {lm.path} path" + (", the model ended the story" if ended else ", cut by the token limit") + "]\n", flush=True)
  return text

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="TinyStories on the Coral stick, in a terminal")
  ap.add_argument("prompt", nargs="*", help="the beginning of a story; none for a session")
  ap.add_argument("--model", default="tinystories15m", help="tinystories15m, tinystories260k, or a llama2.c checkpoint")
  ap.add_argument("--tokenizer", default=None, help="with a checkpoint of another vocabulary")
  ap.add_argument("--clock", default="max", choices=("high", "max"), help="250 or 500 MHz (default)")
  ap.add_argument("--path", default="auto", choices=("auto", "chip", "fused", "matmuls"))
  ap.add_argument("--steps", type=int, default=200, help="the most tokens a story may have after its beginning")
  ap.add_argument("--temperature", type=float, default=0.0, help="0: always the same story; try 0.8")
  ap.add_argument("--seed", type=int, default=0)
  a = ap.parse_args()
  for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8", errors="replace")
  import llm_reborn as lr
  st = time.perf_counter()
  lm = lr.TinyLM(a.model, a.tokenizer, clock=a.clock, path=a.path)
  print(f"# {lm.name}, {lm.path} path, {lm.clock} clock, ready in {time.perf_counter() - st:.1f} s; {lm.max_context} tokens of context at most")
  temp, steps, last = a.temperature, a.steps, ""
  if a.prompt:
    run(lm, " ".join(a.prompt), steps, temp, a.seed)
    sys.exit(0)
  print("# type the beginning of a story (an empty line leaves), + goes on with the last one, /t TEMPERATURE, /s TOKENS")
  while True:
    try: line = input("> ").strip()
    except (EOFError, KeyboardInterrupt): break
    if not line or line == "/q": break
    if line.startswith("/t "): temp = float(line[3:]); print(f"# temperature {temp}"); continue
    if line.startswith("/s "): steps = int(line[3:]); print(f"# at most {steps} tokens"); continue
    story = last if line == "+" else line
    if line == "+" and not story: print("# nothing to go on with"); continue
    room = lm.max_context - 1 - lm.count(story) - 1
    if room < 8: print(f"# the story fills the {lm.max_context} tokens of context: start another one"); continue
    last = run(lm, story, min(steps, room), temp, None if temp > 0 else a.seed)
