# A decoding guide for llm_reborn (docs\llm.md, "guided decoding"): what every candidate token has against it, given the text
# so far. This one forbids what a small model does when it drifts: a word right after itself ("the the"), and a sentence
# that repeats the one before it.
#   .venv\Scripts\python examples\chat.py --temperature 0.8 --guide examples\guide_basic.py "Once upon a time"
#   .venv\Scripts\python examples\web.py --guide examples\guide_basic.py
# A guide of your own can hold a vocabulary (only words that exist, or that begin like one), banned phrases, a grammar,
# facts to keep straight: anything a function of the text so far can see.
import re
import numpy as np

LETTERS = re.compile(r"[A-Za-z]+")
END = re.compile(r"(?<=[.!?])\s+")

def guide(lm):
  """the function TinyLM.generate / generate_batch take as `guide`: (candidate token ids, text so far) -> a penalty per candidate"""
  pieces = [v.decode("utf-8", errors="replace").replace("▁", " ") for v in lm.tok.vocab]   # the vocabulary as text
  propre = lambda s: s.strip().lower().strip(".!?")                                     # a sentence, without its end
  def penalties(candidates:list[int], text:str) -> np.ndarray:
    p = np.zeros(len(candidates))
    words = LETTERS.findall(text[-200:])
    prev = words[-1].lower() if words else ""                                            # the last word written
    sentences = [propre(s) for s in END.split(text[-2000:]) if s.strip()]
    for i, t in enumerate(candidates):
      piece = pieces[t]
      if prev and piece[:1] in (" ", "\n") and piece.strip().lower() == prev: p[i] = -np.inf   # the same word again
      if sentences and piece.strip() in (".", "!", "?") and len(sentences[-1].split()) >= 3 and sentences[-1] in sentences[:-1]:
        p[i] = -np.inf                                                          # a sentence already written
    return p
  return penalties

if __name__ == "__main__":
  # a look without the stick: the penalties after a given text
  import types
  vocab = [b"\xe2\x96\x81the", b"\xe2\x96\x81cat", b".", b"\xe2\x96\x81a"]
  g = guide(types.SimpleNamespace(tok=types.SimpleNamespace(vocab=vocab)))
  for text in ("The cat saw the", "The cat sat. The cat sat", "The cat sat on a"):
    print(f"after {text!r}:", {vocab[t].decode().replace("▁", " "): float(x) for t, x in zip(range(4), g(range(4), text))})
