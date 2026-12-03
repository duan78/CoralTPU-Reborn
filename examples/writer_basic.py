# A page writer for the web page (examples\web.py --writer examples\writer_basic.py): the page's "Write a page" tab asks a writer
# for a whole page from one keyword. This one: a plan first (the titles of the page's parts), then every part at once in one batch,
# `variantes` proposals each, and the first complete proposal of a part is kept. No rule, no ranking: a starting point. A writer of
# your own can hold the rules of a production (lengths, a grammar checker, the likelihood of a float model): docs\llm.md, "Write a page".
# What the page calls: ecrire(lm, keyword, guide, dire, **options) -> a dict with at least `markdown` (the page); dire(text) tells
# the page what the writer is doing, live; the other keys go back to the page with the result. The writer borrows the page's model
# (lm is ready, and lm.generate_batch takes the stick's lock by itself: a request of the playground or of the api passes between two
# of its calls). The prompts come from the page's options, `plan` and `part` (formats of {keyword} and {title}): the defaults suit a
# model trained on pages laid out as "Title: ... Chapters: ..." — give your own for your own corpus.
import math, time

def ecrire(lm, keyword:str, guide=None, dire=print, plan:str = "Title: {keyword}\nChapters:\n", part:str = "Title: {keyword}\nChapter: {title}\n",
           parties:int = 4, variantes:int = 4, temperature:float = 0.7, **autres) -> dict:
  kw = keyword.strip(); debut = time.perf_counter(); journal = []
  parties = max(1, min(int(parties), 16))
  variantes = max(1, min(int(variantes), 32))
  temperature = float(temperature)
  if not math.isfinite(temperature) or temperature < 0.0: temperature = 0.7
  plan_tpl = str(plan)[:512]
  part_tpl = str(part)[:512]
  dire(f"a plan for {kw!r}")
  brut = lm.generate_batch([plan_tpl.replace("{keyword}", kw)], 120, temperature=temperature, seed=0, top_k=40, guide=guide)[0]
  titres = [l.strip("- ").strip() for l in brut.splitlines() if l.strip().startswith("-")][:parties]
  if not titres: titres = [f"Chapter {i + 1}" for i in range(parties)]
  dire(f"{len(titres)} parts: " + " | ".join(titres))
  dire(f"{len(titres)} parts x {variantes} proposals in one batch")
  outs = lm.generate_batch([part_tpl.replace("{keyword}", kw).replace("{title}", t) for t in titres for _ in range(variantes)],
                           200, temperature=temperature, seed=1, top_k=40, guide=guide)
  md = [f"# {kw}", ""]
  for i, t in enumerate(titres):
    gardes = [o.strip() for o in outs[i * variantes:(i + 1) * variantes] if o.strip()]
    journal.append(f"## {t}\n" + "\n---\n".join(gardes))
    md += [f"## {t}", "", gardes[0] if gardes else "", ""]
  dire(f"done in {time.perf_counter() - debut:.0f} s")
  return dict(markdown="\n".join(md), journal="\n\n".join(journal), keyword=kw, parts=titres)
