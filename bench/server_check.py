# the OpenAI-compatible server of examples/llm_server.py on the stick: started on a free port, asked as a client would.
#   .venv\Scripts\python bench\server_check.py
# The server is another process: it holds the stick, this one only talks to it over http.
import json, socket, subprocess, sys, time, pathlib, urllib.request, urllib.error
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent.parent
ok = True
def check(name:str, good:bool, detail:str=""):
  global ok
  ok &= bool(good)
  print(f"{'PASS' if good else 'FAIL'}  {name}" + (f": {detail}" if detail else ""), flush=True)

def call(port:int, path:str, body:dict|None=None, timeout:int=600):
  req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
  try:
    with urllib.request.urlopen(req, timeout=timeout) as r: return r.status, json.loads(r.read())
  except urllib.error.HTTPError as e: return e.code, json.loads(e.read())

def events(port:int, path:str, body:dict) -> list[dict]:
  """the server-sent events of a streamed answer, as objects, up to [DONE]"""
  req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
  out, done = [], False
  with urllib.request.urlopen(req, timeout=600) as r:
    assert r.headers.get("Content-Type", "").startswith("text/event-stream"), r.headers.get("Content-Type")
    for line in r:
      line = line.decode("utf-8").strip()
      if line == "data: [DONE]": done = True; break
      if line.startswith("data: "): out.append(json.loads(line[6:]))
  return out + [dict(done=done)]

GREEDY = dict(prompt="Once upon a time", max_tokens=40, temperature=0)
KNOWN = ", there was a little girl named Lily. She loved to play outside and pick flowers. One day, she saw a big, red strawberry in the garden."   # the chip, and tinycoral

if __name__ == "__main__":
  s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
  log = (HERE / "results" / "2026-11-28" / "llm" / "serveur.log").open("w", encoding="utf-8")
  srv = subprocess.Popen([sys.executable, "-u", str(HERE / "examples" / "llm_server.py"), "--port", str(port), "--warm", "4"], stdout=log, stderr=subprocess.STDOUT)
  try:
    st, health = time.perf_counter(), None
    while time.perf_counter() - st < 300:
      try:
        _, health = call(port, "/health", timeout=5); break
      except Exception:
        if srv.poll() is not None: break
        time.sleep(0.5)
    check("the server answers /health", health is not None and health.get("status") == "ok", json.dumps({k: health.get(k) for k in ("model", "path", "clock", "context")}) if health else f"exit {srv.poll()}: see results/2026-11-28/llm/serveur.log")
    if health is None: sys.exit(1)
    model = health["model"]
    _, m = call(port, "/v1/models")
    check("/v1/models names the model", m.get("object") == "list" and [d["id"] for d in m["data"]] == [model], model)

    st = time.perf_counter(); (code, r) = call(port, "/v1/completions", GREEDY)
    ms = (time.perf_counter() - st) * 1e3
    text = r["choices"][0]["text"]
    check("/v1/completions, greedy: the text tinycoral gives on this prompt", code == 200 and text.startswith(KNOWN), f"{ms:.0f} ms, usage {r.get('usage')}, finish {r['choices'][0]['finish_reason']}")
    check("completions: the answer counts prompt and completion tokens", r["usage"]["completion_tokens"] == 40 and r["usage"]["total_tokens"] == r["usage"]["prompt_tokens"] + 40)
    (code, r) = call(port, "/v1/completions", dict(GREEDY, max_tokens=12, echo=True))
    check("completions with echo: the prompt comes first", code == 200 and r["choices"][0]["text"].startswith("Once upon a time" + KNOWN[:20]))
    (code, r) = call(port, "/v1/completions", dict(GREEDY, max_tokens=1000))
    check("completions: max_tokens is capped by the context", code == 200 and r["choices"][0]["finish_reason"] in ("stop", "length"))

    ps = ["Once upon a time, there was a little girl named Lily.", "Once upon a time, there was a small dog named Max.", "Once upon a time, there was a big cat named Sue."]
    st = time.perf_counter(); (code, r) = call(port, "/v1/completions", dict(prompt=ps, max_tokens=60, temperature=0.0))
    check("completions with three prompts: three stories, generated together", code == 200 and len(r["choices"]) == 3 and all(c["text"].strip() for c in r["choices"]) and [c["index"] for c in r["choices"]] == [0, 1, 2],
          f"{(time.perf_counter() - st) * 1e3:.0f} ms; usage {r['usage']}")

    (code, r) = call(port, "/v1/chat/completions", dict(messages=[dict(role="system", content="You write stories for children."), dict(role="user", content="Once upon a time")], max_tokens=30, temperature=0))
    msg = r["choices"][0]["message"]
    check("/v1/chat/completions: an assistant message", code == 200 and msg.get("role") == "assistant" and msg["content"].startswith(KNOWN[:30]) and r["object"] == "chat.completion",
          f"{msg.get('content', '')[:90]!r}")
    (code, r) = call(port, "/v1/chat/completions", dict(messages=[dict(role="user", content="Once upon a time")], max_tokens=0))
    check("chat: a missing content is refused, or answered with at least one token", code == 400 or (code == 200 and r["usage"]["completion_tokens"] >= 1), str(code))

    ev = events(port, "/v1/completions", dict(GREEDY, stream=True, stream_options=dict(include_usage=True)))
    text = "".join(c.get("text", "") for e in ev if e.get("object") in ("text_completion", "text_completion.chunk") for c in e.get("choices", []))
    ends = [c["finish_reason"] for e in ev for c in e.get("choices", []) if c.get("finish_reason")]
    usage = [e["usage"] for e in ev if e.get("usage")]
    check("streamed completions: the same text, in chunks, then [DONE]", ev[-1]["done"] and text.startswith(KNOWN) and ends[-1] in ("stop", "length") and usage[-1]["completion_tokens"] == 40,
          f"{len(ev) - 1} events, first text {text[:40]!r}, finish {ends[-1]}, usage {usage[-1] if usage else None}")
    ev = events(port, "/v1/chat/completions", dict(messages=[dict(role="user", content="Once upon a time")], max_tokens=25, temperature=0, stream=True))
    text = "".join(c["delta"].get("content", "") for e in ev if e.get("object") == "chat.completion.chunk" for c in e.get("choices", []))
    first = ev[0]["choices"][0]["delta"]
    check("streamed chat: a role first, then the text, then [DONE]", ev[-1]["done"] and first.get("role") == "assistant" and text.startswith(KNOWN[:25]), f"{len(ev) - 1} events, text {text[:40]!r}")

    (code, r) = call(port, "/v1/completions", dict(prompt="Once upon a time", max_tokens=30, temperature=1.2, seed=7))
    a = r["choices"][0]["text"]
    (code2, r2) = call(port, "/v1/completions", dict(prompt="Once upon a time", max_tokens=30, temperature=1.2, seed=7))
    (code3, r3) = call(port, "/v1/completions", dict(prompt="Once upon a time", max_tokens=30, temperature=1.2, seed=8))
    check("sampling: a seed gives the same story, another seed another one", code == code2 == code3 == 200 and a == r2["choices"][0]["text"] and a != r3["choices"][0]["text"],
          f"seed 7: {a[:80]!r}\n      seed 8: {r3['choices'][0]['text'][:80]!r}")

    try:
      from openai import OpenAI                       # the official client, when it is installed: what most tools use
    except ImportError:
      print("INFO  the openai package is not installed: the official client not tried (pip install openai)")
    else:
      client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="none")
      ids = [m.id for m in client.models.list().data]
      check("openai client: models.list()", ids == [model], str(ids))
      c = client.completions.create(model=model, prompt="Once upon a time", max_tokens=30, temperature=0)
      check("openai client: completions.create()", c.choices[0].text.startswith(KNOWN[:40]) and c.usage.completion_tokens == 30 and c.choices[0].finish_reason in ("stop", "length"),
            f"{c.choices[0].text[:60]!r}, usage {c.usage.prompt_tokens}+{c.usage.completion_tokens}")
      m = client.chat.completions.create(model=model, messages=[dict(role="user", content="Once upon a time")], max_tokens=20, temperature=0)
      check("openai client: chat.completions.create()", m.choices[0].message.role == "assistant" and m.choices[0].message.content.startswith(KNOWN[:20]), repr(m.choices[0].message.content[:60]))
      text = "".join(p.choices[0].delta.content or "" for p in client.chat.completions.create(model=model, messages=[dict(role="user", content="Once upon a time")], max_tokens=20, temperature=0, stream=True) if p.choices)
      check("openai client: chat.completions.create(stream=True)", text.startswith(KNOWN[:20]), repr(text[:60]))
      c = client.completions.create(model=model, prompt=["Once upon a time", "One day, a small cat"], max_tokens=15, temperature=0)
      check("openai client: completions.create() with two prompts", len(c.choices) == 2 and all(x.text.strip() for x in c.choices), f"usage {c.usage.total_tokens} tokens")

    import threading
    outs, errs = [None] * 4, []
    def one(i:int):
      try: outs[i] = call(port, "/v1/completions", dict(prompt=f"Once upon a time, story number {i}:", max_tokens=25, temperature=0.9, seed=i))[1]["choices"][0]["text"]
      except Exception as e: errs.append(repr(e))
    th = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    st = time.perf_counter()
    for t in th: t.start()
    for t in th: t.join(600)
    check("four requests at once: all answered, one generation at a time", not errs and all(o and o.strip() for o in outs) and all(outs[i] != outs[j] for i in range(4) for j in range(i + 1, 4)),
          f"{(time.perf_counter() - st) * 1e3:.0f} ms together" + (f", errors {errs[:2]}" if errs else ""))
    (code, r) = call(port, "/v1/completions", dict(prompt="", max_tokens=5))
    check("an empty prompt is refused with 400", code == 400, r.get("error", {}).get("message", ""))
    (code, r) = call(port, "/v1/nothing", {})
    check("an unknown route answers 404", code == 404)
    (code, r) = call(port, "/v1/completions", dict(GREEDY, max_tokens=20))
    check("still the same story after everything", code == 200 and r["choices"][0]["text"].startswith(KNOWN[:20]))
    print("ALL PASS" if ok else "FAILURES", flush=True)
  finally:
    srv.terminate()
    try: srv.wait(20)
    except Exception: srv.kill()
    log.close()
  sys.exit(0 if ok else 1)
