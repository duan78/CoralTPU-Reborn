# the page's server (examples/web.py) and, with --api-port, the OpenAI-compatible api it hosts: one process, started on
# free ports, asked as a client would. Without the stick (MOCKCORAL=1) the texts are the float model's, and only the shape
# of the answers is checked. --api-port PAGE API [BEGINNING]: a server already running (the page on PAGE, its api on API) is
# asked the same questions with that beginning (default: "Once upon a time" for a stories model, "Bonjour" for another), nothing
# is started.
#   .venv\Scripts\python bench\web_check.py                        (the stick)
#   MOCKCORAL=1 .venv\Scripts\python bench\web_check.py            (no stick)
#   .venv\Scripts\python bench\web_check.py --running 8463 8462    (a server of yours that is up)
import json, os, socket, subprocess, sys, tempfile, threading, time, pathlib, urllib.request, urllib.error
HERE = pathlib.Path(__file__).resolve().parent.parent
ok = True
def check(name:str, good:bool, detail:str=""):
  global ok
  ok &= bool(good)
  print(f"{'PASS' if good else 'FAIL'}  {name}" + (f": {detail}" if detail else ""), flush=True)

def free_port() -> int:
  s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def call(port:int, path:str, body:dict|None = None, timeout:int = 600):
  req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
  try:
    with urllib.request.urlopen(req, timeout=timeout) as r: return r.status, r.headers.get("Content-Type", ""), r.read()
  except urllib.error.HTTPError as e: return e.code, e.headers.get("Content-Type", ""), e.read()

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

def rows_of(ev:list[dict]) -> dict[int, str]:
  """the page's events: the text of every row"""
  rows: dict[int, str] = {}
  for e in ev:
    if e.get("type") == "piece": rows[e["row"]] = rows.get(e["row"], "") + e["text"]
  return rows

def page_done(ev:list[dict]) -> dict|None:
  """the page's last event of a stream: type done (with the generation's figures), or none when the stream broke"""
  return next((e for e in reversed(ev) if e.get("type") == "done"), None)

if __name__ == "__main__":
  args = sys.argv[1:]
  if args[:1] == ["--running"]:
    port, api, srv, log = int(args[1]), int(args[2]), None, None
  else:
    port, api = free_port(), free_port()
    presets = str(HERE / "examples" / "presets.json")
    cmd = [sys.executable, "-u", str(HERE / "examples" / "web.py"), "--port", str(port), "--api-port", str(api), "--id", "check-model",
           "--writer", str(HERE / "examples" / "writer_basic.py")]                    # the page gets its "Write a page" tab
    if pathlib.Path(presets).exists(): cmd += ["--presets", presets]
    log_path = pathlib.Path(tempfile.gettempdir()) / "coral_web_check.log"      # outside the tree: nothing to ignore
    log = log_path.open("w", encoding="utf-8")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "MOCKCORAL": "1"} if os.getenv("MOCKCORAL") else None)
    print(f"server started: the page on {port}, the api on {api}; log {log_path}", flush=True)
  try:
    st, health = time.perf_counter(), None
    while time.perf_counter() - st < 300:
      try:
        code, _, raw = call(port, "/health", timeout=5); health = json.loads(raw); break
      except Exception:
        if srv is not None and srv.poll() is not None: break
        time.sleep(0.5)
    check("the page's server answers /health", health is not None and health.get("status") in ("ok", ""), json.dumps({k: health.get(k) for k in ("model", "path", "api_port")}) if health else "no answer")
    if health is None: sys.exit(1)
    check("/health says which port serves the api", health.get("api_port") == api, str(health.get("api_port")))
    check("/health says whether there is a page writer", health.get("writer") is True if srv is not None else isinstance(health.get("writer"), bool), str(health.get("writer")))
    code, ctype, raw = call(port, "/")
    check("the page is served", code == 200 and ctype.startswith("text/html") and b"<html" in raw.lower(), f"{len(raw)} bytes, {ctype}")

    # --- the api, from the page's process
    st, api_health = time.perf_counter(), None
    while time.perf_counter() - st < 60:
      try:
        code, _, raw = call(api, "/health", timeout=5); api_health = json.loads(raw); break
      except Exception: time.sleep(0.3)
    check("the api answers /health on its port", api_health is not None and api_health.get("status") in ("ok", ""), json.dumps({k: api_health.get(k) for k in ("status", "model", "path")}) if api_health else "no answer")
    if api_health is None: sys.exit(1)
    model = api_health["model"]
    code, _, raw = call(api, "/v1/models"); m = json.loads(raw)
    check("/v1/models names the model", code == 200 and [d["id"] for d in m.get("data", [])] == [model], raw[:120].decode("utf-8", "replace"))
    debut = args[3] if args[:1] == ["--running"] and len(args) > 3 else "Once upon a time" if ("stories" in model or model == "check-model") else "Bonjour"   # any beginning does: the shape of the answers is what is checked
    code, _, raw = call(api, "/v1/completions", dict(prompt=debut, max_tokens=8, temperature=0)); r = json.loads(raw)
    check("/v1/completions answers a text and its usage", code == 200 and r["usage"]["completion_tokens"] == 8, f"{r['choices'][0]['text'][:60]!r}, usage {r.get('usage')}")
    ev = events(api, "/v1/chat/completions", dict(messages=[dict(role="user", content=debut)], max_tokens=6, temperature=0, stream=True))
    txt = "".join(c["delta"].get("content", "") for e in ev if e.get("object") == "chat.completion.chunk" for c in e.get("choices", []))
    check("a streamed chat answer ends with [DONE]", ev[-1].get("done") is True, f"{len(ev) - 1} events, {txt[:40]!r}")
    code, _, raw = call(port, "/v1/models")
    check("the page's port does not serve the api's routes", code == 404)

    # --- the page's own stream, and the two at once
    ev = events(port, "/generate", dict(prompt=debut, max_tokens=10, temperature=0))
    check("the page streams a text, then says done", page_done(ev) is not None and sorted(rows_of(ev)) == [0], f"{len(ev)} events, {rows_of(ev).get(0, '')[:40]!r}")
    ev = events(port, "/generate", dict(prompt=debut, max_tokens=12, temperature=0.8, seed=3, n=3))
    check("variants: three rows in one stream", page_done(ev) is not None and sorted(rows_of(ev)) == [0, 1, 2], f"{len(ev)} events")
    outs: dict = {}
    def page():
      try:
        ev = events(port, "/generate", dict(prompt=debut, max_tokens=15, temperature=0.9, seed=1))
        outs["page"] = "done" if page_done(ev) is not None else "no done"
      except Exception as e: outs["page"] = repr(e)
    def api_call():
      try:
        code, _, raw = call(api, "/v1/completions", dict(prompt=debut, max_tokens=15, temperature=0.9, seed=2))
        outs["api"] = json.loads(raw)["usage"]["completion_tokens"] if code == 200 else code
      except Exception as e: outs["api"] = repr(e)
    th = [threading.Thread(target=page), threading.Thread(target=api_call)]
    st = time.perf_counter()
    for t in th: t.start()
    for t in th: t.join(600)
    check("the page and the api at once: both answered (one generation at a time)", outs.get("page") == "done" and outs.get("api") == 15, f"{outs} in {(time.perf_counter() - st) * 1e3:.0f} ms")
    (code, _, raw) = call(api, "/v1/nothing", {})
    check("an unknown api route answers 404", code == 404)
    (code, _, raw) = call(port, "/generate", dict(prompt="   ", max_tokens=5))
    check("an empty prompt is refused with 400", code == 400)
    # --- the page writer (only when this script started the server with the basic one; a server of yours is asked nothing that takes the stick)
    avec_redacteur = srv is not None or bool(health.get("writer"))          # a server of yours may have one too: asked nothing but its refusals
    (code, _, raw) = call(port, "/page", {})
    check("a page without a keyword is refused with 400" if avec_redacteur else "/page without a writer answers 404", code == (400 if avec_redacteur else 404), raw[:80].decode("utf-8", "replace"))
    if srv is not None:
      ev = events(port, "/page", dict(keyword="a little dog", variantes=2))
      fin = page_done(ev)
      check("the page writer streams its steps, then the page", fin is not None and any(e.get("type") == "etape" for e in ev) and "# a little dog" in str(fin.get("markdown", "")),
            f"{len(ev)} events, {str(fin.get('markdown', ''))[:70]!r}")
    # --- the chat tab (the default form: the messages' contents)
    (code, _, raw) = call(port, "/chat", dict(messages=[]))
    check("a chat without messages is refused with 400", code == 400, "no messages" in raw.decode("utf-8", "replace"))
    ev = events(port, "/chat", dict(messages=[dict(role="user", content=debut)], max_tokens=10, temperature=0))
    fin = page_done(ev)
    check("the chat streams an answer, then says done", fin is not None and isinstance(fin.get("answer"), str) and fin.get("answer") == rows_of(ev).get(0, "") and fin.get("stop_reason") in ("stop", "end", "length"),
          f"{len(ev)} events, {str(fin.get('answer', ''))[:50]!r}, {fin.get('stop_reason') if fin else None}")
    ev = events(port, "/chat", dict(messages=[dict(role="user", content=debut)], max_tokens=8, temperature=0, stop=["e"]))
    fin = page_done(ev)
    check("the chat stops at a stop string", fin is not None and fin.get("stop_reason") == "stop" and len(fin.get("answer", "")) >= 1 and "e" not in fin.get("answer", ""), str(fin.get("answer"))[:40] if fin else "no done")
    (code, _, raw) = call(port, "/chat", dict(messages=[dict(role="user", content=debut), dict(role="assistant", content="...")], max_tokens=5))
    check("a chat whose last message is the model's is refused with 400", code == 400, raw[:80].decode("utf-8", "replace"))
    print("ALL PASS" if ok else "FAILURES", flush=True)
  finally:
    if srv is not None:
      srv.terminate()
      try: srv.wait(20)
      except Exception: srv.kill()
      log.close()
  sys.exit(0 if ok else 1)
