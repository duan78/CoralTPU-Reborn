# The language model on the stick in a web page: a prompt, a few settings, the text as it comes.
#   .venv\Scripts\python examples\web.py [--model M] [--port 8463] [--presets presets.json] [--guide my_guide.py]
# Then open http://127.0.0.1:8463 in a browser. The page talks to this server only, on the loopback.
# One generation at a time: the stick is one device, a request waits for the one before. "Variants" asks
# for several continuations of the same prompt, generated together (the first request for a new number
# compiles its kernels, a few seconds). --presets gives buttons that fill the prompt box: a JSON list of
# {"name", "prompt"}, where a | in the prompt marks where the cursor goes. --guide loads a decoding guide
# (docs\llm.md, "guided decoding"): a Python file whose guide(lm) returns it; the page then has a "Guided" box.
# The server follows the stick: on Windows every /health asks Windows whether a Coral is there (no device is opened).
# Unplugged, the page says so and /generate answers 503; plugged in again, the stick boots by itself within a minute when
# the boot tasks are installed (tools\install_boot_task.cmd), and the server then starts again on it: its handles died with
# the unplug, a new model would meet the old one's lock, so the whole program goes again, the way it was started.
import argparse, json, os, pathlib, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

LM, PRESETS, START, LOG, GUIDE = None, [], time.time(), threading.Lock(), None
LOST = threading.Event()            # the stick was seen away, or failed: it is waited for, and followed when it is back

def stick_state() -> str:
  '''"ok": a Coral is there, running its firmware; "bootloader": one waits to be booted; "away"; "": nowhere to look
  (not Windows, or MOCKCORAL). No device is opened: the question goes to Windows only'''
  if sys.platform != "win32" or os.getenv("MOCKCORAL"): return ""
  from coral import usbwin as W
  from coral.dfu import APP_VID, APP_PID, DFU_VID, DFU_PID
  return "ok" if W.find(APP_VID, APP_PID) else "bootloader" if W.instances(DFU_VID, DFU_PID) else "away"

def follow():
  '''the stick was unplugged and is back: this program starts again on it, the way it was started'''
  print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} the stick is back: the server starts again on it", flush=True)
  for f in (sys.stdout, sys.stderr): f.flush()
  os.execv(sys.executable, [sys.executable, *sys.argv])

def generate(prompt:str, max_tokens:int, temperature:float, seed:int|None, top_k:int, n:int, guide=None):
  """yields (row, text piece) at every step, '' for a row that is still reading its prompt or has finished.
  The caller holds LM.lock until the generator is over (LM.stream takes that lock itself)"""
  if n == 1: yield from ((0, piece) for piece in LM._chip_stream(prompt, max_tokens, temperature, seed, top_k, guide))
  else: yield from LM._batch_stream([prompt] * n, max_tokens, temperature, seed, top_k, guide)

class Handler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"            # keep-alive: the browser holds one connection for a whole stream
  server_version = "coral-reborn/1.0"

  def log_message(self, fmt, *args):
    with LOG: print(f"{self.log_date_time_string()} {self.address_string()} {fmt % args}", flush=True)

  def send(self, code:int, body, ctype:str="application/json"):
    data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", ctype)
    self.send_header("Content-Length", str(len(data)))
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(data)

  def do_GET(self):
    path = self.path.split("?")[0]
    if path in ("/", "/index.html"):
      return self.send(200, (HERE / "examples" / "web.html").read_bytes(), "text/html; charset=utf-8")
    if path == "/health":
      state = stick_state()
      if state not in ("ok", ""): LOST.set()                      # unplugged, or just plugged in and waiting for its boot
      body = dict(status="ok" if state in ("ok", "") else state, stick=state, model=LM.name, device="Coral Edge TPU", path=LM.path,
                  clock=LM.clock, context=LM.max_context, checkpoint=str(LM.path_file), busy=LM.lock.locked(),
                  presets=[p.get("name", "") for p in PRESETS], guide=bool(GUIDE), uptime_s=round(time.time() - START, 1))
      if state == "ok" and LOST.is_set():                         # back since: said first, then the server goes again on it
        body["status"] = "back"; self.send(200, body); self.wfile.flush(); return follow()
      return self.send(200, body)
    if path == "/presets":
      return self.send(200, PRESETS)
    self.send(404, dict(error=dict(message=f"no {path} here", type="invalid_request_error")))

  def do_POST(self):
    try: self.post()
    except (BrokenPipeError, ConnectionResetError): pass           # the page is gone, or asked to stop
    except Exception as e:                                         # a bug of this server: say so, keep serving
      import traceback; traceback.print_exc()
      try: self.send(500, dict(error=dict(message=f"server error: {e!r}", type="server_error")))
      except OSError: pass

  def post(self):
    if self.path.split("?")[0] != "/generate": return self.send(404, dict(error=dict(message="no such route", type="invalid_request_error")))
    try:
      body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
      prompt = str(body.get("prompt", ""))
      if not prompt.strip(): return self.send(400, dict(error=dict(message="nothing to continue", type="invalid_request_error")))
      n = max(1, min(int(body.get("n", 1)), 64))
      temperature, top_k, seed = float(body.get("temperature", 0.0)), int(body.get("top_k", 0)), body.get("seed")
      max_tokens = max(1, min(int(body.get("max_tokens", 200)), LM.max_context - 2 - LM.count(prompt)))
      guide = GUIDE if (GUIDE is not None and body.get("guide", True)) else None     # a loaded guide is used unless the page says no
    except (ValueError, KeyError, TypeError) as e:
      return self.send(400, dict(error=dict(message=f"bad request: {e!r}", type="invalid_request_error")))
    state = stick_state()
    if state not in ("ok", ""):
      LOST.set()
      return self.send(503, dict(error=dict(message="the stick is away: plug it in again, this server follows it" if state == "away" else
                                            "the stick is in its bootloader: it boots by itself within a minute (tools\\install_boot_task.cmd)", type="server_error")))
    if LOST.is_set():                                              # back since: said first, then the server goes again on it
      self.send(503, dict(error=dict(message="the stick came back: the server starts again on it, ask again in ten seconds", type="server_error")))
      self.wfile.flush()
      return follow()
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.send_header("Cache-Control", "no-cache")
    self.send_header("Connection", "close")
    self.end_headers()
    self.close_connection = True
    def event(obj):                                                # server-sent events, as the page expects them
      self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")); self.wfile.flush()
    try:
      with LM.lock:
        debut = time.perf_counter()
        gen = generate(prompt, max_tokens, temperature, seed, top_k, n, guide)
        try:
          for row, piece in gen:
            if piece: event(dict(type="piece", row=row, text=piece))
        finally: gen.close()                                   # the page gone in the middle: the lock is given back
        last = dict(LM.last)
      event(dict(type="done", wall_s=round(time.perf_counter() - debut, 3), guided=guide is not None, **last))
    except (BrokenPipeError, ConnectionResetError):
      return                                                      # the page went away or asked to stop: the stick is free again
    except RuntimeError as e:                                      # the stick stopped answering: say so, keep serving, follow it
      LOST.set()
      try: event(dict(type="error", message=f"the stick failed: {e}"))
      except OSError: pass

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="The language model on the stick in a web page")
  ap.add_argument("--port", type=int, default=8463)
  ap.add_argument("--model", default="tinystories15m", help="tinystories15m, or a llama2.c checkpoint")
  ap.add_argument("--tokenizer", default=None)
  ap.add_argument("--calib", type=pathlib.Path, default=None, help="a file with passages of what the model writes (default: next to the checkpoint)")
  ap.add_argument("--presets", type=pathlib.Path, default=None, help="a JSON list of {name, prompt}: buttons that fill the prompt box")
  ap.add_argument("--guide", type=pathlib.Path, default=None, help="a Python file whose guide(lm) returns a decoding guide (docs\\llm.md)")
  a = ap.parse_args()
  for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8", errors="replace")
  import llm_reborn as lr
  st = time.perf_counter()
  LM = lr.TinyLM(a.model, a.tokenizer, clock="max", calib_text=a.calib)
  if a.presets: PRESETS = json.loads(a.presets.read_text(encoding="utf-8-sig"))
  GUIDE = lr.load_guide(a.guide, LM)
  LM.generate(LM.calib_text.split("|")[0][:60], 4)                 # in the model's language: the first call prepares things
  print(f"{LM.name} on the stick ({LM.path} path, {LM.clock} clock), ready in {time.perf_counter() - st:.1f} s, "
        f"{len(PRESETS)} prompt presets{' , a decoding guide' if GUIDE is not None else ''}: http://127.0.0.1:{a.port}", flush=True)
  ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
