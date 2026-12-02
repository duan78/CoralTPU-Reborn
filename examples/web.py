# The language model on the stick in a web page: a prompt, a few settings, the text as it comes.
#   .venv\Scripts\python examples\web.py [--model M] [--port 8463] [--presets presets.json] [--guide my_guide.py] [--writer my_writer.py]
# Then open http://127.0.0.1:8463 in a browser. The page talks to this server only, on the loopback.
# One generation at a time: the stick is one device, a request waits for the one before. "Variants" asks
# for several continuations of the same prompt, generated together (the first request for a new number
# compiles its kernels, a few seconds). --presets gives buttons that fill the prompt box: a JSON list of
# {"name", "prompt"}, where a | in the prompt marks where the cursor goes. --guide loads a decoding guide
# (docs\llm.md, "guided decoding"): a Python file whose guide(lm) returns it; the page then has a "Guided" box.
# --writer adds a second tab, "Write a page": a Python file whose ecrire(lm, keyword, guide, dire, **options) writes a whole page from a
# keyword and returns a dict with at least `markdown` (the other keys go back with it); dire(text) tells the page what the writer is doing,
# live. The writer borrows the page's model: it takes the stick's lock by itself at each call (lm.generate_batch does), so a request of
# the playground or of the api passes between two of its calls; one page at a time. examples\writer_basic.py is a starting point.
# --chat gives the page's "Chat" tab its prompt: a Python file whose prompt(messages, **options) turns the conversation into the text the
# model continues (its STOP lists the strings that end an answer, DEFAULTS the page's first settings); without a file the messages'
# contents, separated by blank lines, as the api does. A small model is not a conversational one: with the right form (a question and its
# answer, in the shape its corpus taught) it answers a few turns inside its 256 tokens of context.
# The server follows the stick (examples\stick_follow.py): on Windows every /health asks Windows whether a Coral is there (no
# device is opened). Unplugged, the page says so and /generate answers 503; plugged in again, the stick boots by itself within
# a minute when the boot tasks are installed (tools\install_boot_task.cmd), and the server then starts again on it.
# --api-port also serves, from this same process, the OpenAI-compatible api of examples\llm_server.py: one model, one stick, one
# generation at a time over the page and the api (a request of one waits for the other's).
import argparse, json, pathlib, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

LM, PRESETS, START, LOG, GUIDE, API_PORT, WRITER, CHAT = None, [], time.time(), threading.Lock(), None, None, None, None
PAGE_LOCK = threading.Lock()                  # one page at a time
from stick_follow import Stick
STICK = Stick()

MAX_BODY = 1 << 20

def read_json(handler:BaseHTTPRequestHandler) -> dict:
  n = int(handler.headers.get("Content-Length", 0))
  if n < 0 or n > MAX_BODY: raise ValueError(f"invalid Content-Length: {n}")
  data = handler.rfile.read(n) if n else b"{}"
  body = json.loads(data or b"{}")
  if not isinstance(body, dict): raise ValueError("JSON object expected")
  return body

def generate(prompt:str, max_tokens:int, temperature:float, seed:int|None, top_k:int, n:int, guide=None):
  """yields (row, text piece) at every step, '' for a row that is still reading its prompt or has finished.
  The caller holds LM.lock until the generator is over (LM.stream takes that lock itself)"""
  if n == 1 and LM.chip is not None: yield from ((0, piece) for piece in LM._chip_stream(prompt, max_tokens, temperature, seed, top_k, guide))
  else: yield from LM._batch_stream([prompt] * n, max_tokens, temperature, seed, top_k, guide)

class ChatDefaut:
  """the chat's prompt without --chat: the messages' contents in order, blank lines between (as the api does), nothing ends an answer"""
  STOP, DEFAULTS = [], {}
  @staticmethod
  def prompt(messages:list[dict], **options) -> str: return "\n\n".join(m["content"] for m in messages)

def load_chat(path:pathlib.Path|None):
  """a chat formatter from a Python file: its prompt(messages, **options); the default one without a file, or without prompt"""
  if path is None: return ChatDefaut
  import importlib.util
  path = pathlib.Path(path)
  spec = importlib.util.spec_from_file_location(path.stem, path)
  mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
  return mod if callable(getattr(mod, "prompt", None)) else ChatDefaut

def load_writer(path:pathlib.Path|None):
  """a page writer from a Python file: its ecrire(lm, keyword, guide, dire, **options); None without a file, or without ecrire"""
  if path is None: return None
  import importlib.util
  path = pathlib.Path(path)
  spec = importlib.util.spec_from_file_location(path.stem, path)
  mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
  return mod if callable(getattr(mod, "ecrire", None)) else None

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
      state = STICK.look()                                         # unplugged, or just plugged in and waiting for its boot: lost
      body = dict(status="ok" if state in ("ok", "") else state, stick=state, model=LM.name, device="Coral Edge TPU", path=LM.path,
                  clock=LM.clock, context=LM.max_context, checkpoint=str(LM.path_file), busy=LM.lock.locked(), layers=LM.residual is not None,
                  presets=[p.get("name", "") for p in PRESETS], guide=bool(GUIDE), writer=bool(WRITER), api_port=API_PORT, uptime_s=round(time.time() - START, 1),
                  chat_defaults=getattr(CHAT, "DEFAULTS", {}) or {})
      if state == "ok" and STICK.lost.is_set():                    # back since: said first, then the server goes again on it
        body["status"] = "back"; self.send(200, body); self.wfile.flush(); return STICK.follow()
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

  def stream(self):
    """the answer will be server-sent events, one connection for the whole answer"""
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.send_header("Cache-Control", "no-cache")
    self.send_header("Connection", "close")
    self.end_headers()
    self.close_connection = True

  def refused(self) -> bool:
    """the stick is away, or just back: the answer (503) is sent, and the server starts again on the stick when it is back"""
    state = STICK.look()
    if state not in ("ok", ""):
      self.send(503, dict(error=dict(message=STICK.refused(state), type="server_error"))); return True
    if STICK.lost.is_set():                                         # back since: said first, then the server goes again on it
      self.send(503, dict(error=dict(message="the stick came back: the server starts again on it, ask again in ten seconds", type="server_error")))
      self.wfile.flush()
      STICK.follow(); return True
    return False

  def post(self):
    if self.path.split("?")[0] == "/page": return self.page()
    if self.path.split("?")[0] == "/chat": return self.chat()
    if self.path.split("?")[0] != "/generate": return self.send(404, dict(error=dict(message="no such route", type="invalid_request_error")))
    try:
      body = read_json(self)
      prompt = str(body.get("prompt", ""))
      if not prompt.strip(): return self.send(400, dict(error=dict(message="nothing to continue", type="invalid_request_error")))
      n = max(1, min(int(body.get("n", 1)), 64))
      temperature, top_k, seed = float(body.get("temperature", 0.0)), int(body.get("top_k", 0)), body.get("seed")
      max_tokens = max(1, min(int(body.get("max_tokens", 200)), LM.max_context - 2 - LM.count(prompt)))
      guide = GUIDE if (GUIDE is not None and body.get("guide", True)) else None     # a loaded guide is used unless the page says no
    except (ValueError, KeyError, TypeError) as e:
      return self.send(400, dict(error=dict(message=f"bad request: {e!r}", type="invalid_request_error")))
    if self.refused(): return
    self.stream()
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
      STICK.lost.set()
      try: event(dict(type="error", message=f"the stick failed: {e}"))
      except OSError: pass

  def page(self):
    """a page written by the writer, as server-sent events: etape (a line of what the writer says), done (the page), error.
    The keyword and the page's options are the request; the writer borrows LM (one page at a time)"""
    if WRITER is None: return self.send(404, dict(error=dict(message="no page writer on this server: start it with --writer", type="invalid_request_error")))
    try:
      body = read_json(self)
      keyword = str(body.pop("keyword", "")).strip()
      if not keyword: return self.send(400, dict(error=dict(message="no keyword", type="invalid_request_error")))
      options = {k: v for k, v in body.items() if v is not None}
    except (ValueError, KeyError, TypeError, AttributeError) as e:
      return self.send(400, dict(error=dict(message=f"bad request: {e!r}", type="invalid_request_error")))
    if self.refused(): return
    with PAGE_LOCK:
      self.stream()
      def event(obj):
        self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")); self.wfile.flush()
      try:
        debut = time.perf_counter()
        resultat = dict(WRITER.ecrire(LM, keyword, GUIDE, dire=lambda texte: event(dict(type="etape", text=texte)), **options))
        if not isinstance(resultat.get("markdown"), str): raise ValueError("the writer gave no markdown")
        resultat.update(type="done", wall_s=round(time.perf_counter() - debut, 1))
        event(resultat)
      except (BrokenPipeError, ConnectionResetError):
        return                                                    # the page went away: the writer stops at its next line
      except Exception as e:                                       # a bug of the writer: say so, keep serving
        import traceback; traceback.print_exc()
        try: event(dict(type="error", message=f"the writer failed: {e!r}"))
        except OSError: pass

  def chat(self):
    """one turn of conversation, as server-sent events: piece (a piece of the answer), done (the whole answer and how it ended), error.
    The prompt is the chat formatter's (CHAT.prompt(messages, **options): the text the model continues); the last message must be the
    user's; a stop string (the request's, else the formatter's STOP) ends the answer"""
    try:
      body = read_json(self)
      messages = [dict(role=str(m.get("role", "user")), content=str(m.get("content", ""))) for m in body.pop("messages", []) if isinstance(m, dict) and str(m.get("content", "")).strip()]
      if not messages: return self.send(400, dict(error=dict(message="no messages", type="invalid_request_error")))
      if messages[-1]["role"] == "assistant": return self.send(400, dict(error=dict(message="the last message must be the user's", type="invalid_request_error")))
      temperature, top_k = float(body.pop("temperature", 0.0)), int(body.pop("top_k", 0))
      guide = GUIDE if (GUIDE is not None and body.pop("guide", True)) else None     # a loaded guide is used unless the page says no
      stop = [str(x) for x in body.pop("stop", []) if x] or [str(x) for x in getattr(CHAT, "STOP", []) if x]
      prompt = CHAT.prompt(messages, **body)
      if not prompt.strip(): return self.send(400, dict(error=dict(message="nothing to continue", type="invalid_request_error")))
      max_tokens = max(1, min(int(body.pop("max_tokens", 120)), LM.max_context - 2 - LM.count(prompt)))
    except (ValueError, KeyError, TypeError, AttributeError) as e:
      return self.send(400, dict(error=dict(message=f"bad request: {e!r}", type="invalid_request_error")))
    if self.refused(): return
    self.stream()
    def event(obj):                                                # server-sent events, as the page expects them
      self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")); self.wfile.flush()
    try:
      with LM.lock:
        debut, texte, coupe = time.perf_counter(), "", None
        gen = generate(prompt, max_tokens, temperature, None, top_k, 1, guide)
        try:
          for row, piece in gen:
            texte += piece
            i = next((texte.find(x) for x in stop if x in texte), -1)
            if i >= 0: coupe = texte[:i]; break                    # a stop string appeared: its start may have been sent as pieces, done gives the text
            if piece: event(dict(type="piece", row=0, text=piece))
        finally: gen.close()                                   # the page gone in the middle: the lock is given back
        last = dict(LM.last)
      answer = coupe if coupe is not None else texte
      event(dict(type="done", wall_s=round(time.perf_counter() - debut, 3), answer=answer, guided=guide is not None,
                  stop_reason="stop" if coupe is not None else ("end" if (last["finished"][0] if isinstance(last["finished"], list) else last["finished"]) else "length"), **last))
    except (BrokenPipeError, ConnectionResetError):
      return                                                      # the page went away or asked to stop: the stick is free again
    except RuntimeError as e:                                      # the stick stopped answering: say so, keep serving, follow it
      STICK.lost.set()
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
  ap.add_argument("--writer", type=pathlib.Path, default=None, help="a Python file whose ecrire(lm, keyword, guide, dire, **options) writes a page: the page gets a \"Write a page\" tab (examples\\writer_basic.py)")
  ap.add_argument("--chat", type=pathlib.Path, default=None, help="a Python file whose prompt(messages, **options) turns a conversation into the text the model continues: the Chat tab's form (STOP, DEFAULTS)")
  ap.add_argument("--api-port", type=int, default=None, help="also serve the OpenAI-compatible api of examples\\llm_server.py on this port, from this process")
  ap.add_argument("--id", default=None, help="the model name api clients ask for (default: from the checkpoint's)")
  ap.add_argument("--layers", action="store_true", help="one chip program a layer instead of three (faster, +18 to +30 %%): needs the residual ranges next to the checkpoint (train\\residual_ranges.py); the default follows the checkpoint: one program a layer when a <stem>.layers file sits next to it")
  ap.add_argument("--three-programs", action="store_true", help="three chip programs a layer, whatever sits next to the checkpoint")
  a = ap.parse_args()
  for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8", errors="replace")
  import llm_reborn as lr
  st = time.perf_counter()
  LM = lr.TinyLM(a.model, a.tokenizer, clock="max", calib_text=a.calib, layers=True if a.layers else (False if a.three_programs else None))
  if a.presets: PRESETS = json.loads(a.presets.read_text(encoding="utf-8-sig"))
  GUIDE = lr.load_guide(a.guide, LM)
  WRITER = load_writer(a.writer)
  CHAT = load_chat(a.chat)
  LM.generate(LM.calib_text.split("|")[0][:60], 4)                 # in the model's language: the first call prepares things
  if a.api_port:
    import llm_server
    API_PORT = a.api_port
    STICK.register(llm_server.start_api(LM, llm_server.model_id(LM, a.id), GUIDE, STICK, API_PORT, START))
  print(f"{LM.name} on the stick ({LM.path} path, {LM.clock} clock), ready in {time.perf_counter() - st:.1f} s, "
        f"{len(PRESETS)} prompt presets{' , a decoding guide' if GUIDE is not None else ''}{', a page writer' if WRITER is not None else ''}{', a chat form' if CHAT is not ChatDefaut else ''}: http://127.0.0.1:{a.port}"
        + (f" , the api on http://127.0.0.1:{API_PORT}/v1" if API_PORT else ""), flush=True)
  srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
  STICK.register(srv)
  srv.serve_forever()
