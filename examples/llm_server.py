# TinyStories on the Coral stick behind an OpenAI-compatible http api: anything that can be pointed at an OpenAI server can
# use the stick.
#   .venv\Scripts\python examples\llm_server.py [--port 8462] [--clock max] [--warm 4,16,64]
#   curl http://127.0.0.1:8462/v1/completions -H "Content-Type: application/json" -d "{\"prompt\": \"Once upon a time\", \"max_tokens\": 60}"
#   curl http://127.0.0.1:8462/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\": [{\"role\": \"user\", \"content\": \"Once upon a time\"}]}"
# One generation at a time: the stick is one device, the others wait. "stream": true answers in server-sent events, as OpenAI
# does. Several prompts in one request are generated together. The first request of a new batch size compiles its kernels
# (about 15 s on this PC): --warm does that at start for the sizes given.
# The model (llama2.c's TinyStories) writes children's stories in English: it continues a text, it does not answer questions,
# and a chat request becomes the text to continue (the messages' contents, in order, separated by blank lines).
# A model of yours (docs\llm.md): --model its checkpoint. The passages it is calibrated with are read next to it
# (model.calib.txt for model.bin) or given: --calib passages.txt. Another vocabulary: --tokenizer.
# The server follows the stick (examples\stick_follow.py): on Windows, unplugged, it says so in /health and answers 503 to a
# generation; plugged in again, the stick boots by itself within a minute when the boot tasks are installed, and the server
# then starts again on it.
# The same api from the page's process: examples\web.py --api-port 8462 serves it next to its page (one process, one model,
# one generation at a time over both: start_api).
import argparse, json, math, os, pathlib, re, sys, threading, time, uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from stick_follow import Stick

MAX_BODY = 1 << 20
MAX_BATCH = 256
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

class LoopbackHTTPServer(ThreadingHTTPServer):
  allow_reuse_address = sys.platform != "win32"

def _is_loopback_host(host:str) -> bool:
  if not host: return True
  h = host.strip().lower()
  if h.startswith("["): h = h[1:].split("]", 1)[0]
  else: h = h.split(":", 1)[0]
  return h in _LOOPBACK_HOSTS

def _loopback_origin(origin:str|None) -> str|None:
  if not origin: return None
  try: h = (urlparse(origin).hostname or "").lower()
  except Exception: return None
  return origin if h in _LOOPBACK_HOSTS else None

def _read_body(handler:BaseHTTPRequestHandler) -> bytes:
  te = (handler.headers.get("Transfer-Encoding") or "").lower()
  if "chunked" in te:
    buf = bytearray()
    while True:
      line = handler.rfile.readline(64)
      if not line: raise ValueError("truncated chunked body")
      size = int(line.split(b";", 1)[0].strip(), 16)
      if size < 0 or len(buf) + size > MAX_BODY: raise ValueError("body too large")
      if size == 0:
        while handler.rfile.readline(4096) not in (b"\r\n", b"\n", b""): pass
        break
      chunk = handler.rfile.read(size)
      if len(chunk) != size: raise ValueError("truncated chunk")
      buf += chunk
      handler.rfile.readline(4)
    return bytes(buf)
  cl = int(handler.headers.get("Content-Length", 0))
  if cl < 0 or cl > MAX_BODY: raise ValueError(f"invalid Content-Length: {cl}")
  return handler.rfile.read(cl) if cl else b"{}"

def _msg_text(content) -> str:
  if isinstance(content, str): return content
  if isinstance(content, list):
    return "".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
  return "" if content is None else str(content)

def _opt_int(val, default:int) -> int: return default if val is None else int(val)

def _find_stop(text:str, piece:str, stops:list[str]) -> int:
  """Find earliest stop string touching the newly appended `piece` in O(len(piece) + len(stop))."""
  plen = len(piece)
  best = -1
  for s in stops:
    start = max(0, len(text) - plen - len(s) + 1)
    idx = text.find(s, start)
    if idx >= 0 and (best < 0 or idx < best):
      best = idx
  return best
def _opt_float(val, default:float) -> float: return default if val is None else float(val)
def _opt_seed(val) -> int|None:
  if val is None or val == "": return None
  if isinstance(val, (bool, float)): raise ValueError(f"invalid seed: {val!r}")
  s = int(val)
  if s < 0: raise ValueError(f"seed must be >= 0, got {s}")
  return s

class Api:
  """what the handler needs: the model, the name clients ask for, the guide, the stick it follows"""
  def __init__(self, lm, model_id:str, guide, stick:Stick, start:float|None=None):
    self.lm, self.model_id, self.guide, self.stick, self.start = lm, model_id, guide, stick, start or time.time()

  def generate(self, prompts:list[str], max_tokens:int, temperature:float, seed:int|None, top_k:int, guide=None):
    """yields (row, text piece) at every step, '' for a row that is still reading its prompt or has finished.
    The caller holds lm.lock until the generator is over: lm.last is this generation's as long as it does"""
    lm = self.lm
    if len(prompts) == 1 and lm.chip is not None: yield from ((0, piece) for piece in lm._chip_stream(prompts[0], max_tokens, temperature, seed, top_k, guide))
    else: yield from lm._batch_stream(prompts, max_tokens, temperature, seed, top_k, guide)

def model_id(lm, given:str|None = None) -> str:
  """the name clients ask for: given, or from the checkpoint's"""
  return given or re.sub(r"(?<!tiny)stories", "tinystories-", lm.name.lower()) + "-edge-tpu"

def finish(row:int, last:dict, stopped:bool=False) -> str:
  if stopped: return "stop"
  f = last.get("finished", False)
  return "stop" if (f[row] if isinstance(f, list) else f) else "length"

class ApiHandler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"            # keep-alive: clients hold one connection for a whole stream
  server_version = "coral-reborn/1.0"
  timeout = 60                             # release idle keep-alive threads and bound slow readers
  disable_nagle_algorithm = True           # TCP_NODELAY for low-jitter SSE token streaming
  log_lock = threading.Lock()              # one for every api server of this process

  def setup(self):
    super().setup()
    self._headers_sent = False

  @property
  def api(self) -> Api: return self.server.api

  def log_message(self, fmt, *args):
    msg = fmt % args
    if '"GET /health ' in msg and ' 200 ' in msg: return
    with self.log_lock: print(f"{self.log_date_time_string()} {self.address_string()} {msg}", flush=True)

  def _cors_headers(self):
    origin = _loopback_origin(self.headers.get("Origin"))
    if origin:
      self.send_header("Access-Control-Allow-Origin", origin)
      self.send_header("Vary", "Origin")

  def send(self, code:int, body, ctype:str="application/json", close:bool=False):
    data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
    self._headers_sent = True
    self.send_response(code)
    self.send_header("Content-Type", ctype)
    self.send_header("Content-Length", str(len(data)))
    self._cors_headers()
    if close:
      self.send_header("Connection", "close")
      self.close_connection = True
    self.end_headers()
    self.wfile.write(data)

  def do_OPTIONS(self):
    self._headers_sent = True
    origin = _loopback_origin(self.headers.get("Origin"))
    if not origin:
      return self.send(403, dict(error=dict(message="origin not allowed", type="invalid_request_error")), close=True)
    self.send_response(204)
    self.send_header("Access-Control-Allow-Origin", origin)
    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
    self.send_header("Access-Control-Max-Age", "600")
    self.send_header("Content-Length", "0")
    self.end_headers()

  def do_GET(self):
    self._headers_sent = False
    if not _is_loopback_host(self.headers.get("Host", "")):
      return self.send(403, dict(error=dict(message="forbidden Host header", type="invalid_request_error")), close=True)
    api, path = self.api, self.path.split("?")[0]
    if path in ("/", "/health"):
      state = api.stick.look()                                     # unplugged, or just plugged in and waiting for its boot: lost
      body = dict(status="ok" if state in ("ok", "") else state, stick=state, model=api.model_id, device="Coral Edge TPU", path=api.lm.path,
                  clock=api.lm.clock, context=api.lm.max_context, checkpoint=str(api.lm.path_file), last=api.lm.last, guide=api.guide is not None,
                  uptime_s=round(time.time() - api.start, 1))
      if state == "ok" and api.stick.lost.is_set():                 # back since: said first, then the server goes again on it
        body["status"] = "back"; self.send(200, body, close=True); self.wfile.flush(); return api.stick.follow()
      return self.send(200, body)
    if path == "/v1/models":
      return self.send(200, dict(object="list", data=[dict(id=api.model_id, object="model", created=int(api.start), owned_by="coral-reborn",
                                                           context_window=api.lm.max_context)]))
    self.send(404, dict(error=dict(message=f"no {path} here", type="invalid_request_error")))

  def do_POST(self):
    self._headers_sent = False
    try:
      if not _is_loopback_host(self.headers.get("Host", "")):
        return self.send(403, dict(error=dict(message="forbidden Host header", type="invalid_request_error")), close=True)
      origin = self.headers.get("Origin")
      if origin and _loopback_origin(origin) is None:
        return self.send(403, dict(error=dict(message="cross-origin POST refused", type="invalid_request_error")), close=True)
      ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
      if ct and ct != "application/json":
        return self.send(415, dict(error=dict(message="Content-Type must be application/json", type="invalid_request_error")), close=True)
      self.post()
    except ConnectionError: pass                                   # BrokenPipeError, ConnectionResetError, ConnectionAbortedError (Windows)
    except Exception as e:                                         # a bug of this server: say so, keep serving
      import traceback; traceback.print_exc()
      if self._headers_sent:
        try:
          self.wfile.write(f"data: {json.dumps(dict(error=dict(message=f'server error: {e!r}', type='server_error')))}\n\n".encode("utf-8"))
          self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        except OSError: pass
      else:
        try: self.send(500, dict(error=dict(message=f"server error: {e!r}", type="server_error")), close=True)
        except OSError: pass

  def post(self):
    api, path = self.api, self.path.split("?")[0]
    lm, STICK, GUIDE, MODEL_ID = api.lm, api.stick, api.guide, api.model_id
    if path not in ("/v1/completions", "/v1/chat/completions"): return self.send(404, dict(error=dict(message=f"no {path} here", type="invalid_request_error")))
    try:
      body = json.loads(_read_body(self) or b"{}")
      if not isinstance(body, dict): raise ValueError("JSON object expected")
      chat = path.endswith("chat/completions")
      if chat:
        msgs = body["messages"]
        if not isinstance(msgs, list): raise ValueError("messages must be a list")
        base_prompts = ["\n\n".join(t for m in msgs if isinstance(m, dict) and (t := _msg_text(m.get("content"))))]
      else:
        p = body.get("prompt", "Once upon a time")
        if p is None: p = ""
        base_prompts = [str(x["text"] if isinstance(x, dict) else x) for x in p] if isinstance(p, list) else [str(p)]
      if not base_prompts: raise ValueError("empty prompt list")
      if any(not p.strip() for p in base_prompts):
        return self.send(400, dict(error=dict(message="nothing to continue", type="invalid_request_error")))
      if any(len(p) > lm.max_context * 32 for p in base_prompts): raise ValueError("prompt too long")
      n = _opt_int(body.get("n"), 1)
      if n < 1 or n > MAX_BATCH: raise ValueError(f"n must be between 1 and {MAX_BATCH}")
      if len(base_prompts) * n > MAX_BATCH: raise ValueError(f"at most {MAX_BATCH} prompts per request")
      base_counts = [lm.count(p) for p in base_prompts]
      prompt_tokens = sum(base_counts)
      room = lm.max_context - 2 - max(base_counts)
      if room <= 0:
        return self.send(400, dict(error=dict(message=f"prompt exceeds context ({max(base_counts)}/{lm.max_context} tokens)", type="invalid_request_error")))
      req_max = body.get("max_completion_tokens")
      if req_max is None: req_max = body.get("max_tokens")
      if req_max is None: req_max = body.get("max_new_tokens")
      req_max = _opt_int(req_max, 200)
      if req_max < 1: return self.send(400, dict(error=dict(message="max_tokens must be >= 1", type="invalid_request_error")))
      max_tokens = min(req_max, room)
      temperature = _opt_float(body.get("temperature"), 1.0)
      if not math.isfinite(temperature) or temperature < 0.0: raise ValueError(f"invalid temperature: {temperature}")
      top_k = _opt_int(body.get("top_k"), 0)
      if top_k < 0: raise ValueError(f"invalid top_k: {top_k}")
      seed = _opt_seed(body.get("seed"))
      raw_stop = body.get("stop")
      if isinstance(raw_stop, str): stops = [raw_stop] if raw_stop else []
      elif isinstance(raw_stop, list): stops = [str(s) for s in raw_stop if s]
      elif raw_stop is None: stops = []
      else: raise ValueError("stop must be a string or list of strings")
      stream, echo = bool(body.get("stream", False)), bool(body.get("echo", False))
      guide = GUIDE if (GUIDE is not None and body.get("guide", True)) else None     # a loaded guide is used unless the request says no
    except (ValueError, KeyError, TypeError) as e:
      return self.send(400, dict(error=dict(message=f"bad request: {e!r}", type="invalid_request_error")))
    prompts = [p for p in base_prompts for _ in range(n)]
    state = STICK.look()
    if state not in ("ok", ""): return self.send(503, dict(error=dict(message=STICK.refused(state), type="server_error")))
    if STICK.lost.is_set():                                         # back since: said first, then the server goes again on it
      self.send(503, dict(error=dict(message="the stick came back: the server starts again on it, ask again in ten seconds", type="server_error")), close=True)
      self.wfile.flush()
      return STICK.follow()
    cid, created = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24], int(time.time())
    obj = "chat.completion" if chat else "text_completion"
    obj_stream = "chat.completion.chunk" if chat else "text_completion"
    B = len(prompts)
    texts, stopped = [""] * B, [False] * B
    hold = max((len(s) for s in stops), default=1) - 1
    if stream:
      self._headers_sent = True
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.send_header("Cache-Control", "no-cache")
      self.send_header("Connection", "close")
      self._cors_headers()
      self.end_headers()
      self.close_connection = True
      def chunk(choices):
        self.wfile.write(f"data: {json.dumps(dict(id=cid, object=obj_stream, created=created, model=MODEL_ID, choices=choices), ensure_ascii=False)}\n\n".encode("utf-8"))
        self.wfile.flush()
      sent_lens = [0] * B
      try:
        with lm.lock:
          if chat: chunk([dict(index=i, delta=dict(role="assistant", content=""), finish_reason=None) for i in range(B)])
          elif echo:
            for i in range(B): chunk([dict(index=i, text=prompts[i], logprobs=None, finish_reason=None)])
          gen = api.generate(prompts, max_tokens, temperature, seed, top_k, guide)
          try:
            for row, piece in gen:
              if not piece or stopped[row]: continue
              texts[row] += piece
              if stops:
                idx = _find_stop(texts[row], piece, stops)
                if idx >= 0:
                  if idx > sent_lens[row]:
                    delta = texts[row][sent_lens[row]:idx]
                    if chat: chunk([dict(index=row, delta=dict(content=delta), finish_reason=None)])
                    else: chunk([dict(index=row, text=delta, logprobs=None, finish_reason=None)])
                    sent_lens[row] = idx
                  texts[row] = texts[row][:idx]
                  stopped[row] = True
                  if all(stopped): break
                  continue
              safe = len(texts[row]) - hold
              if safe > sent_lens[row]:
                delta = texts[row][sent_lens[row]:safe]
                sent_lens[row] = safe
                if chat: chunk([dict(index=row, delta=dict(content=delta), finish_reason=None)])
                else: chunk([dict(index=row, text=delta, logprobs=None, finish_reason=None)])
          finally: gen.close()                 # a client gone in the middle: the lock is given back
          last = dict(lm.last)
        for row in range(B):
          if not stopped[row] and len(texts[row]) > sent_lens[row]:
            delta = texts[row][sent_lens[row]:]
            if chat: chunk([dict(index=row, delta=dict(content=delta), finish_reason=None)])
            else: chunk([dict(index=row, text=delta, logprobs=None, finish_reason=None)])
      except ConnectionError:
        return
      except RuntimeError as e:                # the stick stopped answering: say so, keep serving, follow it
        STICK.lost.set()
        try:
          self.wfile.write(f"data: {json.dumps(dict(error=dict(message=f'the stick failed: {e}', type='server_error')))}\n\n".encode("utf-8"))
          self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        except OSError: pass
        return
      ends = [dict(index=i, delta={}, finish_reason=finish(i, last, stopped[i])) for i in range(B)] if chat else \
              [dict(index=i, text="", logprobs=None, finish_reason=finish(i, last, stopped[i])) for i in range(B)]
      chunk(ends)
      if body.get("stream_options", {}).get("include_usage") if isinstance(body.get("stream_options"), dict) else False:
        # as OpenAI does: a last chunk without choices carries the usage, only to a client that asked for it
        comp_tokens = int(last.get("tokens", 0))
        self.wfile.write(f"data: {json.dumps(dict(id=cid, object=obj_stream, created=created, model=MODEL_ID, choices=[], usage=dict(prompt_tokens=prompt_tokens, completion_tokens=comp_tokens, total_tokens=prompt_tokens + comp_tokens)), ensure_ascii=False)}\n\n".encode("utf-8"))
      self.wfile.write(b"data: [DONE]\n\n")
      self.wfile.flush()
      return
    try:
      with lm.lock:
        gen = api.generate(prompts, max_tokens, temperature, seed, top_k, guide)
        try:
          for row, piece in gen:
            if not piece or stopped[row]: continue
            texts[row] += piece
            if stops:
              idx = _find_stop(texts[row], piece, stops)
              if idx >= 0:
                texts[row] = texts[row][:idx]
                stopped[row] = True
                if all(stopped): break
        finally: gen.close()
        last = dict(lm.last)
    except RuntimeError as e:                                  # the stick stopped answering: say so, keep serving, follow it
      STICK.lost.set()
      return self.send(503, dict(error=dict(message=f"the stick failed: {e}", type="server_error")))
    comp_tokens = int(last.get("tokens", 0))
    total = prompt_tokens + comp_tokens
    if chat:
      choices = [dict(index=i, message=dict(role="assistant", content=texts[i]), logprobs=None, finish_reason=finish(i, last, stopped[i])) for i in range(B)]
    else:
      choices = [dict(text=(prompts[i] if echo else "") + texts[i], index=i, logprobs=None, finish_reason=finish(i, last, stopped[i])) for i in range(B)]
    self.send(200, dict(id=cid, object=obj, created=created, model=MODEL_ID, choices=choices,
                        usage=dict(prompt_tokens=prompt_tokens, completion_tokens=comp_tokens, total_tokens=total)))

def api_server(api:Api, port:int) -> ThreadingHTTPServer:
  """an http server of the api on the loopback, not started: srv.serve_forever() runs it"""
  srv = LoopbackHTTPServer(("127.0.0.1", port), ApiHandler)
  srv.api = api
  return srv

def start_api(lm, model_id:str, guide, stick:Stick, port:int, start:float|None = None) -> ThreadingHTTPServer:
  """the api served in a thread of the program that holds the model (examples/web.py --api-port): one process, one stick"""
  srv = api_server(Api(lm, model_id, guide, stick, start), port)
  threading.Thread(target=srv.serve_forever, daemon=True, name="api").start()
  return srv

if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="TinyStories on the Coral stick behind an OpenAI-compatible http api")
  ap.add_argument("--port", type=int, default=8462)
  ap.add_argument("--model", default="tinystories15m")
  ap.add_argument("--tokenizer", default=None)
  ap.add_argument("--calib", type=pathlib.Path, default=None, help="a file with passages of what the model writes, a blank line between two: "
                   "what it is calibrated with (default: the file next to the checkpoint, model.calib.txt for model.bin)")
  ap.add_argument("--clock", default="max", choices=("high", "max"))
  ap.add_argument("--id", default=None, help="the model name clients ask for (default: from the checkpoint's)")
  ap.add_argument("--warm", default="", help="batch sizes to compile at start, like 4,16,64")
  ap.add_argument("--guide", type=pathlib.Path, default=None, help="a Python file whose guide(lm) returns a decoding guide (docs\\llm.md)")
  ap.add_argument("--layers", action="store_true", help="one chip program a layer instead of three (faster): needs the residual ranges next to the checkpoint; the default follows the checkpoint: one program a layer when a <stem>.layers file sits next to it")
  ap.add_argument("--three-programs", action="store_true", help="three chip programs a layer, whatever sits next to the checkpoint")
  a = ap.parse_args()
  for s in (sys.stdout, sys.stderr):
    if hasattr(s, "reconfigure"): s.reconfigure(encoding="utf-8", errors="replace")
  import llm_reborn as lr
  st = time.perf_counter()
  LM = lr.TinyLM(a.model, a.tokenizer, clock=a.clock, calib_text=a.calib, layers=True if a.layers else (False if a.three_programs else None))
  MODEL_ID = model_id(LM, a.id)
  GUIDE = lr.load_guide(a.guide, LM)
  chaud = "Once upon a time" if LM.calib_text is lr.CALIB else LM.calib_text.split("|")[0][:80]     # in the model's language
  LM.generate(chaud, 4)
  for b in [int(x) for x in a.warm.split(",") if x.strip()]:
    st1 = time.perf_counter()
    LM.generate_batch([chaud] * b, 2, 0.0)
    print(f"warm: batch of {b} compiled in {time.perf_counter() - st1:.1f} s", flush=True)
  print(f"{MODEL_ID} on the stick ({LM.path} path, {LM.clock} clock), ready in {time.perf_counter() - st:.1f} s: http://127.0.0.1:{a.port}/v1", flush=True)
  stick = Stick()
  stick.register_lock(LM.lock)
  srv = api_server(Api(LM, MODEL_ID, GUIDE, stick), a.port)
  stick.register(srv)
  try:
    srv.serve_forever()
  except KeyboardInterrupt:
    pass
  finally:
    try: srv.server_close()
    except OSError: pass
    try:
      from coral import tpu as _tpu
      r = _tpu.runner() if not int(os.getenv("MOCKCORAL", "0")) else None
      if r is not None: r.close()
    except Exception: pass
