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
import argparse, json, pathlib, sys, threading, time, uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from stick_follow import Stick

MAX_BODY = 1 << 20
MAX_BATCH = 256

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
  return given or lm.name.lower().replace("stories", "tinystories-") + "-edge-tpu"

def finish(row:int, last:dict) -> str:
  f = last.get("finished", False)
  return "stop" if (f[row] if isinstance(f, list) else f) else "length"

class ApiHandler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"            # keep-alive: clients hold one connection for a whole stream
  server_version = "coral-reborn/1.0"
  log_lock = threading.Lock()              # one for every api server of this process

  @property
  def api(self) -> Api: return self.server.api

  def log_message(self, fmt, *args):
    with self.log_lock: print(f"{self.log_date_time_string()} {self.address_string()} {fmt % args}", flush=True)

  def send(self, code:int, body, ctype:str="application/json"):
    data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", ctype)
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)

  def do_GET(self):
    api, path = self.api, self.path.split("?")[0]
    if path in ("/", "/health"):
      state = api.stick.look()                                     # unplugged, or just plugged in and waiting for its boot: lost
      body = dict(status="ok" if state in ("ok", "") else state, stick=state, model=api.model_id, device="Coral Edge TPU", path=api.lm.path,
                  clock=api.lm.clock, context=api.lm.max_context, checkpoint=str(api.lm.path_file), last=api.lm.last, guide=api.guide is not None,
                  uptime_s=round(time.time() - api.start, 1))
      if state == "ok" and api.stick.lost.is_set():                 # back since: said first, then the server goes again on it
        body["status"] = "back"; self.send(200, body); self.wfile.flush(); return api.stick.follow()
      return self.send(200, body)
    if path == "/v1/models":
      return self.send(200, dict(object="list", data=[dict(id=api.model_id, object="model", created=int(api.start), owned_by="coral-reborn",
                                                           context_window=api.lm.max_context)]))
    self.send(404, dict(error=dict(message=f"no {path} here", type="invalid_request_error")))

  def do_POST(self):
    try: self.post()
    except (BrokenPipeError, ConnectionResetError): pass           # the client is gone
    except Exception as e:                                         # a bug of this server: say so, keep serving
      import traceback; traceback.print_exc()
      try: self.send(500, dict(error=dict(message=f"server error: {e!r}", type="server_error")))
      except OSError: pass

  def post(self):
    api, path = self.api, self.path.split("?")[0]
    lm, STICK, GUIDE, MODEL_ID = api.lm, api.stick, api.guide, api.model_id
    if path not in ("/v1/completions", "/v1/chat/completions"): return self.send(404, dict(error=dict(message=f"no {path} here", type="invalid_request_error")))
    try:
      cl = int(self.headers.get("Content-Length", 0))
      if cl < 0 or cl > MAX_BODY: raise ValueError(f"invalid Content-Length: {cl}")
      body = json.loads((self.rfile.read(cl) if cl else b"{}") or b"{}")
      if not isinstance(body, dict): raise ValueError("JSON object expected")
      chat = path.endswith("chat/completions")
      if chat:
        prompts = ["\n\n".join(str(m.get("content", "")) for m in body["messages"] if isinstance(m, dict) and m.get("content"))]
      else:
        p = body.get("prompt", "Once upon a time")
        prompts = [str(x["text"] if isinstance(x, dict) else x) for x in p] if isinstance(p, list) else [str(p)]
      if not prompts: raise ValueError("empty prompt list")
      n = int(body.get("n", 1))
      if n < 1 or n > MAX_BATCH: raise ValueError(f"n must be between 1 and {MAX_BATCH}")
      prompts = prompts * n if len(prompts) == 1 else prompts
      if len(prompts) > MAX_BATCH: raise ValueError(f"at most {MAX_BATCH} prompts per request")
      if not prompts[0].strip(): return self.send(400, dict(error=dict(message="nothing to continue", type="invalid_request_error")))
      max_tokens = max(1, min(int(body.get("max_tokens", body.get("max_new_tokens", 200))), lm.max_context - 2 - max(lm.count(p) for p in prompts)))
      temperature, top_k, seed = float(body.get("temperature", 1.0)), int(body.get("top_k", 0)), body.get("seed")
      stream, echo = bool(body.get("stream", False)), bool(body.get("echo", False))
      guide = GUIDE if (GUIDE is not None and body.get("guide", True)) else None     # a loaded guide is used unless the request says no
    except (ValueError, KeyError, TypeError) as e:
      return self.send(400, dict(error=dict(message=f"bad request: {e!r}", type="invalid_request_error")))
    state = STICK.look()
    if state not in ("ok", ""): return self.send(503, dict(error=dict(message=STICK.refused(state), type="server_error")))
    if STICK.lost.is_set():                                         # back since: said first, then the server goes again on it
      self.send(503, dict(error=dict(message="the stick came back: the server starts again on it, ask again in ten seconds", type="server_error")))
      self.wfile.flush()
      return STICK.follow()
    cid, created = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24], int(time.time())
    obj = "chat.completion" if chat else "text_completion"
    texts, gens, counts, usage_tokens = [""] * len(prompts), [0] * len(prompts), [lm.count(p) for p in prompts], 0
    if stream:
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.send_header("Cache-Control", "no-cache")
      self.send_header("Connection", "close")
      self.end_headers()
      self.close_connection = True
      def chunk(choices, reason=None):
        self.wfile.write(f"data: {json.dumps(dict(id=cid, object=obj + '.chunk', created=created, model=MODEL_ID, choices=choices), ensure_ascii=False)}\n\n".encode("utf-8"))
        self.wfile.flush()
      try:
        if chat: chunk([dict(index=i, delta=dict(role="assistant", content=""), finish_reason=None) for i in range(len(prompts))])
        with lm.lock:
          gen = api.generate(prompts, max_tokens, temperature, seed, top_k, guide)
          try:
            for row, piece in gen:
              if not piece: continue
              texts[row] += piece; gens[row] += 1; usage_tokens += 1
              if chat: chunk([dict(index=row, delta=dict(content=piece), finish_reason=None)])
              else: chunk([dict(index=row, text=piece, logprobs=None, finish_reason=None)])
          finally: gen.close()                 # a client gone in the middle: the lock is given back
          last = dict(lm.last)
      except (BrokenPipeError, ConnectionResetError):
        return
      except RuntimeError as e:                # the stick stopped answering: say so, keep serving, follow it
        STICK.lost.set()
        self.wfile.write(f"data: {json.dumps(dict(error=dict(message=f'the stick failed: {e}', type='server_error')))}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        return
      ends = [dict(index=i, delta={}, finish_reason=finish(i, last)) for i in range(len(prompts))] if chat else \
              [dict(index=i, text="", logprobs=None, finish_reason=finish(i, last)) for i in range(len(prompts))]
      chunk(ends)
      if body.get("stream_options", {}).get("include_usage") if isinstance(body.get("stream_options"), dict) else False:
        # as OpenAI does: a last chunk without choices carries the usage, only to a client that asked for it
        self.wfile.write(f"data: {json.dumps(dict(id=cid, object=obj + '.chunk', created=created, model=MODEL_ID, choices=[], usage=dict(prompt_tokens=sum(counts), completion_tokens=usage_tokens, total_tokens=sum(counts) + usage_tokens)), ensure_ascii=False)}\n\n".encode("utf-8"))
      self.wfile.write(b"data: [DONE]\n\n")
      self.wfile.flush()
      return
    try:
      with lm.lock:
        for row, piece in api.generate(prompts, max_tokens, temperature, seed, top_k, guide):
          if piece: texts[row] += piece; gens[row] += 1
        last = dict(lm.last)
    except RuntimeError as e:                                  # the stick stopped answering: say so, keep serving, follow it
      STICK.lost.set()
      return self.send(503, dict(error=dict(message=f"the stick failed: {e}", type="server_error")))
    total = sum(counts) + sum(gens)
    if chat:
      choices = [dict(index=i, message=dict(role="assistant", content=texts[i]), logprobs=None, finish_reason=finish(i, last)) for i in range(len(prompts))]
    else:
      choices = [dict(text=(prompts[i] if echo else "") + texts[i], index=i, logprobs=None, finish_reason=finish(i, last)) for i in range(len(prompts))]
    self.send(200, dict(id=cid, object=obj, created=created, model=MODEL_ID, choices=choices,
                        usage=dict(prompt_tokens=sum(counts), completion_tokens=sum(gens), total_tokens=total)))

def api_server(api:Api, port:int) -> ThreadingHTTPServer:
  """an http server of the api on the loopback, not started: srv.serve_forever() runs it"""
  srv = ThreadingHTTPServer(("127.0.0.1", port), ApiHandler)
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
  for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8", errors="replace")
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
  srv = api_server(Api(LM, MODEL_ID, GUIDE, stick), a.port)
  stick.register(srv)
  srv.serve_forever()
