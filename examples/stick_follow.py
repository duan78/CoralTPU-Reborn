# Makes a server of the examples follow the stick (examples\web.py, examples\llm_server.py). On Windows, looking at the stick asks
# Windows whether a Coral runs its firmware: no device is opened. Unplugged (or plugged in again and waiting in its bootloader for
# the boot tasks, tools\install_boot_task.cmd: a minute at most), a server says so and refuses to generate; once the stick is back
# the server starts again on it: its handles died with the unplug, and a new model would meet the old one's lock, so the whole
# program goes again, the way it was started. Off Windows, or under MOCKCORAL, there is nothing to look at and none of this happens.
import os, subprocess, sys, threading, time

class Stick:
  """looked at before answering: lost from the moment it was seen away or failed, until the server follows it"""
  def __init__(self, look_ttl:float=0.5):
    self.lost = threading.Event()
    self._lock = threading.Lock()
    self._following = False
    self._servers: list = []
    self._lm_lock = None
    self._look_ttl = look_ttl
    self._last_look: tuple[float, str] = (0.0, "")

  def register(self, srv):
    """remember an HTTP server so follow() shuts it down cleanly before spawning the replacement"""
    if srv is not None: self._servers.append(srv)

  def register_lock(self, lock):
    """remember the model lock so follow() avoids closing the USB handle underneath an active call"""
    self._lm_lock = lock

  def look(self, force:bool=False) -> str:
    """'ok': a Coral runs its firmware; 'bootloader': one waits to be booted; 'away'; '': nowhere to look. Lost when not there.
    Cached for `look_ttl` seconds (default 0.5 s) so /health polls do not spam CM_Get_Device_ID_ListW."""
    if sys.platform != "win32" or int(os.getenv("MOCKCORAL", "0")): return ""
    now = time.monotonic()
    if not force and not self.lost.is_set() and (now - self._last_look[0]) < self._look_ttl and self._last_look[1]:
      return self._last_look[1]
    from coral import usbwin as W
    from coral.dfu import APP_VID, APP_PID, DFU_VID, DFU_PID
    state = "ok" if W.find(APP_VID, APP_PID) else "bootloader" if W.instances(DFU_VID, DFU_PID) else "away"
    self._last_look = (now, state)
    if state != "ok": self.lost.set()
    return state

  def refused(self, state:str) -> str:
    """what to say to a generation asked while the stick is not there"""
    if state == "away": return "the stick is away: plug it in again, this server follows it"
    return "the stick is in its bootloader: it boots by itself within a minute (tools\\install_boot_task.cmd), this server follows it"

  def _do_follow(self):
    # Give the HTTP handler thread a brief moment to flush the 200/503 response before stopping the server loops.
    time.sleep(0.15)
    for srv in self._servers:
      try: srv.shutdown()
      except Exception: pass
      try: srv.server_close()
      except OSError: pass
    acquired = False
    if self._lm_lock is not None:
      try: acquired = self._lm_lock.acquire(timeout=2.0)
      except Exception: pass
    try:
      from coral import tpu as _tpu
      r = _tpu.runner() if not int(os.getenv("MOCKCORAL", "0")) else None
      if r is not None and getattr(r, "tpu", None) is not None: r.tpu.close()
    except Exception: pass
    finally:
      if acquired:
        try: self._lm_lock.release()
        except Exception: pass
    for f in (sys.stdout, sys.stderr):
      if f is not None:
        try: f.flush()
        except Exception: pass
    cmd = [sys.executable] + (["-u"] if sys.flags.unbuffered else []) + sys.argv
    if sys.platform == "win32":
      # All sockets and TPU handles have been closed above; keep close_fds=False so redirected log files stay attached.
      subprocess.Popen(cmd, close_fds=False)
      os._exit(0)
    os.execv(sys.executable, cmd)

  def follow(self):
    """the stick was unplugged and is back: coordinate clean shutdown on a non-daemon thread, spawn a fresh server, exit"""
    with self._lock:
      if self._following: return
      self._following = True
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} the stick is back: the server starts again on it", flush=True)
    # Non-daemon thread ensures shutdown + Popen finish even after serve_forever() exits on the main thread.
    threading.Thread(target=self._do_follow, daemon=False, name="stick-follow").start()
