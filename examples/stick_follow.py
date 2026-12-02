# Makes a server of the examples follow the stick (examples\web.py, examples\llm_server.py). On Windows, looking at the stick asks
# Windows whether a Coral runs its firmware: no device is opened. Unplugged (or plugged in again and waiting in its bootloader for
# the boot tasks, tools\install_boot_task.cmd: a minute at most), a server says so and refuses to generate; once the stick is back
# the server starts again on it: its handles died with the unplug, and a new model would meet the old one's lock, so the whole
# program goes again, the way it was started. Off Windows, or under MOCKCORAL, there is nothing to look at and none of this happens.
import os, subprocess, sys, threading, time

class Stick:
  """looked at before answering: lost from the moment it was seen away or failed, until the server follows it"""
  def __init__(self):
    self.lost = threading.Event()
    self._lock = threading.Lock()
    self._following = False
    self._servers: list = []

  def register(self, srv):
    """remember an HTTP server so follow() closes its listening socket before spawning the replacement"""
    if srv is not None: self._servers.append(srv)

  def look(self) -> str:
    """'ok': a Coral runs its firmware; 'bootloader': one waits to be booted; 'away'; '': nowhere to look. Lost when not there"""
    if sys.platform != "win32" or os.getenv("MOCKCORAL"): return ""
    from coral import usbwin as W
    from coral.dfu import APP_VID, APP_PID, DFU_VID, DFU_PID
    state = "ok" if W.find(APP_VID, APP_PID) else "bootloader" if W.instances(DFU_VID, DFU_PID) else "away"
    if state != "ok": self.lost.set()
    return state

  def refused(self, state:str) -> str:
    """what to say to a generation asked while the stick is not there"""
    if state == "away": return "the stick is away: plug it in again, this server follows it"
    return "the stick is in its bootloader: it boots by itself within a minute (tools\\install_boot_task.cmd), this server follows it"

  def follow(self):
    """the stick was unplugged and is back: release listening sockets and the device lock, spawn a fresh server, exit cleanly"""
    with self._lock:
      if self._following: return
      self._following = True
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} the stick is back: the server starts again on it", flush=True)
    for srv in self._servers:
      try: srv.server_close()
      except OSError: pass
    try:
      from coral import tpu as _tpu
      r = _tpu.runner() if not os.getenv("MOCKCORAL") else None
      if r is not None and getattr(r, "tpu", None) is not None: r.tpu.close()
    except Exception: pass
    for f in (sys.stdout, sys.stderr): f.flush()
    cmd = [sys.executable] + (["-u"] if sys.flags.unbuffered else []) + sys.argv
    if sys.platform == "win32":
      subprocess.Popen(cmd, close_fds=True)
      os._exit(0)
    os.execv(sys.executable, cmd)
