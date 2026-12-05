# the DEBUG level of the environment, read here: the driver and the runtime print their traces at DEBUG 1 and 2, as they did
# through tinygrad's flag, without importing tinygrad for it (4 December 2026: `pip install .` alone could not open a stick)
import os

def getenv_int(name:str, default:int=0) -> int:
  """an integer variable of the environment; anything else in it gives `default`"""
  try: return int(os.getenv(name, "") or default)
  except ValueError: return default

DEBUG = getenv_int("DEBUG", 0)
