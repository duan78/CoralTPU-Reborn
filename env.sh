# Coral reborn : environnement de travail, pour Git Bash (Windows) et pour Linux / macOS.
#   source env.sh     puis les commandes du README (meme que env.cmd, avec des / dans les chemins)
# Sans la cle : ajouter MOCKCORAL=1 (la puce est remplacee par son modele numpy).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$here/.venv/bin/activate" ]; then
  . "$here/.venv/bin/activate"          # Linux / macOS (setup.sh)
else
  . "$here/.venv/Scripts/activate"      # Git Bash (setup.cmd)
fi
[ -d "/c/Program Files/LLVM/bin" ] && export PATH="/c/Program Files/LLVM/bin:$PATH"
export CC=clang DEV=CORAL
cd "$here" || return 1
