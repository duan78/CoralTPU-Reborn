# Coral reborn : environnement de travail, pour Git Bash.
#   source env.sh     puis les commandes du README (meme que env.cmd, avec des / dans les chemins)
# Sans la cle : ajouter MOCKCORAL=1 (la puce est remplacee par son modele numpy).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/.venv/Scripts/activate"
export PATH="/c/Program Files/LLVM/bin:$PATH"
export CC=clang DEV=CORAL
cd "$here/tinycoral" || return 1
