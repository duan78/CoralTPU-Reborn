#!/usr/bin/env bash
# Coral Reborn on Linux: the POSIX counterpart of setup.cmd.
#   bash setup.sh
# Creates .venv, clones tinygrad at its commit, installs this repository and tinygrad (editable), links the CORAL
# plugin into tinygrad, installs the udev rule and the coral-boot.service unit (firmware at boot and on each plug),
# and fetches TinyStories-15M. Every step is skipped when its result is already there, so the script can be run again.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
TINYGRAD_COMMIT=d2892164e20e9c53350abaa7e7a8cc7b7376f8d4

if [ ! -x .venv/bin/python ]; then
  echo "[1/7] virtual environment (.venv) with $("$PY" --version 2>&1)"
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
. .venv/bin/activate

if [ ! -f tinycoral/tinygrad-src/tinygrad/__init__.py ]; then
  echo "[2/7] tinygrad at the commit tinycoral was developed against (tinycoral/tinygrad-src)"
  mkdir -p tinycoral/tinygrad-src
  git init -q tinycoral/tinygrad-src
  git -C tinycoral/tinygrad-src remote add origin https://github.com/tinygrad/tinygrad
  git -C tinycoral/tinygrad-src fetch -q --depth 1 origin "$TINYGRAD_COMMIT"
  git -C tinycoral/tinygrad-src checkout -q FETCH_HEAD
fi

echo "[3/7] this repository, tinygrad, tokenizers and torch (CPU)"
python -m pip install -q -e tinycoral/tinygrad-src -e . "tokenizers<1"
python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu || python -m pip install -q torch

echo "[4/7] CORAL plugin in tinygrad"
python -m coral.install

echo "[5/7] udev rule for the stick (sudo asked once)"
sudo cp udev/99-coral.rules /etc/udev/rules.d/99-coral.rules
sudo udevadm control --reload-rules
sudo udevadm trigger --action=add --subsystem-match=usb

echo "[6/7] coral-boot.service: the firmware at boot and on each plug (path of this checkout)"
sed "s|/home/you/reborn|$PWD|" udev/coral-boot.service | sudo tee /etc/systemd/system/coral-boot.service > /dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now coral-boot.service || echo "   the unit is enabled; it will run when the stick is plugged in"

echo "[7/7] TinyStories-15M and its vocabulary (vision models do not need them)"
python get_models.py || echo "   not fetched; examples/classify.py and examples/detect.py fetch theirs on first use"

cat <<'EOF'

Done. Next:
  . .venv/bin/activate
  python examples/classify.py image.jpg
  python examples/chat.py "Once upon a time, there was a dragon"

The stick is booted by coral-boot.service at boot and whenever it is plugged in (udev/99-coral.rules).
Manually: python -m coral.dfu
EOF
