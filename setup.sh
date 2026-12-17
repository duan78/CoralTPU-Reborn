#!/usr/bin/env bash
# Coral Reborn on Linux: the POSIX counterpart of setup.cmd.
#   bash setup.sh
# Creates .venv, installs this repository with tinygrad at its commit, links the CORAL plugin
# into tinygrad, installs the udev rule (both stick identities in 0666) and fetches TinyStories-15M.
# Every step is skipped when its result is already there, so the script can be run again.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
if [ ! -x .venv/bin/python ]; then
  echo "[1/5] virtual environment (.venv) with $("$PY" --version 2>&1)"
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
. .venv/bin/activate

echo "[2/5] this repository, tinygrad at its commit (and the other packages)"
python -m pip install -q -e ".[tinygrad]"

echo "[3/5] CORAL plugin in tinygrad"
python -m coral.install

echo "[4/5] udev rule for the stick (sudo asked once)"
sudo cp udev/99-coral.rules /etc/udev/rules.d/99-coral.rules
sudo udevadm control --reload-rules
sudo udevadm trigger --action=add --subsystem-match=usb

echo "[5/5] TinyStories-15M and its vocabulary (vision models do not need them)"
python get_models.py || echo "   not fetched; examples/classify.py and examples/detect.py fetch theirs on first use"

cat <<'EOF'

Done. Next:
  . .venv/bin/activate
  python -m coral.dfu                # sends the firmware over libusb; the stick resets into application mode
  python examples/classify.py image.jpg
  python examples/chat.py "Once upon a time, there was a dragon"

After each power-up the stick is back in its bootloader: run python -m coral.dfu again,
or install udev/coral-boot.service (adjust its path, then systemctl enable --now).
EOF
