# Coral Reborn

**English** | [Français](README.fr.md)

[![CI](https://github.com/duan78/CoralTPU-Reborn/actions/workflows/ci.yml/badge.svg)](https://github.com/duan78/CoralTPU-Reborn/actions/workflows/ci.yml)
[![Windows 11](https://img.shields.io/badge/Windows-11%20tested-0078D6?logo=windows&logoColor=white)](#quick-start)
[![Ubuntu 24.04](https://img.shields.io/badge/Ubuntu-24.04%20tested-E95420?logo=ubuntu&logoColor=white)](#quick-start)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](#quick-start)
[![built on tinycoral and tinygrad](https://img.shields.io/badge/built%20on-tinycoral%20%2B%20tinygrad-8A2BE2)](#credits-and-licenses)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Give a Google Coral USB Accelerator a second life.** Run a 15M-parameter language model at up to 603 tokens/s (4,608 tokens/s in a batch of 128) and a French 11M model at 686 tokens/s solo (up to 6,520–6,758 tokens/s in a batch of 128), load it in 0.38 s warm, serve it through an OpenAI-compatible API, train your own tiny model on a CPU, and run the models you compiled years ago — from Python 3.12 on Windows or Linux, on a fully open toolchain: WinUSB on Windows, libusb (no gasket) on Linux, no libusb DLL to hunt for, no 2021 driver.

![The chat on the stick, and the OpenAI-compatible server asked through the official openai client](docs/images/demo.png)

*Real output, nothing edited: TinyStories-15M, every matrix on the chip, writing a story in a terminal; the same stick answering the official `openai` client through `examples\llm_server.py`.*

## Why

The Coral USB Accelerator (2019) is an Edge TPU on a USB key. Its official stack is frozen: Python 3.9 at most, a 2021 `edgetpu.dll`, a hand-patched libusb, a closed compiler and an archived repository.

[tinycoral](https://github.com/FrederikRogalski/tinycoral) rebuilt everything from the ground up: a USB driver in pure Python, a program generator written from the reverse-engineered instruction set, and [tinygrad](https://github.com/tinygrad/tinygrad) as the compute framework. Since 3 December 2026 its `coral` package lives in this repository (`coral\`, MIT, from tinycoral's commit 6079494) with the Windows port, the runtime's fixes and our own work on its generator: nothing here needs a checkout of tinycoral any more, and its tests, examples and tools stay optional. This repository is what makes the stick usable day to day:

- a **native USB driver on either system**: WinUSB on Windows (no libusb, no DLL to hunt for), libusb through tinygrad on Linux (no gasket or apex kernel module);
- a **boot tool** that uploads the firmware, reads it back and restarts the port;
- **vision, end to end**: object detection and image classification with Google's compiled models;
- **language**: `TinyLM`, a llama2.c checkpoint on the stick (260K to 42M parameters), a terminal chat, an OpenAI-compatible server;
- **training, with or without a GPU**: adapt TinyStories-15M to a corpus of your own on a CPU (ten times faster on a CUDA GPU), and export it for the stick;
- **measurements**: every number here was timed, compared with Google's stack, and written down.

## Quick start

**You need** a Coral USB Accelerator, Python 3.12, `git`, and a C compiler for the kernels tinygrad keeps on the PC: [LLVM](https://github.com/llvm/llvm-project/releases) with `clang` on Windows (looked for in `C:\Program Files\LLVM\bin`), the distribution's `clang` on Linux (18.1 here). Two systems are tested: Windows 11 and Ubuntu 24.04 (kernel 7.0). No Microsoft linker, no CUDA, no Docker.

### Windows

**The driver, once.** The stick must be bound to Windows' built-in *WinUSB* driver, in both of its identities: bootloader (`1a6e:089a`) and application mode (`18d1:9302`). If the official runtime was ever installed on the PC, it already is (that was the case on the PC this was built on). Otherwise [Zadig](https://zadig.akeo.ie/) does it: *Options → List All Devices*, pick *Coral USB Accelerator*, choose **WinUSB**, *Replace Driver* — then the same for the bootloader, listed as *(DFU)*.

```
git clone https://github.com/duan78/CoralTPU-Reborn reborn
cd reborn
setup.cmd
```

`setup.cmd` creates `.venv`, installs this repository's packages (the `coral` driver and generator, with the USB firmware), fetches tinygrad at the exact commit tinycoral was developed against, clones tinycoral for its tests, its examples and Google's compiled test models (its `coral` folder becomes a link to ours), installs the plugin, and brings TinyStories-15M with its vocabulary. Every step is skipped when its result is already there, so the script can be run again. Validated three times from an empty folder, the third with the language model downloaded and generating.

```
.venv\Scripts\python boot_coral.py --elevated
.venv\Scripts\python examples\chat.py "Once upon a time, there was a dragon"
.venv\Scripts\python examples\detect.py photo.jpg
.venv\Scripts\python get_models.py --fr
.venv\Scripts\python examples\chat.py --model tinystories-fr-11m "Il était une fois"
```

Each time the stick powers up it comes back in its bootloader: `boot_coral.py` uploads the firmware, reads it back, and restarts the port — through an administrator prompt on this PC (`pnputil /restart-device`): accept it. Without `--elevated` the script tries the restart without rights, and stops if the hub refuses it.

### Linux

**Verified on Ubuntu 24.04 (kernel 7.0, Python 3.12)** with no gasket or apex driver installed (`/dev/apex_0` absent): the stick stays in its bootloader (`1a6e:089a`) until the firmware is sent over libusb, and [`python -m coral.dfu`](coral/dfu.py) does it in 0.08 s, after which the device resets into application mode (`18d1:9302`); `boot_coral.py` is not used. The driver's libusb bindings come through tinygrad.

```
git clone https://github.com/duan78/CoralTPU-Reborn reborn
cd reborn
bash setup.sh
```

`setup.sh` is the POSIX counterpart of `setup.cmd`: it creates `.venv`, clones `tinycoral/tinygrad-src` at tinygrad's commit and installs it editable, installs this repository, links the CORAL plugin, copies `udev/99-coral.rules` to `/etc/udev/rules.d` (both identities, `0666`), installs and enables `coral-boot.service` for this checkout (firmware at boot and on each plug), and fetches TinyStories-15M.

```
. .venv/bin/activate
python -m coral.dfu
python examples/classify.py image.jpg
python examples/chat.py "Once upon a time, there was a dragon"
```

Measured on that machine, 1 January 2027 bench (`docs/benchmark-2027-01-01.md`): MobileNet V2 named the image in 2.38 ms, the COCO detector ran in 7.16 ms, TinyStories-15M wrote 100 greedy tokens at 473–480 tok/s (two passes, fresh process each); over 120 s on the chip it holds 306 tok/s, and 2,691 tok/s in a batch of 128. After each power-up the firmware is gone from RAM: `coral-boot.service` (installed by `setup.sh`) sends it again at boot and whenever the stick is plugged in; manually, `python -m coral.dfu`.

The whole pass — the 30 models of Google's `test_data` at both clocks, the five that stream their weights, six checkpoints, the sustained-load runs — and the fixes it brought are in [docs/results-linux.md](docs/results-linux.md): Inception v3 and v4 run again, the calibration pool no longer waits forever.
The extended pass of 17â€“18 December 2026 â€” 52 Edge TPU models from Google's repositories, 50 executed at 250 and 500 MHz with 100 timed inferences each, six TinyStories checkpoints at batch 16 and 128 â€” is in [docs/results-all-2026-12-18.md](docs/results-all-2026-12-18.md) and [docs/results-llm-2026-12-18.md](docs/results-llm-2026-12-18.md); `bench/llm_fit.py` says whether a checkpoint's layers fit on the chip.

### The package on either system

The repository is also a package, `coraltpu-reborn` (`pyproject.toml`): `coral` (driver, runtime, instruction set, generator, firmware) with `coral_reborn`, `host_graph` and `llm_reborn` and what they import. On Windows the package stands on its own: `pip install .` (or the wheel, `pip wheel . --no-deps -w dist`) installs what opens a stick — the driver no longer imports tinygrad (WinUSB), and the USB firmware travels with the package (it was ignored as a model file: a clone had none). On Linux the driver's libusb bindings come through tinygrad: install `.[tinygrad]` (what `setup.sh` does), or use the checkout as `setup.sh` leaves it. Installed by pip, the package finds its files wherever it is, and fetches what it knows the first time it is asked for: a language model by its name (`TinyLM("tinystories15m")` on a machine that never saw it downloads 63 MB), Google's vision models by theirs (`examples\classify.py` and `examples\detect.py` do it). Every file is checked by its size and its SHA-256. The models go to `tinycoral/models` in a checkout, or where `CORALTPU_MODELS` points, or a folder of the user's: `%LOCALAPPDATA%\CoralTPU-Reborn\models` on Windows, `$XDG_DATA_HOME/coraltpu-reborn/models` (else `~/.local/share/...`) on Linux. Checked without the stick at every push: the CI installs the wheel alone in an empty environment and runs its first use (`tools\wheel_smoke.py`: 33 s) on Windows, and runs the whole set of checks on Ubuntu and Windows. Seen on a plugged stick the same day, from an environment holding nothing but the wheel: it opened the stick, Google's MobileNet V2 named the parrot (an ara, 99.6 %) in 2.4 ms, its COCO detector found the two dogs in 7.2 ms, its face detector four faces in 5.3 ms. What still needs tinygrad: the batch paths (fused, one program a layer) and training — the extra `[tinygrad]` of the wheel (`pip install dist\coraltpu_reborn-0.6.0-py3-none-any.whl[tinygrad]`, then `python -m coral.install` once), or `setup.cmd` on Windows.

`get_models.py --fr` brings **TinyStories-FR-11M** from Hugging Face with its French vocabulary, its form for batches (`tinystories-fr-11m-layers`) and the base it was fine-tuned from (`fr-base-16k`): the first French model trained for the stick, on open data only ([docs\results.md](docs/results.md), 3 December 2026). On the page: `examples\web.py --model tinystories-fr-11m --presets examples\presets-fr.json`.

More: `examples\classify.py image.jpg` says what a picture shows; `examples\llm_server.py` serves an OpenAI-compatible API on http://127.0.0.1:8462/v1 (it follows the stick too); `examples\web.py` serves a page to try the model in a browser, http://127.0.0.1:8463 (on Windows the page follows the stick: unplugged, it says so; plugged in again, the stick boots by itself within a minute and the page comes back by itself; `--api-port 8462` has the same process serve the api too: one model, one stick, no contention between two servers); [docs\llm.md](docs/llm.md) holds everything about language models; `MOCKCORAL=1` replaces the stick by its numpy model for the language model, to try it without the hardware (the vision models open the stick whatever this variable says).

## What works

Measured on 28 November 2026, on one stick and one PC (Windows 11, Ryzen AI, USB 3). Detail, tables and raw logs: [docs\results.md](docs/results.md). The Linux pass (Ubuntu 24.04, kernel 7.0, 17 December 2026) is in [docs\results-linux.md](docs/results-linux.md).

| What | Result |
|---|---|
| Booting the stick: firmware sent by the new driver, read back, port restarted | 10,783 bytes in 44 blocks, 0.03 s, identical read-back, application mode in 0.8 s |
| 16 models compiled with Google's compiler in August, taken as they are, in Python 3.12 | all run; at 500 MHz 1.6 to 2.2 times faster than with Google's stack, 40 times on DeepLab v3 |
| The 8 of them that are only a chip program | outputs identical to the byte with Google's stack |
| 14 of pycoral's models that have one Edge TPU operation, every output of the operation against Google's runtime (4 December 2026) | 2,672,392 bytes identical (`bench\official_reference.py`); the comparison found a model with several inputs fed wrongly since 3 December (fixed), and that MobileDet answers one way the first time it runs after a reset and another way from then on — in Google's runtime too |
| Object detection and image classification in Python 3.12, with Google's compiled models | SSD COCO: 12 to 14 ms per picture at 500 MHz, decoding included; MobileNet v2: 2.4 ms |
| host_graph's detections against the official operation of the current TFLite runtime, on the same bytes | the traffic model, SSD MobileNet v2 and MobileDet: one picture and 40 random draws each, the same count, classes, scores and corners (`bench\postprocess.py`); until 4 December 2026 the boxes were bounded before the suppression, and a few of the last detections differed |
| Whole matrices written by tinycoral, 25 shapes (up to 1024 × 4096) | bit-identical, 0.3 s |
| TinyStories-15M with every matrix on the chip | coherent text; 1,427 to 1,479 words/s (1,910 to 1,980 tokens/s) added up over 128 stories in parallel |
| TinyStories-15M: **the whole transformer on the chip**, one call per token | **300 words/s** (186 over a 200-word story) |
| A usable language model: library, terminal chat, OpenAI-compatible API server | verified with OpenAI's official client; 260K to 42M parameters; 150 s in a row without slowing down |
| In continuous use | 20 s at 250 MHz and 30 s at 500 MHz without drift, identical outputs from the first call to the last |
| The batch path's step in numpy between the chip's programs (29 November) | the same loss on the stick; **1,910 tokens/s added up over 32 stories** (708 in tinygrad's kernels), 1,815 over 63 stories at the 200th position (357) |
| The classifier on the corpus's tokens only (a third of the vocabulary; `<name>.tokens.txt` next to a checkpoint) | 5 to 15 % faster on both paths, same texts, same loss |
| A decoding guide on a private French model (a 130,000-word dictionary) | **99.2 to 100 % of the texts without an unknown word**, 92.7 to 95.4 % without the guide; no word twice; same likelihood under the model |
| A repetition rule in the decoding guide, calibrated on the corpus's own pages (29 November) | **37 % fewer near repeats**, same likelihood; the corpus's pages repeat 0.9 word per 100, the model 2.5, with the rule 1.7 |
| A bigger corpus by distillation on a private French base (29–30 November) | a 27B model of the domain writes texts for subjects without a good page; fine-tuned on 4,694 then 7,449 of them, the 15M model keeps more of each subject: **overlap with the teacher's text above chance on 44 subjects kept out of every training: +2.1 → +5.5 points (introductions)**, +7.4 → +9.5 (answers), for +0.004 nats on the validation windows; 99.6 % of the texts without an unknown word (docs\results.md) |
| The processor's work between two calls (30 November) | without a guide the sample draws among the best k found by `argpartition` instead of sorting the vocabulary and drawing a noise for every token: **21 % more tokens over 110 tokens, 14 % over 200 on TinyStories-15M**; a step of the lean batch path is 8 ms of the chip's calls whatever the number of rows, 1.6 to 3.5 ms of the processor's for 4 to 16 rows (docs\results.md) |
| Waiting for the stick by polling (30 November) | on Windows the thread that talks to the stick no longer sleeps between the calls of a batch step (`CORAL_SPIN`, 200 us): **16 % more tokens over 4 rows with a decoding guide** on the private model (363 → 420 tokens/s), 14 % over 16 rows without a guide, 3 % on the whole-model path; the texts are the same; `CORAL_SPIN=0` sleeps as before |
| One program per layer (30 November) | a whole layer (matmuls, additions, norms, activation, the next layer's q, k, v) as ONE Edge TPU program, built by tinycoral's own generator (`coral/codegen/fused_layer.py`): **byte-identical to Google's compiler, checked on the stick with all six layers resident**; in the batch path a step goes from 18 calls to 6: **+26 % over 16 rows, +34 % over 4** on the private model of the evening; a checkpoint fine-tuned under its quantizations (`train\qat.py --paths layers`) keeps what the page writes (900 texts of 150 subjects: retention and language as with three programs) and carries a `<stem>.layers` file that makes every server take this path; for any other checkpoint `--layers` stays an option, off by default (docs\results.md) |
| A checkpoint fine-tuned under the stick's 8 bits (`train\qat.py`) | on the stick the gap to the float model goes from +0.061 to +0.033 nats for one prompt, +0.068 to +0.035 in batches; the float model gives 0.010 |
| **A French model, ready to run (3 December 2026)** | **TinyStories-FR-11M**: the six layers of TinyStories-15M around a French vocabulary of 16,384 pieces — 1.44 tokens a word, against 1.85 in Llama-2's — trained from random weights on 800 million tokens of FineWeb-2, then on 50 million of French TinyStories: 25 minutes of one rented A100, from the shard to the two checkpoints, open data only. On the stick, **306 words/s alone (402 tokens/s), the whole transformer on the chip**, 1,015 over 8 stories in parallel (1,311 tokens/s), no decoding guide. It comes with the base it was fine-tuned from, to start a French model of your own (docs\results.md) |

| What is still blocked, or not verified | Why |
|---|---|
| Booting the stick after a replug **without** an administrator | the firmware lives in RAM and starts only after a reset of the USB port; this PC's hub refuses it to ordinary programs. `tools\install_boot_task.cmd` asks for the administrator's agreement once and installs two scheduled tasks that then boot the stick by itself, at sign-in and when it is plugged (seen on 29 November 2026: after a replug the task booted the stick by itself within a minute, and the web page came back by itself; the task runs once a minute, since plugging the stick in leaves no trace in the Windows logs) |
| A program with several input tensors (LSTMs: the picture and the previous state) | RUN since 3 December 2026: `coral.runtime` takes one buffer per input; the traffic model (3 inputs, 4 outputs) at 6.9 ms on the stick, its values not compared to a reference. Keras' stateful LSTM MNIST is refused by `bench\anatomy.py`: its program returns nothing to read and wedged the stick |
| Models bigger than the chip, with activations sent back to the PC | RUN since 3 December 2026: a streamed program (fence or scratch hints) takes the runtime's one-transfer-at-a-time path, and that path now keeps the scratch and sends it back as an input, as Google's USB protocol has no tag of its own for it (`bench\streamed.py`). EfficientDet-Lite1 384: 42 ms on the stick (77 to 142 ms with the sigmoid and the suppression on the PC; the two dogs of `pets` at 0.86 and 0.82, Grace Hopper and her tie); DeepLab Cityscapes at 513 px: 52 ms on the stick, 9.5 MB of weights sent again at every call. Three inferences each, the stick answers as before afterwards. What had hung on 28 November was a path that did not implement these transfers |
| Pose (MoveNet), segmentation (DeepLab v3), EfficientDet detection, imprinting (MobileNet v1 L2) on the PC side | `host_graph.py` replays in numpy, with TFLite 2.5's reference arithmetic, what follows the Edge TPU op: `host_graph.Compiled(model, tpu=stick)`; 59 operators for MoveNet, 8 for DeepLab v3, 7 for EfficientDet-Lite0; the same keypoints, masks (99 % of the pixels) and detections as pycoral |
| A MobileDet conversion (August) | it runs, but its detections cannot be verified (no twin model) and are strange on the test pictures, under both stacks |
| Models in several programs (several Edge TPU operations with PC operations in between) | `host_graph.Host` now maps multiple `edgetpu-custom-op` nodes in one `.tflite` file (backwards-compatible with single-op models); end-to-end tests on multi-segment `.tflite` files remain to be run locally |
| Comparisons with Google's compiler (programs identical to the byte) | need Docker and the x86-64 compiler; not run here |
| Layer and attention tests on the chip | not run (150 s of stories in a row at 500 MHz, without slowing down; on 29 November 2026, on a private model, five minutes of stories in a row then two and a half minutes of batches: no failure, the stick answers as before afterwards) |
| One process at a time on the stick | two drivers on the same endpoints hang it |

## How fast

| | |
|---|---|
| MobileNet v1 224, compiled by Google | 2.14 ms at 500 MHz (3.66 ms with Google's stack at 250 MHz) |
| SSD COCO, end to end | 12 to 16 ms |
| DeepLab v3, on the chip | 20 ms (796 ms with Google's stack) |
| TinyStories-15M, one prompt, whole model on the chip | 602.9 tokens/s (31 December 2026, 100 greedy tokens; 517 tokens/s / 370 words/s on 7 December) |
| TinyStories-15M, warm load time | 0.384 s (down from 4.36 s, ×11.4 faster; `v2` program cache with precomputed DMA hints) |
| TinyStories-15M, 128 prompts in parallel (`FusedNumpy`) | 4,608 tokens/s (27.78 ms/step at P=1..30 with `prefetch` + transposed `Kt`; 2,223 tokens/s at B=16) |
| TinyStories-42M (25 MB of layers, one matrix per program, pinned prefix + scratch) | 10 tokens/s (8 words/s) alone, 114 to 125 tokens/s (85 to 93 words/s) for 32 in parallel |
| TinyStories-FR-11M-layers, one prompt, whole model on the chip | 686.4 tokens/s (31 December 2026, 60 greedy tokens; 525 tokens/s / 399 words/s on 6 December) |
| TinyStories-FR-11M-layers, 16 / 128 prompts in parallel (`FusedLayers`) | 3,805 / 6,520 tokens/s at P=1..30 (4.21 / 19.63 ms/step); 2,623 / 3,678 tokens/s at P=180..210 |
| TinyStories-FR-11M, 8 prompts in parallel | 1,311 tokens/s (1,015 words/s) with one program a layer and the list of its tokens; 785 tokens/s (607 words/s) with three programs a layer |
| YOLOv8n-160 (chip + USB, 500 MHz) | 5.05–5.08 ms (196–198 FPS); ~6.2 ms end-to-end with cached-canvas letterbox |

On 31 December 2026, three performance and robustness passes brought: a `zlib`-compressed `v2` program cache storing one shared `caching` blob plus precomputed DMA `hints` (89.4 MB → 14.7 MB on disk, warm load **4.36 s → 0.38 s**, ×11.4 faster, with `n_layers` in the cache key), a persistent reusable `AsyncBatch` for `prefetch()` (host median **0.433 → 0.308 ms**, −29 %, **602.9 tok/s** on TinyStories-15M), skipping dead host KV copies when `keep=True` (**686.4 tok/s** solo on `FR-11M-layers`), zero-copy pre-chunked OUT buffers (including `> 1 MB` inputs and `memoryview` safety), `prepare()` + `prefetch()` + reused input buffers across both `FusedLayers` and `FusedNumpy` (**2,037 → 2,223 tok/s** on 15M B=16, **4,430 → 4,608 tok/s** on 15M B=128), contiguous-`P` transposed `Kt` dynamic-bucket KV cache with pre-scaled `q` (**−47 %** `Q@K^T` at `P=200`; **3,805 / 6,520 tok/s** on `FR-11M-layers` B=16 / B=128), sampled `_fast_wkey()` (**6.43 → 0.624 ms**, ×10.3 faster on 42M weights), **7-layer on-chip placement unlocked** when `keep=True` (`LY.plan(7)` and `fused_layer.plan_layers(7)` both pass at 7,692 wide units), async IN-before-OUT streaming above `ASYNC_OUT_MAX`, Linux `libusb` disconnect-safe `_reap()` + multi-IN stream reassembly, WinUSB `CancelIoEx`-first cancellation and clean `EdgeTPU.close()` flush/discard, per-device Multi-TPU (`index=k`, `CORAL_DEVICE_INDEX`, DFU & `boot_coral.py`), size-verified auto-retrying downloads in `coral/model_files.py`, pinned-prefix eviction in `TPURunner._place()`, multi-`edgetpu-custom-op` mapping in `host_graph.py`, `O(1)` stop-string scanning & TTL health cache in the servers, a bit-exact `W4A8` codec (`coral/w4a8.py`), and 90 unit/regression tests wired into CI.

Since 5 December 2026 the host takes 0.74 ms between two calls instead of 1.08 (the chunks sent ahead while the host works, tables for the call's inputs, 8 threads for the classifier): the same stories, the old and the new code alternating in one session, went from 350 to 387 tokens/s and from 253 to 281 words/s for the 15M, from 371 to 402 tokens/s and from 282 to 306 words/s for the French model ([docs\results.md](docs/results.md)). Since the evening the program answers with one output transfer instead of seven: the same stories alternating again, from 380 to 407 tokens/s and from 275 to 295 words/s for the 15M (four runs each over two sessions), from 397 to 437 tokens/s and from 301 to 332 words/s for the French model (three runs each). And the call's inputs go in one packet instead of three: 408 to 433 tokens/s and 295 to 314 words/s for the 15M (two runs each), 444 to 454 tokens/s and 338 to 345 words/s for the French model (three runs each). Since 6 December 2026 the chunk sent ahead is submitted by the caller, without a thread, and what each call computed again is made once at loading: 426 to 478 tokens/s and 308 to 346 words/s for the 15M, 446 to 504 tokens/s and 339 to 383 words/s for the French model (three runs each, one session). In the afternoon the call's own transfers were queued behind the chunk sent ahead, without waiting for it: 478 to 490 tokens/s and 346 to 355 words/s for the 15M, 504 to 525 tokens/s and 383 to 399 words/s for the French model (three runs each, one session). From one session to the next the same code measures differently (284 tokens/s for the 15M on 4 December): runs of one session compare.

The rows in parallel are whole runs of the 5 December 2026 too (200 tokens at most, the reading of the prompt included). The benchmark of 28 November (`bench\llm_check.py`), run unchanged on the 5th, gives 443 tokens/s against 303 for one prompt of the 15M over 80 tokens, 2,351 against 831 tokens/s for its 128 prompts (54 against 154 ms a step), 10.2 against 8.5 for one prompt of the 42M and 152 against 135 for its 32. OpenBLAS at 8 or at 32 threads changes nothing in parallel (2 % at most on 128 prompts).

On a single sequence the stick does not beat a recent processor in float when every matrix has its own program: that is tinycoral's author's finding too. Its interest is in parallel processing, and on a small host.

## How it works

```mermaid
flowchart LR
  subgraph pc["Your PC — Python 3.12"]
    direction TB
    v["coral_reborn.py<br/>Detector, Classifier"]
    l["llm_reborn.py<br/>TinyLM"]
    t["tinygrad<br/>what does not fit on the chip"]
  end
  g["tinycoral<br/>writes the chip's programs"]
  u["coral/usbwin.py, coral/usbdev.py<br/>WinUSB (Windows) · libusb (Linux)"]
  e["Edge TPU<br/>uint8, 500 MHz"]
  v --> u
  l --> t
  t --> u
  g -.-> u
  u <--> e
```

A compiled Edge TPU model is a program, sometimes followed by operations that TFLite's interpreter ran on the PC. tinycoral's runtime runs the program and stops there. `coral_reborn.py` puts the wide outputs back in order and decodes in numpy what the interpreter did around: dequantization, boxes from anchors, non-max suppression, with the parameters read from the model.

For language, a llama2.c checkpoint runs one of three ways, chosen by what the chip can hold:

| Path | How | For |
|---|---|---|
| `chip` | the whole transformer in one Edge TPU program, one call per token; since 3 December 2026 **the conversation's memory stays on the chip**: one K/V block per layer at fixed addresses, the rows a call writes are the next call's, x, cos and sin the only inputs (`bench\kv_keep.py`: byte-identical outputs on 256 positions), and **the next token's instructions are sent while the host classifies and samples** (the first instruction chunk, 262 KB, does not depend on the token: `coral.runtime.prefetch`) | one prompt at a time, for TinyStories-15M's dimensions: on a 172-token story 206 -> 290 tokens/s, 149 -> 210 words/s (the call at the 256th position 8.34 -> 5.71 ms) |
| `fused` | three programs per layer, over weights that stay resident (layers up to 7.4 MB) | dozens of prompts in parallel |
| `matmuls` | one program per matmul; weights that do not fit cross USB at every step | any llama2.c checkpoint, grouped-query heads included |

Everything about it is in [docs\llm.md](docs/llm.md): the three paths, what the chip can hold, the checks.

## Train your own model

No GPU needed. Tokenize a text corpus, adapt TinyStories-15M to it (it already knows how to read: far fewer tokens than random weights), export in llama2.c's format, and run it on the stick with `examples\chat.py --model mon-modele\model.bin`. The tools were tried on a private corpus, in another language and domain than TinyStories.

```
.venv\Scripts\python train\build_tokens.py --tokenizer tinycoral\models\llama2-tokenizer.json --train corpus.txt --val validation.txt --out donnees
.venv\Scripts\python train\train_model.py --data donnees --out mon-modele --init tinycoral\models\stories15M.bin --tokens 100e6 --prompts sujets.txt --tokenizer tinycoral\models\llama2-tokenizer.json
```

About 6,000 tokens per second on a 16-core processor in mixed precision: 100 million tokens take four and a half hours; on a CUDA GPU (`--device cuda`) the same recipe runs ten times faster (60,000 on a T4). The whole recipe, and what to expect: [docs\llm.md](docs/llm.md#train-your-own-model).

In French, start from `fr-base-16k` and its vocabulary (`get_models.py --fr`): Llama-2's vocabulary spends 1.85 tokens on a French word, the French one 1.44, so the same context holds 28 % more text. A vocabulary of your own is learned in a minute by `train\train_tokenizer.py`; a corpus of Hugging Face is tokenized by `train\prepare_hf_corpus.py`; a teacher that shares the vocabulary lends its probabilities with `train\distill_kl.py`. On a rented A100, with a French vocabulary and `--compile`, the trainer runs at 870,000 tokens/s: 800 million tokens in 19 minutes.

## Repository map

| File | Role |
|---|---|
| `README.md`, `README.fr.md`, `setup.cmd`, `setup.sh`, `env.cmd`, `env.sh`, `udev\` | this document in two languages, the installations (Windows, Linux), the working environment, the udev rule and the boot service |
| `boot_coral.py` | boot the stick: firmware sent and read back, port restarted |
| `coral_reborn.py` | use a compiled model: `Detector`, `Classifier`, outputs put back in order |
| `examples\detect.py`, `examples\classify.py` | objects and faces on a picture; what it shows |
| `labels\` | the lists of classes that go with Google's models |
| `llm_reborn.py`, `get_models.py` | `TinyLM`: a llama2.c checkpoint on the stick, alone or in batches; fetch TinyStories and its vocabulary, and the French models (`--fr`) |
| `examples\chat.py`, `examples\llm_server.py`, `examples\web.py` | write a story with the model; the OpenAI-compatible API; a page to try it in a browser. All three take a decoding guide with `--guide`; the page also takes a page writer with `--writer` (docs\llm.md, "Write a page") and a chat form with `--chat` ("Chat") |
| `examples\guide_basic.py` | a decoding guide (docs\llm.md): what every candidate token has against it. This one forbids a word after itself and a sentence already written |
| `train\build_tokens.py`, `train\train_model.py`, `train\average_models.py`, `train\check_model.py` | train, on a processor or on a CUDA GPU, a model of the 15M's shape on a corpus of your own, average its last checkpoints, export it for the stick, check all that without the stick |
| `train\quant_twin.py`, `train\qat.py` | the stick's 8-bit arithmetic as a float model: what it costs, operation by operation; fine-tune a checkpoint under it, on a processor or on a card |
| `train\train_tokenizer.py` | a vocabulary of your own: a byte-level BPE learned on your text, written twice — `tokenizer.bin` for the stick, `tokenizer.json` for the fast tokenizer — with the same tokens from both |
| `train\prepare_hf_corpus.py` | token files from a Hugging Face dataset (a parquet shard, streamed) or from a local text file |
| `train\distill_kl.py` | fine-tune a checkpoint from a teacher's probabilities (Kullback–Leibler divergence and cross entropy), for a teacher that shares its vocabulary |
| `train\export_ranges.py`, `train\residual_ranges.py` | the range files a fine-tune under the 8 bits reads on a machine that has neither the stick nor tinygrad; the ranges of the residual stream, for one program a layer |
| `examples\presets-fr.json` | French beginnings of stories, for the page (`web.py --presets`) |
| `tools\` | two scheduled tasks that boot the stick by themselves, at sign-in and when it is plugged (`install_boot_task.cmd`); since 5 December, `wheel_smoke.py`: the package alone in an environment, its first use without a stick |
| `docs\` | the language model and the detailed results, in English and in French |
| `coral\` | the `coral` package itself (driver, runtime, instruction set, generator, USB firmware), from tinycoral's commit 6079494 with everything this project added to it since; `coral\LICENSE` is tinycoral's |
| `coral\paths.py`, `coral\model_files.py` | since 5 December: where a package installed by pip keeps its files (models, the stick's lock), and the manifest of the model files with their size and SHA-256 — fetched the first time they are asked for (TinyStories, the French models, Google's vision models) |
| `bench\` | `anatomy.py` (what a compiled model asks of the stick, without touching it), `catalog.py` (time a folder of models), `streamed.py` (a model bigger than the chip, on the stick), `multi.py` (several input tensors), `narrow_keep.py` (does a tile's memory survive between programs: yes), `kv_keep.py` (the conversation's memory on the chip), `compare.py`, `endurance.py`, `samesign.py`, `ssd_check.py`, `ssd_reference.py`, `native_py39.py` (the old stack), `official_reference.py` (every output of the Edge TPU operation against Google's runtime, byte for byte), `postprocess.py` (the detection postprocess against the kernel itself), `scalar_cost.py` (what the scalar core and the fences cost, with what they answer), `scalar_cost3.py` (the attention's softmax, the compiler's sequence against ours: the same p and the time), `llm_check.py`, `llm_vs_upstream.py`, `llm_endurance.py`, `server_check.py` |
| `results\` | the measurements of 28 November 2026 |
| `.github\` | what needs no stick, checked at every push; the issue forms (a bug, a run on another machine) |

The Windows port and the fixes, in `coral\`:

| File of tinycoral | Change |
|---|---|
| `coral/usbwin.py` (new) | the driver on WinUSB: no libusb, no DLL to find. The reads of a batch are all pending before the first send, as under libusb; control transfers, the boot ones included. The thread waits for the stick by polling for up to `CORAL_SPIN` microseconds (200), then sleeps on an event: a block of the language model answers in 175 us, and sleeping until then costs wake-ups and a cooled core. Since 2 December: one deadline for a whole batch, a stalled request cancelled through `CancelIoEx` (`WinUsb_AbortPipe` refuses the control pipe), short writes, zero-length packets and an input that ends short while another waits on its pipe refused, the bytes of a batch sent in place, the waits beyond 63 handles by a rotating window |
| `coral/usbdev.py` | under Windows, provides the same names from `usbwin.py`; since 2 December, the same batch logic under libusb, and the transfers freed on `close()` |
| `coral/device.py` | the exclusive-access lock used `fcntl`, Unix only: a byte-range lock under Windows, and `close()` releases handles and lock; since 2 December, the lock and the handle are released when the opening fails, the clock is checked, the outfeed chunks are 1 KB on SuperSpeed and 256 B on USB 2.0, and a zero-length output is refused |
| `coral/runtime.py` | pre-wraps static instruction and parameter chunks once per executable; since 2 December, the asynchronous plan is computed once per executable, the parameters are pre-wrapped only when they are immutable bytes and never for a `PARAMETER_CACHING` executable, the interrupt tags are checked, and a failure marks the stick as hung |
| `coral/install.py` | the symbolic link to tinygrad needs a privilege: a copy instead |
| `coral/codegen/fused_layer.py` (new) | one-program-a-layer generator for the batch path (`llm_reborn.FusedLayers`), byte-identical to `edgetpu_compiler`; since 2 December, its input offsets follow the sizes, and the plan is checked (tile, rows, 256-byte alignment) |
| `docs/isa/codegen_fused_layer.md` (new) | ISA and layout notes for the fused-layer generator |
| `test/test_codegen_fused_layer.py` (new) | tests for the fused-layer generator |
| `bench/hw_session.py` | finds the interpreter when the virtual environment is elsewhere |
| `README.md` | the Windows lines |
| `coral/tpu.py` | since 2 December: a cache of parameter blobs bounded to 128, the oldest out; a region of parameters larger than its tile refused; the device closed at exit |
| `coral/dfu.py`, `coral/recover.py` | since 2 December: the device closed in every case during the firmware upload; a timeout during the recovery caught as well |
| `coral/quantize.py`, `coral/nn.py`, `coral/isa/eltwise.py` | since 2 December: scales that never underflow to 0, the quantized bias clipped to int32, the ranges of a layer seen several times merged, the ReLU fusion skipped where a residual connection reads the pre-activation output, no division by zero on extreme scale ratios |
| `coral/programs.py`, `coral/fused.py`, `coral/codegen/layer.py` | since 2 December: the output put back in order by one gather instead of a Python loop, a block occupying a whole 256-byte row, the RoPE tables cached by position, the sigmoid without an overflow |
| `examples/stories_chip.py` | since 2 December: the parameters built once, a step packed into one buffer |

## Rules of the stick

- **One process at a time.** A `.coral.lock` file in `coral\` tells who owns it.
- **Never reset the USB port** while the stick answers: a hung stick then disappears until it is replugged.
- After a hung program, the driver resets the chip and checks it with a witness program; if `.coral.hung` stays, unplug and replug.
- **A program begun is finished.** The language model's next program starts before its input (its first instruction chunk goes ahead while the host samples); the stick would read any other word as the end of that program and stop answering. `coral.runtime.flush` finishes it, and `run_executable` and `prefetch` call it (4 December 2026: a story, then another benchmark, in one process, left a stick to replug).
- The weights stay on the chip between two calls. A model fits entirely when its weights weigh less than about 8 MB; beyond that they are sent again at every call.

## Roadmap

1. **Several models on one stick**: `Program(model, tpu=stick)` takes an open stick, but a change of model sends its weights again (SSD COCO 9.4 ms alone, 26 ms when alternating with another model). Keeping the weights of the small models often used together on the chip takes a new placement in tinycoral's generator.
2. **Models in several programs**: make the runtime chain the chip parts, with the PC operations in between. YOLOv8n at 160 px, compiled by Ultralytics, is not that case: it fits in one chip program (5 MB of weights, 5.3 ms, nothing left to the PC) and `coral_reborn.Yolo` runs it (the image letterboxed, the boxes decoded from the fractions of the input the chip returns, one suppression per class). Seen on 3 December 2026: Grace Hopper (person 0.96, her tie), a cat, a bird, an owl, a crouching person; nothing on a pizza at that size. The larger YOLO inputs are what takes several programs.
3. **Detection with recent models** (YOLO11n, YOLO26n): a YOLO written in tinygrad must keep its activations on the chip between a convolution and its activation, or they go back and forth over USB at 55 MB/s.
4. **Automatic boot** after a replug: `tools\install_boot_task.cmd` installs the two scheduled tasks, at sign-in and once a minute (seen on 3 December 2026: the minute task restarted the firmware 0.73 s after a real replug; installing takes an administrator's agreement once). On Linux, `udev/99-coral.rules` asks systemd for `coral-boot.service` when the bootloader appears, so a replug boots the stick too (17 December 2026).
5. **A wheel that installs everything in one command.** Since 5 December 2026 the wheel stands alone on Windows: `pip install dist\coraltpu_reborn-0.6.0-py3-none-any.whl` gives the driver, the runtime, the firmware, vision and the language model's chip path, and fetches the models on first use; `[tinygrad]` adds tinygrad at its commit, for the batch paths. Since 3 December a program with several input tensors takes one buffer per input (`bench\multi.py`: the traffic model, 6.9 ms), so 20 of Google's 21 compiled models with Edge TPU operators run; the one left, Keras' stateful LSTM MNIST, has a program with nothing to read back and wedged the stick, and `bench\anatomy.py` refuses it. What a wheel still does not do: put the CORAL plugin into tinygrad (`python -m coral.install`, once).
6. **The softmax of the attention on the tiles.** With the conversation's memory on the chip (3 December 2026) a call no longer sends 886 KB at the 256th position, but it still went from 1.9 ms to 5.7 ms: what grows with the length is the attention over the positions. Since 4 December 2026 the scalar core is measured (`bench\scalar_cost.py`) and its softmax takes 15 bundles a score instead of the compiler's 51, with the same probabilities: 3.3 times shorter at 256 positions, a call at the 256th position 5.6 -> 4.4 ms, a 172-token story 273 -> 284 tokens/s and 198 -> 206 words/s ([docs\results.md](docs/results.md)). What grows with the length now: the scores and p.V, 0.27 ms a layer at 256 positions. Computing them, and the softmax, with the tiles' operators would make a call flat.
7. **An installable package.** Done on 5 December 2026 for Windows: alone, the package imports, finds its files and fetches the models it knows (the installation, above), and the USB firmware is in the repository. Since 17 December 2026 the [v0.5.0](https://github.com/duan78/CoralTPU-Reborn/releases/tag/v0.5.0) and [v0.6.0](https://github.com/duan78/CoralTPU-Reborn/releases/tag/v0.6.0) releases carry the wheel as an attachment. Remains: the libusb bindings without tinygrad elsewhere than Windows. The Windows port is still proposed upstream: [tinycoral#2](https://github.com/FrederikRogalski/tinycoral/pull/2).

## Contributing

- **You ran it somewhere else** — another PC, another stick, another model? An issue with what you measured helps everyone more than a star.
- **What needs no stick is checked at every push**: `.github\workflows\ci.yml` runs `train\check_model.py` on Linux and on Windows. What needs the stick is measured by the scripts in `bench\`, one process at a time; their logs are in `results\`.
- **The Windows port lives in `coral\`** (vendored from tinycoral on 3 December 2026); it is still proposed upstream until it is merged there.
- **The Linux side** is `setup.sh` and `udev\` (the udev rule, `coral-boot.service`); it was tested on Ubuntu 24.04, kernel 7.0, with libusb through tinygrad and no gasket driver (17 December 2026).
- Questions, results, ideas: the [Discussions](https://github.com/duan78/CoralTPU-Reborn/discussions) of the repository.

## Credits and licenses

The code of this repository is under the [MIT licence](LICENSE). The `coral` package: tinycoral's, MIT (Frederik Rogalski, `coral\LICENSE`). tinygrad: MIT. Firmware and registers: [libedgetpu](https://github.com/google-coral/libedgetpu), Apache 2.0. Test models: [edgetpu](https://github.com/google-coral/edgetpu), Apache 2.0. TinyStories: [llama2.c](https://github.com/karpathy/llama2.c), MIT.

The French models were trained on open data, which keeps its own licences: [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (French, `fra_Latn`), ODC-By 1.0; [TinyStories-fr](https://huggingface.co/datasets/btecsec/tinystories-fr), the French translation by btecsec of [TinyStories](https://arxiv.org/abs/2305.07759) (Ronen Eldan and Yuanzhi Li, Microsoft Research, 2023), CDLA-Sharing-1.0; and [C4](https://huggingface.co/datasets/allenai/c4) (French), ODC-By 1.0, for the vocabulary only. Their weights are on Hugging Face: [Arnaud7513/TinyStories-FR-11M](https://huggingface.co/Arnaud7513/TinyStories-FR-11M).
