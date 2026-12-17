# Linux, 17 December 2026 — Ubuntu 24.04, kernel 7.0, no gasket

**Machine**: mini-NucBox-M7-Ultra — Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic, AMD Ryzen 7 PRO 6850U, 12 GB of RAM, Python 3.12.3.
**Stick**: Coral USB Accelerator, application mode `18d1:9302`, 500 MHz (`max`) or 250 MHz (`high`). Its firmware was sent over libusb by `python -m coral.dfu` (the `coral-boot.service` unit does it at boot).
**Stack**: this repository at `c7ad7f3`, tinygrad 0.14.0 at commit d289216, libusb through tinygrad's bindings. No gasket or apex driver was installed; `/dev/apex_0` did not exist.

This is the first full pass of the benchmarks on Linux. The stick stayed in its bootloader (`1a6e:089a`) until the firmware was sent over libusb — no kernel module was needed — and the whole vision and language set ran on the same code paths as Windows.

## What it took

- `udev/99-coral.rules` copied to `/etc/udev/rules.d` (both identities in `0666`; the device nodes are root-only without it).
- `tinycoral/tinygrad-src` cloned at the tinygrad commit, as `setup.cmd` does: `extra.models.llama` only exists in the source tree.
- `python -m coral.install` (the CORAL device in tinygrad).
- `clang` 18.1.3 (tinygrad compiles with clang the kernels that stay on the PC).
- The fixes below. `setup.sh` now does all of this on Linux.

## Vision — the 30 models of Google's `test_data`

`bench/catalog.py`: 10 warm-up inferences, then 100 timed ones per model, same random input, outputs hashed. Median and min in ms; "×250/500" is the latency ratio between the two clocks; img/s = 1000 / median at 500 MHz.

| Model (without `_edgetpu.tflite`) | MB | ops | 500 MHz med. | min | 250 MHz med. | min | ×250/500 | img/s @500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mobilenet_v1_0.25_128_quant | 0.6 | 1 | 0.556 | 0.527 | 0.815 | 0.759 | ×1.47 | 1799 |
| mobilenet_v1_0.5_160_quant | 1.5 | 1 | 0.940 | 0.882 | 1.402 | 1.356 | ×1.49 | 1064 |
| mobilenet_v1_0.75_192_quant | 2.8 | 1 | 1.236 | 1.215 | 2.009 | 1.955 | ×1.63 | 809 |
| mobilenet_v1_1.0_224_quant_embedding_extractor | 3.5 | 1 | 1.953 | 1.892 | 3.240 | 3.180 | ×1.66 | 512 |
| mobilenet_v1_1.0_224_l2norm_quant | 5.5 | 1 | 1.954 | 1.896 | 3.206 | 3.182 | ×1.64 | 512 |
| mobilenet_v1_1.0_224_quant | 4.5 | 1 | 2.103 | 2.041 | 3.517 | 3.453 | ×1.67 | 476 |
| mobilenet_v1_1.0_224_ptq_float_io | 4.6 | 1 | 2.129 | 2.069 | 3.596 | 3.532 | ×1.69 | 470 |
| mobilenet_edgetpu_0.75_224_post_training_quant | 3.9 | 1 | 2.240 | 2.162 | 3.600 | 3.586 | ×1.61 | 446 |
| mobilenet_v2_1.0_224_quant | 4.1 | 1 | 2.348 | 2.234 | 3.793 | 3.755 | ×1.62 | 426 |
| mobilenet_v2_1.0_224_inat_insect_quant | 4.1 | 1 | 2.349 | 2.241 | 3.776 | 3.754 | ×1.61 | 426 |
| mobilenet_v2_1.0_224_inat_bird_quant | 4.1 | 1 | 2.369 | 2.231 | 3.774 | 3.748 | ×1.59 | 422 |
| mobilenet_v2_1.0_224_inat_plant_quant | 5.5 | 1 | 2.425 | 2.392 | 4.068 | 4.025 | ×1.68 | 412 |
| mobilenet_edgetpu_1.0_224_post_training_quant | 5.1 | 1 | 2.551 | 2.504 | 4.260 | 4.224 | ×1.67 | 392 |
| keras_post_training_unet_mv2_128_quant | 7.2 | 1 | 2.672 | 2.613 | 4.230 | 4.209 | ×1.58 | 374 |
| inception_v1_224_quant | 7.2 | 1 | 2.971 | 2.908 | 4.800 | 4.774 | ×1.62 | 337 |
| ssd_mobilenet_v2_face_quant_postprocess | 6.7 | 1 | 4.629 | 4.591 | 7.698 | 7.662 | ×1.66 | 216 |
| efficientnet-edgetpu-S_quant_embedding_extractor | 5.7 | 1 | 4.670 | 4.603 | 8.488 | 8.432 | ×1.82 | 214 |
| ssd_mobilenet_v1_fine_tuned_pet | 6.7 | 1 | 4.751 | 4.716 | 7.547 | 7.529 | ×1.59 | 210 |
| efficientnet-edgetpu-S_quant | 7.0 | 1 | 4.799 | 4.771 | 8.783 | 8.724 | ×1.83 | 208 |
| ssd_mobilenet_v1_coco_quant_postprocess | 7.4 | 1 | 6.249 | 6.163 | 9.607 | 9.544 | ×1.54 | 160 |
| ssd_mobilenet_v2_coco_quant_postprocess | 6.9 | 1 | 6.498 | 6.434 | 10.018 | 9.975 | ×1.54 | 154 |
| efficientnet-edgetpu-M_quant_embedding_extractor | 7.6 | 1 | 6.565 | 6.510 | 12.075 | 12.028 | ×1.84 | 152 |
| efficientnet-edgetpu-M_quant | 9.0 | 1 | 8.452 | 8.396 | 13.720 | 13.652 | ×1.62 | 118 |
| deeplabv3_mnv2_dm05_pascal_quant | 1.1 | 1 | 9.144 | 9.116 | 13.645 | 13.615 | ×1.49 | 109 |
| deeplabv3_mnv2_pascal_quant | 2.9 | 1 | 15.053 | 15.026 | 24.938 | 24.914 | ×1.66 | 66 |

### The five models that stream their weights

`bench/catalog.py` refuses them (they feed more than 2 MB per inference; `bench/anatomy.py` verdict); `bench/streamed.py` runs three inferences each. Before the fix below, Inception v3 and v4 failed on libusb (`submit failed -11`, `LIBUSB_ERROR_NO_MEM`); they run now.

| Model | median (ms) | first (ms) | MB to the stick / inference | status |
|---|---:|---:|---:|---|
| inception_v2_224_quant | 14.1 | 32.2 | 5.71 | runs |
| efficientnet-edgetpu-L_quant | 26.8 | 41.8 | 8.12 | runs |
| efficientnet-edgetpu-L_quant_embedding_extractor | 23.2 | 38.0 | 6.51 | runs |
| inception_v3_299_quant | 51.2 | 67.5 | 19.32 | runs (synchronous path) |
| inception_v4_299_quant | 103.0 | 139.3 | 38.94 | runs (synchronous path) |

## Language models

`bench/llm_check.py`: "Once upon a time", greedy, 80 tokens; batch of 16 prompts x 80 tokens (temperature 0.8, seed 0); `--no-float --no-upstream`. A batch of 128 was added for two of them. All checks PASS.

| Model | layer weights | path | single, greedy (tok/s) | batch 16 (tok/s) | ms/step @16 | batch 128 (tok/s) | ms/step @128 |
|---|---:|---|---:|---:|---:|---:|---:|
| tinystories260k | 0.23 MB | `matmuls` | 100 | 1359 | 11.8 | — | — |
| tinystories15m | 5.97 MB | `chip` | 521 (536 on the 2nd run) | 1509 | 10.6 | 2691 | 47.6 |
| tinystories-fr-11m | 5.97 MB | `chip` | 619 | 2129 | 7.5 | — | — |
| tinystories-fr-11m-layers | 5.97 MB | `chip` / one program a layer (batch) | 617 | 3122 | 5.1 | 4654 | 27.5 |
| fr-base-16k | 5.97 MB | `chip` | 617 | 1759 | 9.1 | — | — |
| tinystories42m | 25.3 MB | `matmuls` (weights over USB at every step) | 9.9 | 105 | 153.0 | — | — |

Ready times on first load: 0.1 s (260k, 42M), 5.1 s (15M), 55-58 s for the French models (calibration + 256 programs generated; kept in cache afterwards).

## Fixes this run brought to the repository

1. **`coral/usbdev.py`** — `AsyncBatch.begin()/end()/abandon()` ported from `usbwin.py` to the libusb path. The language model's chip path calls `begin()` for its prefetched instruction chunk; on Linux it crashed with `AttributeError: 'AsyncBatch' object has no attribute 'begin'`. After the port, TinyStories-15M runs at 431-536 tok/s on the chip path.
2. **`llm_reborn.use_compiler()`** — `tinygrad-src` appended to `sys.path` instead of inserted at the front. With tinygrad pip-installed (not editable), the worker processes that tinygrad spawns imported the source copy, which has no `ops_coral.py` (the CORAL plugin is installed next to the installed copy); they died with `ModuleNotFoundError`, the pool never got an answer and `calibrate()` waited forever. Appending keeps the installed tinygrad (with the plugin) first; `extra.models.llama` still resolves in the source tree.
3. **`coral/runtime.py`** — the asynchronous path splits an OUT message longer than 1 MB into 1 MB pieces (the firmware reads a stream, as `EdgeTPU.send` has always done), and a program whose OUTs exceed `ASYNC_OUT_MAX` (12 MB) in one segment takes the synchronous path: on Linux the host controller's ring overflows at 18.6 MB (Inception v3) and 38.2 MB (v4) with `ENOMEM` on submit. Inception v3/v4 run again (51.2 / 103.0 ms); no change above noise for the other 25 models.
4. **`bench/paths_agree.py`** — same `sys.path` order as `use_compiler()` (the check was failing with the same `ModuleNotFoundError`).
5. **`env.sh`** — activates `.venv/bin/activate` on Linux/macOS and `.venv/Scripts/activate` under Git Bash.
6. **`setup.sh`** — clones `tinycoral/tinygrad-src` at the tinygrad commit and installs it editable, as `setup.cmd` and the CI do.
7. **`coral/usbdev.py`** — `AsyncBatch.end()` loops on `p.active` instead of `pending.value > 0`: when the chunk sent ahead is waited for between `begin()` and `end()`, the completions may already have been reaped by that `handle_events`; pending is 0, the loop was skipped and the IN results came back empty (`expected interrupt tag 4, got`). `bench/llm_endurance.py 60 0` failed within a minute before (3 of 3); after, 2 x 60 s and 120 s + 3 batches of 128 pass.

## Sustained load

`bench/llm_endurance.py 120 20 tinystories15m`: 209 stories (36,720 tokens) in 120 s on the chip — 306 tok/s on average, per-20 s windows 298..308; then 3 rounds of 128 prompts (52,608 tokens in 24 s): 2,166 to 2,201 tok/s, 58-59 ms per step; the calibration story comes back unchanged afterwards — ALL PASS.

`bench/endurance.py max deeplabv3_mnv2_pascal_quant_edgetpu.tflite 30 5`: median per 5 s window 15.046 ms to 15.058 ms over 30 s (332 inferences a window), outputs identical from the first inference — no drift.

`bench/server_check.py` and `bench/web_check.py` run against the examples on the stick: ALL PASS. The OpenAI-compatible server answers the official `openai` client (models.list, completions, chat, streaming, two prompts, four requests at once), refuses an empty prompt (400) and an unknown route (404); the web page and its api, the page writer and the chat tab answer as their checks expect.

## Reproduce

```bash
cd ~/CoralTPU-Reborn
../coralvenv/bin/python bench/anatomy.py --list tinycoral/ref/edgetpu/test_data
../coralvenv/bin/python bench/catalog.py max  tinycoral/ref/edgetpu/test_data
../coralvenv/bin/python bench/catalog.py high tinycoral/ref/edgetpu/test_data
../coralvenv/bin/python bench/llm_check.py tinystories15m --no-upstream --no-float --batch 16
../coralvenv/bin/python bench/streamed.py tinycoral/ref/edgetpu/test_data/inception_v3_299_quant_edgetpu.tflite
```

Raw logs: `results/2026-12-17-linux/` (catalog outputs at both clocks, anatomy, the six `llm_check` runs, the five `streamed` runs, the two endurance runs, and `check_model.py`).
