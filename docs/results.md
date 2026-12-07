# Results measured on 28 November 2026

Everything was measured on one stick and one PC (Windows 11, Ryzen AI, USB 3). The raw logs are in `results\2026-11-28\` at the root of the repository. The French version of this document: [results.fr.md](results.fr.md).

## Against Google's stack, same model, same bytes

MobileNet v1 224 compiled by Google, 300 inferences, the same input, identical outputs in all five cases.

| Stack | Clock | Minimum | Median |
|---|---|---|---|
| Google: Python 3.9, pycoral, 2021 driver | 250 MHz | 3.55 ms | 3.66 ms |
| tinycoral, libusb | 250 MHz | 3.53 ms | 3.66 ms |
| tinycoral, libusb | 500 MHz | 2.09 ms | 2.17 ms |
| tinycoral, **native WinUSB** | 250 MHz | 3.49 ms | 3.62 ms |
| tinycoral, **native WinUSB** | 500 MHz | **2.05 ms** | **2.14 ms** |

At the same clock the two stacks are even on this PC. The gain comes from the clock: 1.69 times faster.

## The 16 models compiled in August

Median, and minimum in brackets, of 100 inferences. "Off chip": what the model contains after its chip program. Google's interpreter runs that on the processor; the new runtime leaves it to the calling program, so its time is the chip's alone (\*). "Identical outputs" can only be judged where the two stacks produce the same tensor.

| Model | Off chip | Google 250 MHz | New 250 MHz | New 500 MHz | Times faster at 500 MHz | Identical outputs |
|---|---|---|---|---|---:|---|
| DeepLab v3 (MobileNet v2, Pascal VOC) | 3 resizes, 2 convolutions, argmax | 795.68 (650.13) | 30.80 (30.04) * | 19.89 (19.45) * | 40.00 | — |
| EfficientDet-Lite0 320 | concatenation, sigmoid, detection post-processing | 103.21 (100.38) | 67.23 (60.42) * | 59.83 (53.28) * | 1.73 | — |
| MoveNet Thunder (pose) | pose decoding (27 operations) | 36.73 (34.26) | 20.21 (18.07) * | 16.54 (13.60) * | 2.22 | — |
| MobileDet SSD 320 (COCO) | detection post-processing | 19.22 (18.77) | 15.01 (13.53) * | 10.97 (9.71) * | 1.75 | — |
| MoveNet Lightning (pose) | pose decoding (27 operations) | 19.09 (17.99) | 9.72 (8.31) * | 8.58 (7.20) * | 2.22 | — |
| SSD MobileNet v2 (COCO) | detection post-processing | 16.84 (16.58) | 13.79 (12.63) * | 10.20 (8.99) * | 1.65 | — |
| EfficientNet-EdgeTPU-M | nothing | 12.56 (12.49) | 12.97 (12.84) | 7.74 (7.58) | 1.62 | yes |
| MobileNet v1 224, L2-norm | L2-norm, convolution, softmax | 10.09 (9.56) | 3.52 (3.45) * | 2.14 (2.09) * | 4.72 | — |
| EfficientNet-EdgeTPU-S | nothing | 8.65 (8.57) | 8.63 (8.52) | 4.83 (4.75) | 1.79 | yes |
| SSD MobileNet v2 (faces) | detection post-processing | 8.55 (8.41) | 8.36 (8.13) * | 5.03 (4.81) * | 1.70 | — |
| MobileNet v2 224 (iNat birds) | nothing | 4.40 (4.27) | 4.31 (4.23) | 2.75 (2.68) | 1.60 | yes |
| MobileNet v2 224 | nothing | 4.36 (4.27) | 4.35 (4.25) | 2.76 (2.69) | 1.58 | yes |
| MobileNet v2 224 (iNat insects) | nothing | 4.16 (4.01) | 4.02 (3.95) | 2.53 (2.45) | 1.65 | yes |
| `custom_compiled` (MobileNet v2 224) | nothing | 4.10 (4.01) | 4.04 (3.95) | 2.48 (2.42) | 1.65 | yes |
| MobileNet v2 224 (iNat plants) | nothing | 4.06 (3.98) | 4.02 (3.94) | 2.52 (2.44) | 1.61 | yes |
| MobileNet v1 224 (fingerprint) | nothing | 3.63 (3.47) | 3.49 (3.41) | 2.14 (2.08) | 1.70 | yes |

Times in milliseconds.

- **On the models that are only chip**, the two stacks are even at 250 MHz, and the outputs are identical to the byte.
- **EfficientDet-Lite0 only gains 12 % at 500 MHz**: its 1.8 MB of output come back over USB at 55 MB/s, a third of the time.
- **DeepLab v3 at 796 ms under Google**: three resizes, two convolutions and an argmax run on the processor by the old interpreter. On the chip the program takes 20 ms; these operations still have to be rewritten on the PC side to get a segmented picture.
- **The variation from one pass to the next** reaches 10 to 15 % on the models with a large output (host and bus fluctuations); the minimums are stable within 4 %.
- The six others of these 22 files: three overflow the chip and are refused (DeepLab Cityscapes, EfficientDet-Lite1 and Lite3x), two have several input tensors, and `aiy_food_v1` holds no Edge TPU program: it is a processor model despite its name.

The raw logs are in `results\2026-11-28\`, the per-model detail in `results\2026-11-28\comparaison_modeles.md`.

## Detection and classification, end to end

tinycoral's runtime runs the chip program and stops there. To make something usable out of it, `coral_reborn.py` adds two things:

- **Putting the outputs back in order.** A wide output (1,917 boxes, 1,917 × 91 scores) comes back from the chip laid out tile by tile: 480 positions in the first one, 479 in each of the three others, each position followed by its channels. The tables that describe this layout are in the executable; checked against the same int8 model run on the processor.
- **Decoding in numpy** what TFLite's interpreter did around: dequantization, boxes from anchors, non-max suppression. The parameters (thresholds, most detections, scales) and the anchors are read from the model. After the published code of the operation.

Two traps found on the way. A signed tensor has its zero point stored in the unsigned convention in the executable (200 for 72): the bytes are always read as unsigned. And this SSD numbers its classes like TensorFlow's COCO label map (90 slots, 10 unused), not like the 80-name `coco_labels.txt` of Google's repository: the right list is in `labels\coco_ssd.txt`.

**Check.** The referee is the `TFLite_Detection_PostProcess` operation of the current TFLite runtime, run on the processor with the same model stripped of its chip part. The two files do not quantize their inner layers in exactly the same way, so agreement is expected to within a few steps, not to the byte.

| Model | Pictures | Clean detections (score ≥ 0.2) | Scores | Boxes |
|---|---|---|---|---|
| SSD faces (Google) | 3 | same list, same order | equal | 0.002 at most |
| SSD COCO (Google) | 5 | 4 identical pictures; on the 5th one detection falls on either side of the threshold | equal | 0.018 at most |
| SSD COCO (a copy from August) | 5 | 4 identical pictures; on the 5th the same threshold effect | 0.004 at most | 0.018 at most |

**Times at 500 MHz**, inference, decoding and non-max suppression included: SSD COCO 12 to 16 ms, SSD faces 7 to 8.5 ms, MobileNet v2 classification 2.4 to 2.7 ms. With the loading and resizing of a picture: 16 to 21 ms.

| Picture | Result |
|---|---|
| `pets.jpg` | two dogs, 0.988 and 0.965 |
| `cat_720p.jpg` | a cat, 0.965 |
| `bird.bmp`, `parrot.jpg`, `owl.jpg` | a bird, 0.977 to 0.980 |
| `grace_hopper.bmp` | a person, 0.789; a tie, 0.789 |
| `face.jpg` (SSD faces) | four faces, 0.832 to 0.992 |
| `cat_720p.jpg` (MobileNet v2) | Egyptian cat 77.7 %; `bird.bmp`: tit 98.4 %; `parrot.jpg`: macaw 99.6 % |

The annotated pictures are in `results\2026-11-28\images\`. The command that reproduces the check: `bench\ssd_check.py model picture...`.

**The old stack does not give the same boxes.** On `pets.jpg`, the 2021 driver answers 0.075 / 0.211 / 0.579 / 0.498 for the first dog, where the current runtime's official operation, on the processor, answers 0.040 / 0.206 / 0.693 / 0.500, and this project the same. That closed driver carried its own implementation of the post-processing; its source is not published. A MobileDet conversion done in August has no twin model: it runs, but its detections are not verified, and they are strange on these pictures under both stacks.

## A language transformer on the chip

TinyStories-15M, six layers, every matrix in uint8 on the stick. Decoding of B sequences in parallel.

The logs of that day (`results\2026-11-28\`) give tokens a second: the tables of this section said words per second until 5 December 2026.

| Sequences | PC, float, one core | Stick, on this PC | Stick, on the author's Mac |
|---|---|---|---|
| 1 | 61.8 words/s | 52 | 61 |
| 8 | 252 | 275 | 333 |
| 32 | 471 | 564 | 666 |
| 128 | 554 | 1 070 | 1 308 |
| 256 | 620 | **1 471** | 1 815 |

The whole transformer in one program per token, which Google's compiler cannot produce: **186 words/s** over a 200-word story (4.33 ms of call to the chip, USB transport included, against 0.82 ms on the PC), **300** over 80 words, against 176.7 on the author's Mac. The conversation's memory comes back over USB at every token, hence the gap.

An excerpt:

> Once upon a time, there was a little girl named Lily. She loved to play outside and pick flowers. One day, she saw a big, red strawberry in the garden. She wanted to eat it, but her mom told her not to touch it because it might be poison.

On a single sequence the stick does not beat a recent processor in float when every matrix has its own program: that is the author's finding too. Its interest is in parallel processing, and on a small host.

Other models fit as well, behind the same object:

| Model | Weight of the layers | Alone | In parallel |
|---|---|---|---|
| TinyStories-260K | 0.23 MB | 76 words/s | 3 850 (128) |
| TinyStories-42M, weights streamed over USB at every step | 25.3 MB | 8.5 words/s | 135 (32) |

Quality of the 15M on the chip: perplexity 2.22, against 1.94 in float; same word as the float model 85 % of the time. The detail and the checks are in [llm.md](llm.md).

## The hang of 28 November

`bench\catalog.py` launched `deeplab_cityscapes`: its activations do not fit on the chip, the compiler makes them come out (1.4 MB) and go back in, with six synchronization points, and 9 MB of input at every picture. tinycoral's runtime takes this case only by sending the transfers one by one, and one read never came back. The chip stopped answering control transfers; Google's stack could not load its delegate any more either. It is the hang the author documents, where only a replug helps. The stick then announced itself in boot mode.

Three lessons. `bench\catalog.py` now refuses these models without touching them, and stops at the first failure. The runtime's "one transfer at a time" path does not lay the hang marker: an error inside says nothing about the chip being hung. On the libusb path or on a Mac, would the same model hang too? Not tried. After a replug and a restart, the driver reset the chip and its witness program came back exactly.

## The port reset

The firmware stays in RAM: it needs a reset of the USB port to start. Three ways examined, none gets out without an administrator on this PC:

- `IOCTL_USB_HUB_CYCLE_PORT`: the hub's request that does what `pnputil /restart-device` does. The SDK's headers give it the code `0x220444`. The root hub refuses it ("device does not work"), whatever the way its handle is opened. In August, an attempt had used `0x220421`, which is not this request.
- The USB driver's "user" requests (`USBUSER_OP_RAW_RESET_PORT`): the SDK says they are "active only when the root hub is disabled". That cuts every device on that hub. Not tried.
- `libusb_reset_device` under WinUSB: only resets the pipes. Google's stack usually gets through with UsbDk, installed on this PC but silent on this version of Windows.

## 29 November 2026: what the 8 bits cost, and a decoding guide

Same PC, same stick. The model: a private one, trained with `train\` on a private French corpus (15M parameters, the shape of TinyStories-15M). 64 passages of its validation set, never trained on. Float loss 0.9869; on the stick 1.048; 1.0424 for the bit-exact model of the chip run on the processor (`coral\codegen\layer.py`).

**Where the 0.056 goes.** `train\quant_twin.py` puts the stick's arithmetic in float: every tensor on the grid the stick gives it. Its "everything" is the chip's number within 0.0004. One kind of tensor at a time:

| On 8-bit grids | Loss | Against float | Most likely token as the float model's |
|---|---|---|---|
| the weights | 0.9983 | +0.011 | 95.6 % |
| the residual stream between the layers | 1.0042 | +0.017 | 94.2 % |
| what passes between the matmuls | 1.0153 | +0.028 | 91.9 % |
| everything | 1.0428 | +0.056 | 89.5 % |
| among it: the p·v products | 0.9949 | +0.008 | 96.2 % |
| among it: the outputs of `wo` and `w2` | 0.9935 | +0.007 | 95.4 % |
| among it: the feed-forward | 0.9935 | +0.007 | 95.3 % |
| among it: the q·k products | 0.9904 | +0.004 | 96.9 % |
| among it: the norms | 0.9897 | +0.003 | 97.0 % |
| among it: the probabilities of the attention | 0.9875 | +0.001 | 99.3 % |

No single culprit: eight-bit probabilities cost nothing, the error is spread over the ordinary roundings. Only training under them can recover part of it (`train\qat.py`).

**Nine calibration sets, for the whole-model path.** tinycoral calibrates it on eight stories the float model writes (the minimum and maximum of every tensor). Bit-exact model on the processor, same 64 passages:

| What the float model is run on to find the ranges | Loss | Against float |
|---|---|---|
| 8 stories, seed 0 (what the stick uses) | 1.0424 | +0.0556 |
| 8 stories, seed 1 | 1.0475 | +0.0607 |
| 8 stories, seed 2 | 1.0406 | +0.0538 |
| 32 stories | 1.0488 | +0.0620 |
| 64 passages of the corpus | 1.0545 | +0.0677 |
| 256 passages of the corpus | 1.0617 | +0.0748 |
| 8 stories and 64 passages | 1.0512 | +0.0644 |
| 32 stories and 256 passages | 1.0577 | +0.0709 |
| 8 stories, every range cut at its 0.1 % and 99.9 % percentiles | 1.6300 | +0.6432 |

The seed matters for ±0.004; more material costs more than the few outliers it catches (real text has wider extremes than the model's own stories); cutting the ranges is a disaster. The default is the best of the nine.

**A decoding guide.** `TinyLM.generate(…, guide=…)`: at every step the guide sees the 256 best candidates and the text so far, and adds a penalty to each logit before the sample. The guide here holds a 130,000-word dictionary (the corpus's own lists, Lexique 382, Grammalecte, the words of the training targets) and forbids a tic of the corpus, a year, "de le", "à le", "des des", a word right after itself; a word being written that is no longer the beginning of a known word (three letters at least) costs 8 points. 368 texts (chapôs, sections, answers on plans the model proposed for 12 held-out keywords), the same random draws from one rule to the next:

| Rule | Unknown words per 100 | Texts without an unknown word | A word twice | Nats per token | Tokens/s in a batch of 48 |
|---|---|---|---|---|---|
| none, temperature 0.7 | 0.07 | 95.4 % | 1.1 % | 0.870 | 280 |
| the bans alone (the tic, a year, a word after itself) | 0.08 | 95.1 % | 1.1 % | 0.871 | 251 |
| bans + soft prefixes (4 points, 4 letters) | 0.02 | 98.9 % | 0.8 % | 0.870 | 217 |
| **bans + firm prefixes (8 points, 3 letters)** | **0.01** | **99.2 %** | 0.8 % | 0.870 | 225 |
| none, temperature 0.5 | 0.03 | 97.8 % | 0.3 % | 0.734 | 235 |
| bans + soft prefixes, temperature 0.5 | 0.01 | 99.5 % | 0.3 % | 0.737 | 232 |
| *the gold pages of the corpus, for reference* | *0.01* | *99.1 %* | *0.5 %* | | |

The likelihood of the texts under the float model does not move (0.870 nats per token with or without the rules at temperature 0.7): the guide does not trade meaning for spelling, it takes away the draws that were slips. Paired, 14 texts cleaned and none spoiled.

Through the public hook (the 256 best candidates looked over; the guide costs 0.04 ms a step), on the same 368 beginnings: without rules 92.7 % of the texts without an unknown word and 1.6 % with a word twice; with the rules 100 % and 0 %, at the same likelihood (0.870 against 0.866 nats per token) and the same speed (260 against 257 tokens/s); once the batch path ran in numpy, 99.2 to 99.5 % and 0 %. The eight pages of the test set, written again with the guide: 0.01 unknown word per 100 (0.10 before), 99.2 % of the 240 proposals without one (92.9 % before), none with a word twice (0.8 % before).

A lesson from the measure itself: its first version counted "de les intégrer", "de le tenir" as faults, which are a pronoun before a verb and correct French; the first experiment's "2.7 % of faulty constructions" was that, and its ban forbade correct phrases. The rule now looks at the next word's category in Lexique 382, and such faults are rare anyway: 0.3 % of the model's texts, 0 % of the gold pages. A measure of the language is only as good as its rules.

**Repeats.** The measure above did not see a text coming back to its own words. Counted on the gold pages of the corpus (a word of four letters or more that is not a tool word, seen again in the same text; by its five-letter root, so that a noun and its adjective count as one): 0.94 repeated words per 100 words, 0.12 within eight words of the first one. The model, the same count: 2.46 and 0.43. So one rule more in the guide: a candidate that starts or completes a word whose root is already in the text costs 1 point, 3 within eight words. 368 texts, the same draws:

| Guide | Repeated words per 100 | Within eight words | Texts without a near repeat | Texts without an unknown word | Nats per token | Tokens/s in a batch of 48 |
|---|---|---|---|---|---|---|
| *the gold pages of the corpus, for reference* | *0.94* | *0.12* | *91.9 %* | *99.1 %* | | |
| the rules above | 2.14 | 0.35 | 78.8 % | 99.5 % | 0.826 | 825 |
| + 0.5 point, 2 near | 1.78 | 0.26 | 83.7 % | 98.9 % | 0.828 | 767 |
| **+ 1 point, 3 near (kept)** | **1.69** | **0.22** | **85.9 %** | **98.9 %** | **0.828** | **771** |
| + 2 points, 5 near | 1.61 | 0.22 | 85.9 % | 98.6 % | 0.836 | 768 |
| + 3 points, 8 near | 1.44 | 0.14 | 91.0 % | 98.1 % | 0.876 | 765 |

37 % fewer near repeats, at no cost in likelihood, for 5 % of speed and two texts in 368 with an unknown word more. A harder penalty reaches the gold pages' count of near repeats, but the model then makes words up and its likelihood rises: what remains is the model's active vocabulary, not the decoding. Two things learned: a penalty growing with the number of occurrences changed nothing (1.69 to 1.68); the two new unknown words were dead ends ("la cachemir"), states where no continuation of the word is among the model's 256 best candidates, so closing it at -8 was the least bad choice. What a guide cannot fix, choosing among proposals can: on 100 blocks of four proposals, ranking them by likelihood made heavier with 0.05 nats per repeated word per 100 words, and putting off-topic, cut and unknown-word proposals last, brought the kept texts from 20 % to 5 % with a near repeat and from 2.07 to 0.95 repeated words per 100. Measure a fault on the corpus's own pages first: missing elisions ("de élastiques") showed no gap there (1.6 per 100 texts against 0.5 on 16 cases) and got no rule.

**The step of the batch path, and a leaner one.** `coral.runtime.run_executable` wrapped, the same model:

| Rows | Step at the 20th position | of which the chip | Step at the 200th position | of which the chip |
|---|---|---|---|---|
| 8 | 23.6 ms | 7.8 | 33.5 | 7.8 |
| 16 | 29.4 | 7.7 | 52.1 | 8.1 |
| 32 | 45.2 | 10.9 | 86.8 | 11.5 |
| 48 | 74.8 | 18.5 | 137.9 | 19.3 |
| 63 | 88.8 | 18.6 | 176.6 | 19.5 |
| 63, a classifier of 64 outputs instead of 32,000 | 35.4 | 18.0 | 130.2 | 19.6 |

The chip's part hardly moves (18 programs a step, 126 KB of instructions, 330 KB in, 550 KB out); the step was the processor's. `FusedNumpy` keeps the 18 programs and does the rest in numpy: the same loss on the stick (1.054 against 1.055 on 64 passages, 88.4 % against 88.3 % of the most likely tokens as the float model's), and 
| Rows | tinygrad, 20th position | numpy, 20th | tinygrad, 200th | numpy, 200th | Tokens/s added up over the rows, numpy (20th, then 200th) |
|---|---|---|---|---|---|
| 8 | 23.6 ms | 11.5 | 33.5 | 12.1 | 698, 662 |
| 16 | 29.4 | 12.1 | 52.1 | 14.0 | 1,324, 1,143 |
| 32 | 45.2 | 16.8 | 86.8 | 20.1 | 1,910, 1,595 |
| 48 | 74.8 | 25.6 | 137.9 | 31.9 | 1,872, 1,507 |
| 63 | 88.8 | 27.2 | 176.6 | 34.7 | 2,320, 1,815 |

The chip's share of a step goes from a fifth to two thirds: what is left to gain on the batch path is on the chip (18 programs a step, about 1 ms each whatever their size).

**Only the corpus's tokens.** The private French corpus uses 9,615 of the 32,000 tokens. With the list kept next to the checkpoint (`<name>.tokens.txt`), the classifier computes 9,615 logits instead of 32,000 on both paths. On the stick, same draws, same texts:

| | Whole vocabulary | The corpus's tokens |
|---|---|---|
| One prompt, a call at the 12th position | 2.95 ms | 2.57 ms |
| One prompt, a call at the 211th position | 6.16 ms | 5.64 ms |
| 8 stories in a batch, a step | 11.0 ms (729 tokens/s) | 9.8 ms (820) |
| 32 stories, a step | 16.9 ms (1,891 tokens/s) | 15.6 ms (2,053) |
| 63 stories, a step | 28.3 ms (2,225 tokens/s) | 26.8 ms (2,355) |
| Loss on 64 passages, one prompt / batches | 1.0293 / 1.0315 | 1.0287 / 1.0311 |

Five to fifteen per cent faster, nothing lost: the 0.006 % of the held-out pages' tokens that the corpus never saw are the only ones it can no longer predict.

**What a call of the whole-model path spends.** Measured on 29 November 2026 with the stick at 500 MHz, the call of one token split into the executable's time (USB and device) and the host's:

| Positions | Call | USB and device | Host |
|---|---|---|---|
| 12 | 2.85 ms | 2.17 | 0.66 |
| 24 | 3.01 | 2.26 | 0.76 |
| 61 | 3.05 | 2.51 | 0.60 |
| 111 | 4.00 | 3.20 | 0.77 |
| 161 | 5.14 | 4.16 | 0.92 |
| 211 | 5.91 | 4.91 | 1.00 |

The bytes sent are 318 KB at the 12th position and 1,097 KB at the 211th: from the 60th position on the link carries them at 243 MB/s and nothing else counts. The host's share is the classifier (0.34 ms) and small steps. What the instruction stream is made of is in [llm.md](llm.md#leads).

**Training under the 8 bits.** Measured on the private French model: 4 million tokens at a learning rate of 1e-5 falling to 1e-6 (a first run at 1e-4, the rate of a warm restart, damaged the model within a hundred steps and was stopped). The float model lost 0.010 (0.916 to 0.926 on the validation windows); the stick gained twice that. One prompt: 1.048 to 1.029 against float, the gap going from +0.061 to +0.033, the most likely token as the float model's from 89.4 to 90.4 %. Batches: 1.054 to 1.032, the gap from +0.068 to +0.035, 88.4 to 90.1 %. The twin says what moved: the weights +0.011 to +0.002, the residual stream +0.017 to +0.006, what passes between the matmuls +0.028 to +0.017. Two things to know. The run writes the ranges it trained under next to its checkpoint (`model.ranges.json`), and the stick reads them for the batch path: under ranges computed afresh on the new weights that path lost 1.119, one extreme value in a six-passage calibration widening one grid. And the float model is worth 0.010 less, which the ranking of proposals by likelihood sees.

**A bigger corpus by distillation, a pilot.** On a private French base, 500 subjects without a page judged good enough: a 27B model of the domain (the one that wrote the base's best pages) wrote 1,500 texts for them (an introduction, a section, a question and its answer each), 1,403 passed the filters, and the model was fine-tuned for 20 million tokens with these units at 30 copies among the corpus. Float losses, unit by unit:

| Checkpoint | Gold pages | The teacher's texts for 44 subjects held out of the training |
|---|---|---|
| Delivered model, before its 8-bit step | 0.9219 | 1.0384 |
| After the fine-tuning, last checkpoint | 0.9255 | 0.8765 |
| After the fine-tuning, average of the last checkpoints | 0.9246 | 0.8866 |

On the stick, after the 8-bit fine-tune at 1e-5: one prompt 1.0453 (last) and 1.0421 (average) against 1.0293 for the delivered model; batches 1.0397 and 1.0395 against 1.032; the same speed. Overlap of what the stick writes with the teacher's text for the same subject (ROUGE-L above chance, the score of a text written for another subject): introductions +2.1 (delivered model) to +4.3 and +4.9 on the 44 held-out subjects, sections +2.7 to +0.9 and +1.6, answers +7.4 to +8.8 and +7.8; on 44 subjects the model had read, introductions +1.3 to +2.4. Twelve test pages (4 subjects, 3 models): the same language quality (every kept block without an unknown word), a few more near repeats, longer texts (16 % of the generated texts cut at 160 tokens, 10 % for the delivered model). Not handed over: a 15M model takes the teacher's turn of phrase, not each subject's content. A pass on ten times more subjects is under way.

**Two more passes (30 November 2026).** Same teacher, same filters, same recipe (the last checkpoint, then the 8-bit fine-tune at 1e-5): 4,694 subjects (13,200 texts), then 7,449 (27,969 texts). The first was handed over on the owner's word; the second is measured, not handed over. Overlap with the teacher's text above chance, in ROUGE-L points, on 44 subjects kept out of every training and on 44 subjects the models had read:

| Subjects distilled | Kept out: introductions / sections / answers | Read: introductions / sections / answers |
|---|---|---|
| none (the model of 29 November) | +2.1 / +2.7 / +7.4 | +1.3 / +1.3 / +7.5 |
| 500 (the pilot) | +4.3 / +0.9 / +8.8 | +2.4 / +1.7 / +8.7 |
| 4,694 | +3.5 / +2.9 / +8.4 | +3.0 / +1.1 / +9.4 |
| 7,449 | +5.5 / +2.3 / +9.5 | +3.7 / +2.5 / +8.2 |

What it costs elsewhere, in nats (lower is better), for none, 4,694 and 7,449 subjects: the float model on the validation windows 0.9263, 0.9276, 0.9313; on the stick one prompt 1.0293, 1.0407, 1.0413; batches over 16 passages 1.032, 1.0522, 1.0683. The same speed. The language holds: 99.6 % of the texts without an unknown word (99.8 % for the model of 29 November), 1.5 near repeats per 100 words (1.7); the distilled models write longer: 22 % of the texts cut at 160 tokens, against 10 %. Doubling the subjects gained 3.6, 1.2 and 1.9 ROUGE-L points on the kept-out subjects for 0.004 nats. A pass on all 26,990 subjects is being generated.

## 30 November 2026: the processor's work between two calls

Same PC, same stick. Two measures on the private French model of the shape of TinyStories-15M (texts of 200 tokens, temperature 0.7, top-k 40), one on TinyStories-15M itself.

**A step of the batch path** (the lean one: the chip's three programs a layer, numpy in between), timed line by line:

| Rows | Positions | A step | The chip's 18 calls | The processor |
|---|---|---|---|---|
| 4 | 12 to 41 | 9.7 ms | 8.0 ms (83 %) | 1.6 ms |
| 4 | 120 to 149 | 9.8 ms | 8.0 ms (82 %) | 1.8 ms: the attention's scores 0.35, the classifier 0.6 |
| 16 | 12 to 41 | 10.1 ms | 8.1 ms (80 %) | 2.0 ms |
| 16 | 120 to 149 | 11.7 ms | 8.2 ms (70 %) | 3.5 ms: scores 1.1 (K is recopied at every layer, the conversation's memory being stored position by position), the mixing 0.7, the classifier 0.8 |

The chip's share does not depend on the number of rows: a batch gains from its rows until the processor's share meets it. Without a guide, 1,408 tokens/s over 16 rows, 408 over 4.

**The sample without a guide** sorted the whole vocabulary and drew a noise for every token: on the whole-model path, 0.57 ms of a 4.09 ms step at the 200th token. `TinyLM.pick` takes the best k by `argpartition` and draws k noises (same law; with a given seed, no longer the same token). Measured in alternation on TinyStories-15M (temperature 0.8, top-k 40): 224 → 272 tokens/s over 110 tokens (+21 %), 204 → 232 over 200 (+14 %); on the private model (temperature 0.7): 245 → 284.

**Waiting for the stick.** On Windows the thread submits a block's transfers, then sleeps on the events until the stick answers. One call of the lean batch path is 376 us: 64 to send, 173 asleep (2.9 wake-ups), the rest to collect. Waiting by polling for up to 200 us instead (`CORAL_SPIN`, the default): 332 us, and the core stays warm for the numpy in between. Measured before and after on the private model (200 tokens, temperature 0.7): 4 rows without a guide 398 → 472 tokens/s, with the vectorized guide 363 → 420; 16 rows 1,303 → 1,483 and 1,111 → 1,159; the whole-model path +3 %. The texts are the same. Raising the thread's priority gave 4 % on its own and nothing with the polling.

**A guide** looks 256 candidates over at every step, and its cost is paid once per row. On the private model it cost 0.44 to 0.63 ms a call (twice its time in a tight loop: the caches are cold after the USB wait): 16 % of a step on the whole-model path, 40 % of a 16-row step. The same penalties, computed by operations over all the candidates at once instead of a loop over them (checked token for token against the first version): 0.18 to 0.27 ms, 27 % more tokens over 16 rows, 11 % over 4, 9 to 10 % on the whole-model path. With it, 16 rows write at 1,111 tokens/s with a guide, 1,408 without.

Left: the conversation's memory stored transposed would spare K's copy (about 1 ms of a 16-row step at the 150th position); the chip's 8 ms are tinycoral's generator, and the section below says what one program per layer is worth and what blocks it.

## 30 November 2026: one program per layer

Same PC, same stick, the private French model.

**The layer as one program, written for Google's compiler.** tinycoral's generator emits the matmuls and leaves the rest of the layer to the host: the additions, the norms, the activation. Google's `edgetpu_compiler` (its Linux binary in a Docker container; `tinycoral/tools/compiler.py` runs it and keeps the result by content) maps a whole layer once it is written as a quantized TFLite model in "conv form": every matmul a 1×1 `CONV_2D` over an image of the M positions ([1, H, W, C]; 16 rows: 4×4), the residual by `ADD`, the norm by `L2_NORMALIZATION` (its output scale is forced to 1/128, so the norm's weight comes by a `MUL` with a constant), the activation by `LOGISTIC` and two `MUL`, and the next layer's q, k, v at the end. The program takes the attention's result and the residual, and gives q, k, v and the residual back, which the host hands to the next program as it is. One layer: 18 to 20 KB of instructions, 1.05 MB of parameters, every operation "Mapped", 1.5 s to compile.

**Exact.** On the stick, eleven intermediate results of the program are identical, bit for bit, to a numpy emulation of the quantized graph.

**What it costs.** The whole model on the stick (the q, k, v of the first layer on the host), the 16 validation passages at 16 rows: 1.1116 against 1.0522 for the three-program path (perplexity +6 %), 86 % of the most likely tokens the same. The emulation, which reproduces the stick (+0.053 against +0.059), places the cost in the residual stream: 8 bits for tensors whose extremes are twenty to fifty times their mean. Their ranges were the maximum of each tensor over 300 passages; at the 99.995th percentile of the same passages, the model being evaluated on others: 1.0421 against 1.0244 for the three-program path, +0.018.

**Not faster yet, and blocked for this compiler.** A program's call takes 0.68 ms against 1.31 ms for the three it replaces, and a step would go from 18 calls to 6. But models compiled separately all put their parameters at address 0 of the chip's weight memory: each upload erases the one before (checked on the stick). Moving that address (the executables say where it is: a 32-bit field, the same in the loading and in the execution program) cannot hold six programs either: the weight memory is 16 tiles of 512 KiB, and the compiler cuts a 1 MB program into pieces of about 250 KiB on three or four tiles, every program compiled alone on the same tiles; six would need twenty of them. The way left is tinycoral's own generator, which places the pieces of today's eighteen blocks where it wants. It already has every operation of the layer in batch form except two: the convs, the FFN with its activation (`LOGISTIC`, `MUL`), and, verified on the device for one row, the residual's `ADD` and the L2 norm (`train` docs: `tinycoral\docs\isa\codegen_eltops.md`); what remains is to chain them over the rows of a batch in one program and to plan six of them. Until then an exact measurement sends a layer's weights again before each of its calls: 38 ms a step.

**What this compiler does not do** (version 14.1): leave an operation to the host between two layers ("More than one subgraph is not supported"), so one model gives one program; of a model with several subgraphs it compiles the first only; an unknown custom operation is refused; int16 tensors make the model "not quantized".

**The way left, done the same evening: tinycoral's own generator.** `coral/codegen/fused_layer.py` builds the same program without the compiler: every instruction from tinycoral's encoders, and the place of the weights decided by a plan of ours (six layers on 13 tiles; the matmuls whose last 64-output group is padded stay below 256 KiB in their tile). Byte for byte the compiler's for 16 to 256 rows (101 programs in the acceptance test, 96 more while fitting it). On the stick, with the user present: the six programs loaded once (6.04 MB in 17 ms) give the compiler's own bytes for every layer, in three orders of execution, with two calibrations of the residual's ranges: 48 checks of 48, no hang. The chip's part of a step goes from 8.1 ms (eighteen calls) to 4.4 ms (six).

**In the batch path** (`llm_reborn.FusedLayers`, `TinyLM(layers=True)`, `--layers` in the servers; off by default). The residual stream crosses the link in 8 bits, so the checkpoint needs the ranges of its residual tensors: `train\residual_ranges.py` measures them on text of the model's domain, at a percentile of |value|. That percentile matters more than expected, and differs between two fine-tunes of the same base. In emulation, on the model of the morning: the maximum costs +0.066 nats, the 99.995th percentile +0.018. On the model of the evening: the maximum +0.61, the 99.995th +0.13, the 99.99th +0.038, the 99.992nd +0.10: a narrow optimum, since between 0.005 % and 0.01 % of the values sit the outliers that carry meaning. Ranges read on each side apart do no better.

Measured on the stick with the model of the evening, its ranges at the 99.99th percentile:

| | Three programs a layer | One program a layer |
|---|---|---|
| 64 validation passages, 16 rows | 1.0383 nats | 1.0626 (+0.024, perplexity +2.5 %) |
| A step at the 150th position, 16 rows | 12.47 ms (1,283 tokens/s) | 9.91 ms (**+26 %**) |
| A step at the 150th position, 4 rows | 9.69 ms (413 tokens/s) | 7.23 ms (**+34 %**) |
| With a guide, 2 rows of 90 tokens | 197 tokens/s | 267 (+35 %) |
| Overlap with the teacher's text above chance, 44 kept-out subjects: introductions / sections / answers | +5.5 / +2.3 / +9.5 | +3.2 / +3.2 / +9.5 |
| Near repeats per 100 words | 1.50 | 2.78 |
| Texts cut at 160 tokens | 21.6 % | 35.8 % |

The loss says +0.024; what the page writes says more: about half of the day's gain in retention is handed back, and the near repeats double. So it stays an option. To have the speed and the pertinence, the model has to be fine-tuned under these quantizations too (the residual stream in 8 bits inside the float twin): done the same evening, next paragraph.

**Fine-tuned under these quantizations (the same evening: 4 million tokens at 1e-5).** The float twin gained that path: every tensor the program sees, on its 8-bit grid. On the stick, the same 64 passages at 16 rows: 1.0488 against 1.0626 before the fine-tune, and 1.0383 for the three-program path: more than half of the gap closed, perplexity 2.85 against 2.82. What the page writes lost the fused mode's defects: near repeats 1.50 per 100 words (2.78; the three-program path 1.50), texts cut at 160 tokens 18.8 % (35.8 %; 21.6 %), the overlap with the teacher's text within the noise (+3.9 / +2.9 / +10.1 against +5.5 / +2.3 / +9.5). Same speed (+31 % over 16 rows, +49 % over 4). The same weights under the three-program path: 1.1880: a model fine-tuned for one path is worth nothing under the other. A lesson about measures: the fine-tune's own validation, 32 windows taken anywhere in the text, said the quantized loss had fallen by 0.078; on rows that start where a document does, as the page's do, it fell by 0.012 (twin) and 0.014 (stick). Windows that start in the middle of a text carry a quantization gap twice as large, and they are not the page's regime. `train\qat.py --depuis-debut` trains and validates where a document starts.

**Two more rounds the same night, and what a fine-tuned checkpoint carries.** From that model, 8 million tokens more on rows that start where a document does: on the stick 1.0443 fused (v7b standard 1.0383), a step 10.14 ms (+28 %), the overlap with the teacher's text +4.4 / +2.2 / +9.0: better on the loss, but the texts no longer stop (36 to 39 % cut at 160 tokens, 18.8 % after one round): not a candidate. Its float model had gone from 1.007 to 1.099: the weights had moved onto the grids. A third round from the start, one batch in two through the model itself (`--paths layers,float`), keeps the float model (1.004) and teaches the grids nothing (1.063 fused, as without any fine-tune). The float twin on the same 64 rows:

| Checkpoint | Float | One prompt | Three programs a layer | One program a layer |
|---|---|---|---|---|
| Before | 1.0072 | 1.0404 | 1.0399 | 1.0660 |
| 4 million tokens, one program a layer | 1.0312 | 1.1101 | 1.0437 | 1.0536 |
| 12 million | 1.0991 | 1.2173 | 1.0310 | 1.0398 |
| 8 million, half of them float | 1.0044 | 1.0738 | 1.0406 | 1.0630 |

A checkpoint fine-tuned for one path goes with that path (on the stick, the first of them: 1.049 with one program a layer, 1.188 with three). So `qat.py --paths layers` leaves an empty `<stem>.layers` file next to its checkpoint, and every `TinyLM` (the page, the api, the tools) takes that path by default; `--three-programs` on the servers refuses it. One program a layer with the first fine-tune: +31 % over 16 rows, texts cut 18.8 % against 21.6 % for three programs, repeats 1.50 per 100 words as before; the page keeps three programs until its long-run endurance is measured.

**Measured since (1 December).** Endurance: 30 minutes of continuous pages through the server in that mode, 383 requests, 373 222 tokens, no error, the same speed at the end as at the start (-2 %). Retention on a larger sample, 150 subjects seen in training, three forms, two variants each (900 texts a model): overlap with the teacher's text above chance, introductions / sections / answers; then repeats per 100 words and texts cut at 160 tokens:

| | Three programs: the model of the evening | Three programs: 80 million tokens more, last checkpoint | Three programs: 80 million more, average of the last eight | One program a layer: the evening's model, fine-tuned | One program a layer: 80 million more, fine-tuned |
|---|---|---|---|---|---|
| 150 subjects | +3.3 / +3.3 / +8.6 | +3.9 / +3.7 / +8.7 | +3.0 / +2.9 / +8.7 | (44 subjects: +3.9 / +2.9 / +10.1) | +3.4 / +2.0 / +8.6 |
| repeats / cut | 1.57 / 23.0 % | 1.61 / 25.9 % | 1.49 / 24.3 % | (1.50 / 18.8 %) | 1.48 / 23.2 % |

Four candidates within a point of each other, where the chance level itself moves by a point between two measures: 80 million tokens more (54 000 distilled pages) brought nothing measurable on the stick, and the one-program path, once the model is fine-tuned for it, costs nothing in what the page writes. Its cost is 0.010 nats on the validation passages (+1 % perplexity) for +16 to +31 % over 16 rows and +32 to +49 % over 4. So the private model delivered since then is the evening's, fine-tuned for that path, with its `<stem>.layers` file: the page, the api and the tools take the path by default, and the single-prompt chat keeps the previous checkpoint, which is better there (1.040 against 1.110).

## 1 December 2026: the training on a rented GPU

`train\train_model.py` and `train\qat.py` run on a CUDA card (`--device cuda`, the default when there is one), the recipe unchanged. A 15M model is a small load for a card, but its vocabulary projection is not (32,000 outputs at every position): the card's speed counts. The same run, from TinyStories-15M on a private corpus of 65 M tokens, on the processor of this PC and on a T4 rented by the hour (Colab):

| | 16-core processor, bfloat16 | T4, bfloat16 emulated | T4, float16 |
|---|---|---|---|
| tokens/s | 5,300 to 6,400 | 16,600 | 55,000 to 60,000 |
| 220 million tokens | 10 h | 3 h 40 | 1 h 08 |

**How the port was checked.** On the processor, the ported trainer gives the numbers of before digit for digit (10.028, 8.484, 7.371, 6.270, 5.484 at steps 10 to 50, validation 5.406). A card cannot be checked that way, since the trained losses move with the arithmetic alone: 0.04 on the validation between 8 and 30 threads of one processor, 0.14 between two float16 runs whose gradient scaler skips different first steps. What does not move is the validation loss before the first step, which the journal and `val.tsv` now begin with: 11.6454 on the processor, 11.6456 on the T4 in emulated bfloat16, 11.6473 in float16, 11.6453 on a machine of two cores. That fixed point is what a rehearsal of 50 steps is judged on, before a rented machine is trusted with a long run. Then the run itself: the card's validation stayed within 0.01 of the processor's the whole way (1.112 against 1.115 at step 4,100) and ended at 1.014.

A trap on the way: `torch.cuda.is_bf16_supported()` answers yes on a T4, where bfloat16 is only emulated, 3.5 times slower than float16. The trainer keeps float16 on such cards, with a gradient scaler, and its first steps are slower (42,000 tokens/s at step 10 on a run that settled at 60,000): a card is judged on its last printed rate.

**What a session costs.** Everything that is not the stick's own measure can leave this PC: the tokens compressed five to one (34 MB for 194 million) and verified by their sha256 once mounted, TinyStories' weights fetched by the machine from Hugging Face, 35 s of uploads at 2.5 MB/s, the checkpoints back at 2 to 8 MB/s. On the T4: the rehearsal 2 min, the pretraining 68, the fine-tune on 40 million tokens 12.7, the fused fine-tune (4 million tokens) 4.5 at 24,000 tokens/s; 90 minutes in all, 1.9 units at 1.24 the hour, where the processor would have worked 12 h 30. Two lessons, paid 1.5 units: a lost connection is not a dead machine (the first run was closed at 93 % of its pretraining by a chain that took one for the other), and a long stage's result leaves the rented machine as soon as it exists.

## 1 December 2026: a corpus sorted by editorial rules

The editorial rules of a production team (the length window of each part, agreements found with a lexicon of 382 000 forms, a corrector), applied read only to the 19 121 pages of a private base, weigh every page: none of the certain faults, 5 or 4; soft faults only, 3 or 2; a hard fault or the corrector's mark, 0. The pages the 15M model wrote were 25 % publishable by those rules, and 4 to 6 % of its texts carried a certain agreement fault. Two candidates came out of the sorted corpus (65 M tokens, against 86 M for the unsorted one plus its distilled pages), each fine-tuned for the one-program-a-layer path and measured on the stick:

| | The delivered model (unsorted corpus) | 40 million tokens on the sorted corpus, from the model before its fine-tune | The whole training redone on the sorted corpus (220 M, then 40 M) |
|---|---|---|---|
| Loss on the stick, 64 passages never trained on | 1.0488 | 1.0513 | 1.0935 |
| Overlap with the teacher's text above chance, 150 subjects (introductions / sections / answers) | +3.5 / +2.7 / +9.1 | +4.3 / +3.0 / +9.1 | +3.0 / +2.3 / +7.8 |
| Texts with a certain agreement fault, 900 texts | 4.0 % | 5.2 % | 2.7 % |
| Texts cut at 160 tokens | 21.0 % | 23.0 % | 23.1 % |
| Pages publishable by the rules | 25 % | 25 % | not measured |

Reading: sorting the corpus costs more than it gives. Removing the faulty pages removes diversity too: the third candidate writes fewer faulty agreements (2.7 % against 4.0 %) but knows the language less well (+0.045 nats, and the teacher's content retained a little less in every form), and the second changes nothing. Neither was delivered. What it suggests for a corpus of this size (tens of millions of tokens): when a fault is certain and its correction deterministic, correct the text rather than throw the page away; when it is not, the writer's ranking by the rules costs no likelihood.
**The writer, instead of the corpus.** The page writer of the private model (proposals in batches on the stick, ranked by the float model's likelihood) wrote pages of which 25 % passed a production team's editorial rules. What failed: grammar faults that only a checker sees (6 pages of 8), a section of 79 words under a window of 80 (4 of 8), a generic heading (2), "souvent" four times (1). Four changes, none of them in the model. Every proposal goes through LanguageTool before the ranking, and a grammar fault ranks it after the clean ones. The length windows are the rules' exact ones, and a page keeps 3 to 5 sections that are all inside their window when there are enough of them. The rules' generic headings are left out of the plan, replaced from the model's other plans. The proposal kept is corrected by LanguageTool's suggestions, and only when the float model finds the corrected text as likely as the original. On the same 8 keywords, scored with the rules' thresholds, their regular expressions and their LanguageTool settings (without Grammalecte): 8 pages of 8 without any fault against 1, 8 publishable against 3; about 80 s a page instead of 32 (6 proposals a block instead of 4, and 48 passages through LanguageTool). One guard learned on the way: the lexicon of the rules raises 3,537 determiner-noun alarms in the corpus, most of them wrong about the trade's loanwords ("du peps", "le silicone", "un doudou"); a dictionary of the gender each noun carries in the corpus itself (10,792 nouns) decides instead, and the writer never corrects "le silicone".

## 3 December 2026: a French model trained from nothing

Same PC, same stick. The goal: a model that runs on the stick and speaks French, trained on open data only, so that it can be given away — and a recipe anybody can repeat on a rented card.

**A French vocabulary.** Llama-2's was learned on English: on French text it spends 1.851 tokens a word. `train\train_tokenizer.py` learns a byte-level BPE on your text, with Llama-2's conventions (a space at the head of a piece, digits apart, rare characters falling back to their bytes), and writes it twice: `tokenizer.json` for the fast tokenizer, `tokenizer.bin` for the stick. Learned on 100 MB of the French shard of `allenai/c4`, 16,384 pieces spend 1.439 on the same 300 French pages kept out of a private corpus: 22 % fewer tokens, so 28 % more text in the 256 of the context, and a classifier twice as small to train. Two traps on the way: without a space at the head of pieces and without a cap on the alphabet, a first vocabulary merged across spaces and gained only 2 %; and the trainer now checks, on a hundred texts of the corpus, that both files give the same tokens — `train\check_model.py` at every push.

**On a rented A100.** Everything in one session, the files back on this PC with their SHA-256 checked:

| Step | Tokens | Duration |
|---|---|---|
| One train shard of FineWeb-2 (`fra_Latn`) into tokens, streamed, cut into passages of 950 characters | 300 million | 2.4 min |
| **fr-base-16k**, from random weights | 800 million | 18.7 min at 870,000 tokens/s |
| `btecsec/tinystories-fr` into tokens (stories of at most 250 tokens) | 2.9 million | 0.8 min |
| **TinyStories-FR-11M**, from fr-base-16k | 50 million | 1.7 min |
| Under the 8 bits of the one-program-a-layer path (`train\qat.py --paths layers`) | 4 million | 1.6 min at 67,000 tokens/s |

25 minutes from the shard to the two checkpoints. The speed comes from the vocabulary (16,384 outputs at the classifier instead of 32,000: a T4 ran at 55,000 to 60,000 tokens/s with Llama-2's, 1 December) and from `--compile`, the forward pass wrapped in `torch.compile`. Validation: 3.674 nats a token for the base on 2 million tokens of the test shard, 1.804 for TinyStories-FR-11M on 806 held-out stories (the last checkpoints, before their average).

**On the stick** (temperature 0.8, top-k 40, no decoding guide). Loss on 64 stories of the validation split of TinyStories-fr (11,690 tokens), in nats a token:

| Checkpoint | Float, on the processor | One prompt: the whole transformer on the chip | 16 prompts, three programs a layer | 16 prompts, one program a layer |
|---|---|---|---|---|
| fr-base-16k | 3.384 | 3.443 | — | — |
| TinyStories-FR-11M | 1.647 | 1.696 | 1.676 | — |
| TinyStories-FR-11M-layers | 1.656 | 1.698 | — | 1.689 |

The float twin of the stick's arithmetic gives the same losses within 0.007 (1.6894 against 1.6962 on one prompt; 1.6756 against 1.6756 and 1.6893 against 1.6890 in batches). The 8 bits cost 0.049 nats a token on one prompt and 0.029 on batches, no checkpoint having been fine-tuned for that path; the fine-tune for one program a layer costs 0.013 in batches against the other path (1.676 to 1.689). fr-base-16k has never read a story from this set: the 50 million tokens of stories took it from 3.443 to 1.696.

Speeds, over whole generations with the reading of the prompt included, four beginnings of stories and 160 new tokens at most (words a second, tokens a second in brackets):

| | 1 prompt | 4 prompts | 8 prompts |
|---|---|---|---|
| TinyStories-FR-11M | 184 (245) | 269 (337) | 493 (638) |
| TinyStories-FR-11M-layers | 184 (256) | 429 (539) | **682** (864) |
| TinyStories-FR-11M-layers, its `tokens.txt` of 7,955 tokens at the classifier | — | 462 (596) | **781** (996) |

Measured again on 5 December 2026, on the merged `main`, one beginning ("Il était une fois") and 200 new tokens at most, the median of two runs (one prompt: the chip path, the median of a session of alternating runs):

| | 1 prompt | 4 prompts | 8 prompts |
|---|---|---|---|
| TinyStories-FR-11M | 306 (402) | 326 (413) | 607 (785) |
| TinyStories-FR-11M-layers | 306 (402) | 436 (555) | 797 (1,016) |
| TinyStories-FR-11M-layers, its `tokens.txt` at the classifier | — | 556 (732) | **1,015** (1,311) |

A step at the 150th position: 13.66 ms for 16 rows with three programs a layer, 10.75 with one; 9.25 ms for 4 rows, then 6.72. On one prompt the whole transformer is on the chip: the two checkpoints go at the same speed. With the list of tokens the classifier loses nothing measurable (1.685 against 1.689; 4 targets out of 11,690 were outside the list).

Reading: the French vocabulary makes the words — 1.25 to 1.39 tokens a word in these stories, so 245 tokens/s give 184 words/s. One program a layer, with its 4 million tokens of fine-tune, gives 38 % more words over eight prompts for 0.013 nats. The model has 10.7 million parameters (4.7 million of them in the embedding table) and writes what it is: a teller of TinyStories in French, which repeats itself and whose logic wanders — asked about photosynthesis, it ends with a moral. It is on Hugging Face ([Arnaud7513/TinyStories-FR-11M](https://huggingface.co/Arnaud7513/TinyStories-FR-11M), fetched by `get_models.py --fr`) with the base it comes from, for anybody to start a French model of their own.

## 4 December 2026: every output of the Edge TPU operation against Google's runtime

`bench\official_reference.py` runs pycoral's 14 models that have one Edge TPU operation twice, on the same input bytes (its parrot picture resized to each model's input): here, and with Google's runtime (libedgetpu 2021 in its own Python 3.9, kept on the PC). The outputs compared are the operation's own — each model is copied with them as its graph outputs — so that what the host does afterwards (a postprocess, an arg max) cannot hide a difference. Each model runs as the first program after a reset on both sides; a signed tensor's bytes differ by 0x80, the chip's being unsigned.

| Model | Outputs compared | Bytes | Identical |
|---|---|---|---|
| MobileNet v2 224 (iNat plants, iNat birds, ImageNet), EfficientNet-EdgeTPU S and M, MobileNet v1 embedding extractor and L2-norm | 1 each | 7,118 | yes |
| SSD MobileNet v2 COCO 300, SSD MobileNet v2 faces 320 | box encodings, class scores | 194,319 | yes |
| MobileDet SSD 320 (int8) | box encodings, class scores | 193,230 | yes |
| DeepLab v3 MobileNet v2 (PASCAL, 1 of its 2 feature maps), DeepLab Cityscapes | 1 each | 299,475 | yes |
| EfficientDet-Lite0 320 (int8) | 4 of its 6 | 1,721,250 | yes |
| The traffic model (an image, two LSTM states) | box encodings, class scores, the two new states | 256,000 | yes |
| All | | **2,672,392** | **every byte** |

What the first run of the comparison showed:

- The traffic model differed in 24 % of its box encodings, by one step. `Program.run_bytes()` handed one buffer to a program whose three input hints all say offset 0: the chip read the first 20,480 bytes of the picture as each LSTM state. The other inputs of a model are now left at their zero point (`others=` gives them).
- MobileDet answers one way the first time it runs after a reset and another way from then on — 1,234 of its 8,136 box bytes, by 4 at most; 5,453 of its 185,094 score bytes, by 8 — and a third way after other programs have run: it reads chip memory before writing it. Google's runtime does the same, run for run; here, the same at 250 and 500 MHz.

`bench\postprocess.py` gives host_graph's TFLite_Detection_PostProcess the official kernel's answer (litert runs the operator, reduced to a model of its own) on the same bytes: the traffic model, SSD MobileNet v2 and MobileDet, one picture and 40 random draws each, 8-bit and float inputs alike. Before, the boxes were bounded to the picture before the suppression, and from the 17th detection on a few differed; now every count, class, score and corner is the kernel's — the corners host_graph reports bounded, where the kernel's leave the picture.

## 4 December 2026: what the scalar core costs, and the attention's softmax up to 3.3 times shorter

The attention's softmax runs on the chip's scalar core, one score at a time, in the sequence edgetpu_compiler emits for it (`softmax_words_seq`): 51 bundles a score, in three passes over each row. `bench\scalar_cost.py` measures what that core costs, with small programs of ours (the host's 256 bytes brought to scalar memory, then scalar loops), so that a shorter sequence could be written from facts:

| On the scalar core, at 500 MHz | Measured |
|---|---|
| A bundle in a 0x23 loop | 4.0 ns, an ALU operation, a load, a store or the special unit's alike; 2.2 ns for the loop itself |
| A word outside a loop, a NOP or a working one | about 50 ns while the stick is being fed: 16 bytes at the bus's 300 MB/s, the stream's rate and not the core's (`bench\scalar_cost.py straight`: 8,192 NOPs in a row 52.6 ns each, as many additions 53.8, as many products and sums 41.8, the spread being the drift of one call); nothing measurable once it is on the stick: 8,192 NOPs sent ahead of the input make the same call as none |
| An ALU result | right in the next bundle |
| A loaded register | right 2 bundles after its load: 1 NOP |
| The special unit's result | right 3 bundles after its instruction: 2 NOPs |
| A bundle holding an ALU operation and a load, a store or the unit's | both run, at the price of one |
| A fence with nothing to drain | reset17 13 ns beyond a NOP, a drain 6 ns, a scsync 50 ns, a signal fence 484 ns |
| exp2, 4,096 values | 51 bit-identical to numpy's float32, the others at most 57 ulp off: a relative error of 4.8e-6 at most (18 bits kept), 1.35e-6 on average |
| recip, 4,096 values | 20 bit-identical, at most 186 ulp off: 1.6e-5 at most (16 bits), 5.2e-6 on average |
| i2f, fmul, fmax | exact, 4,096 of 4,096 |
| f2i | rounds half to even |

`softmax_words` (`coral\codegen\attention.py`) keeps the compiler's float32 operations and their order, so `eltops.softmax_ref` stays its bit model, and does the same work in 15 bundles a score: two scores at a time, a load riding with an arithmetic operation, a store with the sum that follows it. The largest is taken over the raw bytes (i2f is exact and keeps their order) and dequantized once: 3 bundles. Each exponential is stored over its score and summed in order: 8. The probability is made from the stored exponential instead of a second exponential: 4.

| 6 rows | 16 positions | 64 positions | 256 positions |
|---|---|---|---|
| One softmax, the compiler's sequence | 26.5 µs | 86.2 µs | 323.5 µs |
| One softmax, `softmax_words` | 11.2 µs | 29.7 µs | 98.5 µs |
| The whole attention program, o to the host, the compiler's sequence | 344 µs | 472 µs | 1286 µs |
| The whole attention program, `softmax_words` | 299 µs | 440 µs | 1065 µs |

The p words are the compiler's sequence's at every count of positions from 1 to 256 (`bench\scalar_cost3.py words`: 24 sizes, Gaussian bytes and uniform ones), and o is the same. `coral.isa.scalar_core.run`, the interpreter, takes the latencies as measured; the tests run both sequences through it at the stick's latencies and find the same p at 71 sizes.

What the measurements corrected:

- p was four copies of its byte, so that the p·V multiplication found it on every lane of its word; with p in the low byte alone the product is the same (o identical at 16, 64 and 256 positions).
- The special unit reads `s[unk_3]` and writes `s[vs_reg_w]`: 4,096 values through each layout give the answer of `unk_3`. The compiler writes the same register in both.
- The 4 NOPs after each load and the NOP after each exponential are more than the core needs: 1 and 2.

On the whole model (TinyStories-15M, the chip path with the conversation's memory kept; `bench\scalar_cost3.py model`), the outputs are the same position by position on 256 positions (x_out and every k'|v: not a byte differs) and a 172-token story is the same text.

| | The compiler's sequence | `softmax_words` |
|---|---|---|
| A call, no chunk sent ahead: average over 256 positions | 4.29 ms | 3.67 ms |
| the same, over the first 8 positions | 2.08 ms | 2.01 ms |
| the same, over the last 32 positions | 5.58 ms | 4.36 ms |
| The call as the story path makes it (its first instruction chunk sent ahead): average over a 172-token story | 2.64 ms | 2.35 ms |
| the same, over the last 32 tokens | 3.09 ms | 2.59 ms |
| The story | 273 tokens/s | 284 tokens/s |
| | 198 words/s | 206 words/s |

The story's speeds are the medians of 5 runs each, alternating, a process a run (265 to 286 against 275 to 304 tokens/s). From one session to the next the whole machine drifts by 7 %, so runs of one session only compare. A call of that story, with `softmax_words`, takes 1.74 ms on the stick (1.0 over its first positions, 2.1 over its last 32) and the host 1.54 ms between two calls, timed call by call; the step's own count, 2.35 and 0.85 to 0.9, gave the stick the 0.2 to 0.5 ms in which a thread is started to send the next program's chunk. The garbage collector takes nothing there (4 collections in a story, the same speed with it frozen or off). The page's model, TinyStories-FR-11M, on a 122-token story from a French prompt: 310 -> 334 tokens/s and 236 -> 249 words/s (medians of 2 runs each). A call gains less than the softmax alone does (1.15 of 1.35 ms on the 256th position without a chunk sent ahead, 0.5 of 0.9 around the 172nd with one): where the rest goes is the next measurement. A call still has 1.7 ms that do not depend on the length, and its scores and p.V grow with the length as the softmax used to (0.14 and 0.13 ms a layer at 256 positions).

Where the rest goes, measured on the way. A word of instruction already on the stick costs nothing: a program with 8,192 NOPs outside a loop answers in 0.20 ms when they arrived 0.2 ms before the input (0.17 without them) and in 0.58 ms when they arrive during the execution; after 20 ms of rest the same calls take 0.34 and 0.37: the stick wakes up. The whole program at 16 positions takes 2.05 ms without its first chunk sent ahead, 2.15 ms when it is sent right before the call, 1.52 ms when it arrived 5 ms before (at 8 positions 1.97, 2.23 and 1.42 ms; at 64, 3.18, 3.40 and 2.80). On the story path, timed call by call: the thread that sends the next chunk starts 0.3 ms after a call, its write lasts 0.87 ms (302 MB/s) and ends 0.2 ms before the next call, which waits for it 0.05 ms. So a call is 1.74 ms and the host 1.54, of which 0.2 to 0.5 in starting that thread, 0.3 to 0.55 in the classifier (37 MB through OpenBLAS) and 0.14 in the embedding's and rope's formulas. Sending the chunk from within the call, behind its words, was tried: the stick takes it behind a small program (15 calls, the same output), but behind the whole model's program the call never answered, and the stick had to be unplugged (13:36). The last layer with `softmax_words`, stage by stage: at 16 positions 0.10 ms for q, 0.12 for the projections, 0.15 for p.V, 0.25 for the end; at 256, 0.15 for the scores, 0.14 for the softmax, 0.19 for p.V, 0.11 for the gather.

The host's time, 5 December 2026. Three changes on the host, the stick seeing the same words in the same order: one thread a stick writes the chunks sent ahead (a thread started at every send cost 0.2 to 0.5 ms between two calls); the quantized embedding of a token and the rope of a position come out of tables made once instead of their formulas at every step (0.14 ms); OpenBLAS gets 8 threads for the classifier's matrix-vector product (37 MB: with every core it loses more waking them than they bring, 0.67 against 0.49 ms a call every 3 ms on 32 logical cores). Measured on the stick, the same stories with the old and the new code alternating in one session, a process a run, the texts identical (same SHA-1): TinyStories-15M, 172 tokens and 124 words, 3 runs each — 362, 347, 350 then 387, 388, 387 tokens/s (medians 350 -> 387, +10.6 %) and 262, 251, 253 then 280, 281, 281 words/s (253 -> 281, +11.1 %); TinyStories-FR-11M, 122 tokens and 92 words from a French prompt, 2 runs each — 379, 363 then 398, 406 tokens/s (371 -> 402, +8.4 %) and 288, 276 then 302, 309 words/s (282 -> 306, +8.3 %). Timed call by call on the 15M: the host between two calls 1.08 -> 0.74 ms (medians 1.05 -> 0.73); the call on the stick 1.64 -> 1.73 ms, perhaps because the next chunk's write begins sooner and meets more of the call. A short story of 64 tokens on the 15M: 431 tokens/s and 314 words/s (its positions are small). So a token of the 15M is now 1.73 ms on the stick and 0.74 on the host. The old code had measured 284 tokens/s on 4 December for that story and 334 for the French one: between the two sessions the whole machine moved by 23 % and 11 %, more than the 7 % seen before. Why was not sought (another job was on the processor on the 5th).

In parallel, 5 December 2026, on the merged `main`: whole runs, 200 tokens at most, the reading of the prompt included, one process a model. Tokens/s, and words/s over the same time. TinyStories-15M from "Once upon a time": 8 prompts 781 to 840 and 591 to 636 (three runs), 32 prompts 1,503 and 1,151 (one run), 128 prompts 1,910 to 1,980 and 1,427 to 1,479 (six runs in two sessions; 2,061 to 2,168 tokens/s step by step, 59 to 62 ms a step). TinyStories-42M: one prompt 10 and 8 (100 ms a step: its 25 MB of weights cross USB at every step), 32 prompts 114 to 125 and 85 to 93 (five runs, 239 to 270 ms a step). TinyStories-FR-11M from "Il était une fois", the median of two runs: with three programs a layer, 4 prompts 413 and 326, 8 prompts 785 and 607; with one program a layer, 555 and 436, 1,016 and 797; with one program a layer and the list of the checkpoint's tokens, 732 and 556, 1,311 and 1,015 (5.7 ms a step). Against 3 December, in words/s: the French model's 8 prompts 493 -> 607 with three programs a layer, 781 -> 1,015 with one and its tokens. Against 28 November, with that day's benchmark (`bench\llm_check.py`) run unchanged on the 5th, in tokens/s: the 15M 303 -> 443 on one prompt over 80 tokens and 831 -> 2,351 on 128 prompts (154 -> 54 ms a step); the 42M 8.5 -> 10.2 on one prompt and 135 -> 152 on 32 (237 -> 211 ms a step). A step of the 42M at 32 prompts grows with the position: 182 ms over its first 35 (103 on the stick in 187 programs, 79 on the host in tinygrad's kernels; 2 MB sent: its weights stay on the chip), 260 to 310 on average over a whole run. OpenBLAS at 32 threads instead of 8 was tried in alternation: the 42M's 32 prompts 118 to 125 tokens/s either way, the 15M's 128 prompts 2 % faster with 32, its 8 prompts the same.

The session that was to measure this left the stick without an answer (3:33): a story ends with the next program's first instruction chunk already on the stick, and the benchmark that followed, in the same process, put its own words behind it. `coral.runtime.flush` now finishes a program begun before any other word reaches the stick. The same script, unchanged, then ran from end to end, and after every story of these sessions the stick had a program begun.

A cache met on the way. The page keeps its programs in a file under a key that did not depend on the code: the key now takes the generator's sources and the softmax it is given (two softmaxes compared through one cache ran the same programs).

What a call costs, 5 December 2026, in the evening. The whole model's program called outside any story, the same inputs at every call, 27 positions from 1 to 256 and six ways (the chunk sent ahead as a story does, sent ahead and called at once, nothing sent ahead, and after 1, 5 or 20 ms of rest), 10 calls each, twice (the medians of the two passes agree to 0.05 ms; a script of mine, not in the repository). As the story path makes the call, its first chunk sent ahead and the host having spent its 0.74 ms elsewhere: 0.76 ms at 1 position, 0.84 at 8, 1.12 at 32, 1.51 at 64, 1.65 at 128, 1.86 at 172, 2.05 at 256. Inside the call, with the chunk at rest 1 ms before: the three inputs are accepted 0.21 to 0.26 ms after the call begins, the second chunk (49 to 103 KB) 0.22 to 0.25 ms later at 1 position and 1.13 to 1.15 at 256; the first output arrives 0.03 to 0.04 ms after it at 1 position (the chip had run all it had and waited for its instructions), 0.09 to 0.10 at 32, 0.16 at 64, and everything is finished 0.30 ms after it at 1 position and 0.67 at 256: the chip keeps pace with the instruction stream at small positions and is the limit beyond. In a story the call never waited for the chunk sent ahead (its write lasts 0.72 to 0.79 ms from the issue, and begins 0.74 ms before the call). The same call without its chunk sent ahead takes 1.35 ms at 1 position and 2.68 at 256; after 20 ms of rest 0.90 and 2.22 (the stick sleeps, as on the 4th). The control of that session, the device against the bit model over 64 calls: 61 identical; the three others differ the way the checks table of `docs\llm.md` says, from a softmax rounding (at 5 positions the k' | v of the fifth layer first, 47 bytes, then 371 in the sixth; at 14, x_out alone, 77 bytes).

The price of a transfer, 5 December 2026. Minimal programs made of the model's own blocks, an input in the 1-D layout and outputs from tile 0, timed call after call: one input and one output of 288 bytes 0.097 ms; a second output transfer 0.147, a fourth 0.225, the model's seven (x_out of 288 bytes, then 6 of 576) 0.411; one output of 5,504 bytes, the same bytes as these seven, 0.183; a second and a third input 0.243 instead of 0.109. A transfer is worth 40 to 50 µs whatever its size, and its bytes almost nothing.

One output block, 5 December 2026. The program now answers with one transfer: the q' | k' | v of every layer (Q, 5,184 bytes for six layers) sits right before x_out, the output DMA reads from there to the end of x_out (q' is dead once its attention is done, it goes for nothing) and the host cuts the block; the program lost 270 words. On the stick: one layer at 1 to 16 positions identical to the bit model, x_out and k' | v; the whole model over 96 positions, the programs of `main` then the new ones, identical to the byte at every position. The call outside a story: 0.53 ms at 1 position against 0.76 (another session), 0.63 against 0.84 at 8, 1.30 against 1.51 at 64, 1.84 against 2.05 at 256: 0.21 to 0.23 ms less at every position, the output arriving with the end. The stories, the two codes alternating in one session, a process a run, the same texts. TinyStories-15M from "Once upon a time" (172 tokens, 124 words), four runs each over two sessions: 387, 389, 373 and 372 tokens/s against 403, 416, 399 and 410, 280, 282, 270 and 269 words/s against 292, 301, 289 and 297, medians 380 -> 407 tokens/s and 275 -> 295 words/s; the call 1.72 to 1.75 ms -> 1.55 to 1.58, its first 0.89 to 1.17 -> 0.71 to 0.79, its last 32 tokens 2.01 to 2.06 -> 1.86 to 1.90; the host unchanged (0.71 to 0.84 ms between two calls in these sessions). TinyStories-FR-11M (122 tokens, 92 words), three runs each in one session, the order changed every other pair: 383, 397 and 399 tokens/s against 426, 437 and 441, 291, 301 and 303 words/s against 324, 332 and 335, medians 397 -> 437 tokens/s and 301 -> 332 words/s (a shorter story: its positions are smaller, and the 0.19 ms taken off the call weigh more); the call 1.75 to 1.80 ms -> 1.58 to 1.60. A first comparison that alternated the old and the new program call by call was wrong: the working buffers of one program overwrote the K and V rows of the other, which do not sit at the same addresses; two passes compare.


The inputs in one packet, 5 December 2026, at night. Each input of a program left in its own packet, with its 8-byte header. Google's driver (`libedgetpu`, `driver\usb\usb_driver.cc`, `GetCredits`) asks the chip for its credits before every transfer, three counters of 21 bits in units of 8 bytes: instructions, inputs, parameters. The input path is a byte ring, not a packet for each instruction. `coral.runtime._async_plan` now sends in one packet the inputs whose hints follow each other at contiguous offsets; a hole in the host buffer, an instruction, an output or two input tensors keep them apart (the compiled models of Google have one input each: their plans do not change). On the stick, from the smallest program up: two, then three inputs of 288 bytes read back from tile 0, identical with one packet or one each (three inputs and one output of 576 bytes: 0.221 -> 0.128 ms); the whole model over 96 positions, the same bytes out, the inputs accepted 0.04 to 0.10 ms sooner and the call 0.07 to 0.11 ms shorter at every position tried (that run had opened the stick at its default `high` clock instead of `max`: its calls are slower than the others of the day, both codes alike); then the programs whose inputs are the widest, a layer, the attention block and the composed attention at 64 positions (37 KB in one packet), and the whole model without its memory kept on the chip at 8, 64 and 256 positions (28 KB, 222 KB and 885 KB over thirteen inputs): identical to their bit models, 100 % of the bytes. The stories, the two codes alternating in one session, the same texts: TinyStories-15M 408 and 407 tokens/s against 427 and 439, 295 and 295 words/s against 309 and 318, the call 1.58 ms -> 1.50 and 1.51, its first 0.73 and 0.76 -> 0.65; TinyStories-FR-11M 436, 446 and 444 tokens/s against 459, 452 and 454, 331, 339 and 338 words/s against 350, 343 and 345, the call 1.60 to 1.63 ms -> 1.55. That session ran on an idle machine (the host 0.50 to 0.56 ms between two calls for the French model, 0.66 to 0.77 for the 15M): its absolute speeds are the highest seen, and compare within it only. With the model card's method on the same code (whole generations, temperature 0.8, four beginnings, 160 new tokens at most, the median of three runs): TinyStories-FR-11M one prompt 445 tokens/s and 360 words/s, 4 prompts 432 and 341, 8 prompts 820 and 643 with three programs a layer, 1,100 and 854 with one program a layer, 1,376 and 1,080 with one and its list of tokens. What remains on this side: the chip's own work at the large positions, and the 0.15 ms before the inputs are accepted.

The chunk sent ahead without a thread, 6 December 2026. First where the time of a token went, token by token, every step dated (scripts of mine, not in the repository). The call ends; 0.19 ms later the thread that writes the next program's first chunk begins (0.11 to wake it, 0.08 before its first word), its write lasts 0.69 ms, and the next call waits 0.21 ms a token for the end of it (170 of the 15M's 172 tokens). The request is now submitted by the caller and goes on by itself (`coral.usbwin.AsyncBatch` split into `begin()` and `end()`: `run()` is the two), the call that follows waits for it. Dated again: the submission leaves 0.10 to 0.12 ms after the call, and 0.08 of those are two caches missed at every token (one program a position, each used once a story: its plan 0.01 ms, its 311 KB of instructions wrapped again 0.07); `coral.runtime.prepare` makes them once at loading, with the rope of every position. The stories, the two codes alternating in one session, a process a run, the same texts. Without the thread: TinyStories-15M 424 and 432 tokens/s against 446 and 447 (307 and 313 words/s against 323 and 324), TinyStories-FR-11M 439, 446 and 458 against 478, 481 and 483 (333, 339 and 348 words/s against 364, 365 and 367). Then `prepare` against it: the 15M 442, 447 and 456 against 471, 475 and 441 (320, 324 and 330 words/s against 341, 344 and 319), the French model 480, 483 and 481 against 500, 502 and 505 (365, 367 and 366 words/s against 380, 381 and 384). The whole against `main`, three runs each, the order changed every other pair: the 15M 426, 392 and 427 tokens/s against 476, 482 and 478 (308, 284 and 309 words/s against 345, 349 and 346), medians 426 -> 478 and 308 -> 346; the French model 446, 436 and 454 against 499, 504 and 507 (339, 331 and 345 words/s against 379, 383 and 385), medians 446 -> 504 and 339 -> 383. The host dated line by line on the new code: 0.62 ms between two calls for the 15M (its classifier 0.41, the submission of the chunk 0.08, all the rest 0.13), 0.29 for the French model (0.13, 0.07, 0.09). Two ideas tried and left. A smaller first chunk: the programs generated again with at most 15,872, 14,336, 12,288 and 8,192 words instead of 16,384 (three chunks at 8,192), the same bytes out and the same stories; the call waits less for the chunk (the French model 0.35 -> 0.05 ms a token) but takes as long, the chip running faster than the link and waiting for whatever is not already on it: 478 -> 487, 482, 475 and 481 tokens/s for the French model, 455 -> 423, 419, 419 and 394 for the 15M. Python's garbage collector, stopped: 0.002 ms a token over a story (four passages of its first generation in 172 tokens, 0.4 ms in all); the 0.13 ms it seemed to cost came from the dating itself. What remains: the chip's own work at the large positions (a call 1.45 ms on average with its wait, 1.8 over the last 32 tokens), the 0.69 ms of the first chunk's write on the link, which the host now waits for 0.17 ms a token on the 15M and 0.42 on the French model, and the instruction stream itself: 19,424 words at 64 positions, 311 KB, 0.81 ms on the link.

The call's transfers behind the chunk sent ahead, 6 December 2026, in the afternoon. Until then a call waited for the chunk sent ahead before it submitted anything; then the host had to wake, build the call and submit its transfers, and the inputs were accepted 0.12 ms after the chunk's end. On one pipe first in is first out: the call now submits its own transfers behind the chunk without waiting for it, then waits for the chunk, then for its own lot (`coral.runtime._take` and `_executer`; a lot that nobody will wait for any more is abandoned, its requests cancelled, `coral.usbwin.AsyncBatch.abandon`). From the smallest program up, in one session: the attention block in one instruction chunk (16, 18 and 28 KB at 1, 64 and 256 positions), sent ahead and called at once, five calls each: the output of the call with nothing sent ahead every time, the chunk still on its way at every call (waited for 0.05 to 0.09 ms before, 0.02 to 0.04 now), the call 0.158 -> 0.110 ms at 1 position, 0.327 -> 0.302 at 64, 0.742 -> 0.672 at 256; another program begun, then the call asked for: that one finished on zeros, the asked output the same. The whole model over 96 positions, `main` then the new code: the same bytes at every position, both models. The stories, the two codes alternating in one session, a process a run, the same texts: TinyStories-15M 478, 476 and 478 tokens/s against 489, 490 and 492 (346, 345 and 346 words/s against 354, 355 and 356), medians 478 -> 490 and 346 -> 355; TinyStories-FR-11M 509, 498 and 504 against 524, 527 and 525 (387, 378 and 383 words/s against 398, 400 and 399), medians 504 -> 525 and 383 -> 399. The call 1.43 to 1.44 -> 1.35 to 1.39 ms for the 15M, 1.60 to 1.61 -> 1.50 to 1.54 for the French model. Dated on the new code: the wait for the chunk, counted from the moment the call's lot is submitted, 0.06 to 0.09 ms a token for the 15M (0.14 to 0.15 before) and 0.33 to 0.38 for the French model (0.42 to 0.43); at the 10th token of a story of the 15M the chunk ends 0.20 ms after the call begins, the inputs are accepted 0.03 ms later, the second chunk 0.35 ms after them, the outputs are read at 0.72. With the model card's method on the same code (whole generations, temperature 0.8, four beginnings, 160 new tokens at most, the medians of three runs; `main` measured the same way that morning):

| TinyStories-FR-11M, tokens/s and words/s | `main` in the morning | the new code |
|---|---|---|
| One prompt | 460 and 372 | 466 and 377 |
| One prompt, one program a layer (`-layers`) | 458 and 351 | 468 and 347 |
| 4 prompts, three programs a layer | 406 and 320 | 416 and 328 |
| 8 prompts, three programs a layer | 800 and 627 | 802 and 629 |
| 4 prompts, one program a layer | 567 and 457 | 573 and 461 |
| 8 prompts, one program a layer | 1,075 and 834 | 1,080 and 842 |
| 4 prompts, one program a layer and its list of tokens | 678 and 538 | 709 and 562 |
| 8 prompts, one program a layer and its list of tokens | 1,306 and 1,053 | 1,354 and 1,066 |

One prompt gains 1 to 2 % here where the stories gain 2.5 and 4 %: the card's generations are shorter and sampled, and the host, with more to do between two calls, more often finds the chunk already written (not measured). A check on the way: in one process, a story A of 172 tokens, another B of 160, then A and B again, then A once more: the same text every time, both models and both codes; the rows a story leaves in the kept K and V do not reach the next one. A trap, met first: the attention block generated in a process where a model was loaded on the chip comes in the layout of the kept K and V (`coral.codegen.attention.keep_kv`, set for the whole process at loading), and below 256 positions that composition had never run on the device in this layout: its output there is not its bit model's and changes with what ran before (the scores and the probabilities exact, the p.V stage reading memory the program does not write). At 256 positions the two layouts give the same program. What remains: the chip's own work at the large positions, and the instruction stream, 311 KB that the link carries 0.81 ms at every call, which the host now waits for 0.06 to 0.38 ms a token.
The fences met twice, 6 and 7 December 2026. Of the 1,394 fences a call carries, 404 repeat the kind just before them, and 137 are the very same fence with the same arguments, nothing between: the second waits for nothing more. The model's composition leaves them out (`Emitter.dedup_fences`, set by `layer.gen_model` only: the rule is wrong for Google's own pieces, which write the same fence twice in a row in sequences reproduced word for word): 19,424 words become 19,287 at 64 positions, 22,484 become 22,353 at 256. On the stick, the outputs of the whole model are the same over 96 positions (both models) and the stories have the same texts. Three pairs of stories a model, alternating, a process a run:

| 172 and 122 tokens | `main` | the 137 fences left out |
|---|---|---|
| TinyStories-15M, tokens/s | 489, 488, 486 | 484, 486, 490 |
| the same, words/s | 354, 353, 352 | 350, 353, 355 |
| TinyStories-FR-11M, tokens/s | 526, 531, 529 | 535, 531, 529 |
| the same, words/s | 399, 404, 402 | 407, 403, 402 |

No gain: the medians are within 0.4 % of each other, and a fence with nothing to drain costs 13 ns beyond a NOP (the table above), so 137 of them are worth 2 µs. The branch was dropped. The variant meant to price them the other way, every fence written twice, left the stick without an answer at its first call: it changed a program without the smallest program's step, which no variant skips.

The link's rule, 7 December 2026. A token cannot receive its program while the chip works the token before, and the reason is written in Google's driver (`libedgetpu`, `driver\usb\usb_driver.cc`, `ProcessIo`): in single-endpoint mode "Prevent any queuing of bulk-out after bulk-in", because "the bulk-out could hog the internal data path and prevent bulk-in from completion", and "Due to hardware limitation, bulk-out could delay completion of bulk-in till deadlock occurs". That is what the hang of 4 December was (the next chunk sent from within a call, behind the call's words). Google's other firmware for the stick (`apex_latest_multi_ep.bin`, `usb_operating_mode` 0: one endpoint a stream, instructions, inputs and parameters) has no such rule ("In multiple ep mode, the internal data path cannot be occupied for long time, and hence it's safe to queue any request") and was driven end to end (a branch kept as a record, pull request #21): the mode cannot be detected, both firmwares declaring the same descriptors, so the caller says it; the whole program of the call that follows was queued behind the lot of the call running. It is exact: 12 smallest programs without a difference, the outputs of the whole model over 96 positions identical to `main` for both models, the stories with the same texts. It gains nothing:

| One prompt, tokens/s and words/s | `main` | multi-endpoint, nothing queued | the next program queued behind the lot of the call |
|---|---|---|---|
| TinyStories-FR-11M | 529 and 402 | 458 to 464 and 348 to 352 | 514 and 391 |
| TinyStories-15M | 492 and 356 | 414 to 435 and 300 to 315 | 457 to 478 and 331 to 346 |

Three stories a column and a model where a range is given. `main`, before and after the multi-endpoint part of the sessions, gives 524 to 529 and 398 to 402 on FR-11M, 483 to 494 and 350 to 357 on the 15M. Queued after the wait for the call's own words: 509 to 511 and 387 to 388 on FR-11M, 474 to 479 and 343 to 347 on the 15M. Queued in pieces of 32 KB: 457 to 467 and 347 to 354, 420 to 437 and 304 to 316.

What a token is, request by request, 7 December 2026. Every USB request of a story dated at its submission and at its end (a thread asleep on the request's event; scripts of mine, not in the repository), 141 and 195 tokens, from the fourth to the antepenultimate:

| On `main`, the single-endpoint firmware | TinyStories-FR-11M | TinyStories-15M |
|---|---|---|
| The host, from one call to the next (mean) | 0.34 ms | 0.61 ms |
| The call (mean) | 1.49 ms | 1.39 ms |
| The call waits for the end of its first chunk's write (median; it is submitted when the call before ends) | 0.59 ms | 0.17 ms |
| From the end of that write to the outputs read (median) | 1.05 ms | 1.38 ms |
| From the end of the second chunk's write to the outputs (median) | 0.10 ms | 0.01 ms |

A token: 1.83 and 2.00 ms. The first chunk is 16,384 words at most (259,976 to 262,152 bytes: it grows with the position), the second 38 to 99 KB, and the link takes them at 300 to 350 MB/s. The second chunk's write lasts as long as the core takes to consume the program: the device takes its words only as its instruction queue empties. The inputs are accepted when the first chunk's write ends. The chip's work after its inputs grows about 10 µs a position: 0.22 ms at the 10th of a story, 0.84 at the 60th, 1.13 at the 120th on FR-11M. On the multi-endpoint firmware the link is slower (about 240 MB/s), the inputs wait for the instruction transfer in progress, and the next program's first chunk, sent 1.8 ms before the call that needs it, is taken only once the program running is consumed: the call still waits 0.8 ms for it. The first chunk cannot enter the chip while it works, on either firmware; what remains on the story path is the chip's own work at the large positions.
