**English** | [Français](llm.fr.md)

# A language model on the Coral stick

The stick runs very small language models, from Python 3.12 on Windows, with nothing of Google's stack. The most useful is **TinyStories-15M**: it writes children's stories in English, at 300 words per second when its 6 MB of weights fit on the chip. There is a chat in a terminal, a library, and an API server in OpenAI's format.

| What it is not | Why |
|---|---|
| An assistant that answers questions | these models (llama2.c, TinyStories) *continue* a text; they were never trained to converse |
| A model in French, or in any other language | their data is children's stories in English — until one is trained on a corpus of its own (see below) |
| A long memory | 256 tokens of context for the 15M, 512 for the 260K, 1,024 for the 42M |
| A model bigger than 42M | what fits on the chip is fast; beyond, the weights cross the cable at every step |

## What the stick does, in numbers

Measured on 28 November 2026 on this stick and this PC, at 500 MHz. Words per second: alone, then several stories generated in parallel.

| Model | Weight of the layers | How it runs | Alone | In parallel | Context |
|---|---|---|---|---|---|
| TinyStories-260K | 0.23 MB | one matrix per program | 76 | 3,850 (128) | 512 |
| **TinyStories-15M** | 5.97 MB | **the whole transformer on the chip**; fused blocks for batches | **300** (80 words), 186 (200 words) | 770 to 885 (128), 1,470 (256) | 256 |
| TinyStories-42M | 25.3 MB | one matrix per program, weights streamed over USB at every step | 8.5 | 135 (32) | 1,024 |

- **Quality of the 15M on the chip**: over 2,890 words of 16 stories, perplexity 2.22, against 1.94 for the model in float; it picks the same word as the float model 85 % of the time.
- **Against the processor**: the 15M in float on one core of this PC does 62 words/s alone and 620 for 256 texts. The stick beats it only from 8 texts in parallel, except with the whole transformer on the chip (300 words/s alone: 5 times the processor).
- **Heat slows nothing down**: 150 s of stories in a row at 500 MHz, 192 to 196 words/s over every 20 s, from the first word to the last.

## Getting started

```
setup.cmd                                      installs everything and fetches TinyStories-15M with its vocabulary
.venv\Scripts\python boot_coral.py --elevated   boots the stick (see the README)
```

The first use prepares things on the processor, once, kept in `tinycoral\models`. The first story takes a minute and a half (89 to 91 s: the chip's calibration, 34 s, and its 256 programs, 48 to 49 s); the first batch of stories, 86 to 87 s more (the calibration of the fused blocks). Then the model is ready in 7 s. Timed twice, the calibration files set aside each time (`results\2026-11-28\llm\premier_usage.txt`).

The two other models, optional: `.venv\Scripts\python get_models.py --all` (1 MB and 167 MB to download).

## Using it

**In a terminal.** Type the beginning of a story, the model writes the rest word by word:

```
.venv\Scripts\python examples\chat.py "Once upon a time, there was a dragon"
.venv\Scripts\python examples\chat.py
```

```
> Once upon a time, there was a tiny boat.
 The boat was very small, but it wanted to go on an adventure. So, it sailed to a faraway land. The boat was very big and had lots of people on it. The boat sailed for a long time and then it stopped. It was very quiet in
  [30 tokens in 0.20 s: 299 tok/s, auto path, cut by the token limit]
> +                      goes on with the same story
> /t 0.8                 the temperature: 0 always gives the same story, 0.8 varies
> /s 120                 the most tokens
```

A `\n` in the line makes a new line: a beginning that holds on several lines.

**Behind an API.** The server speaks OpenAI's format: anything that can talk to an OpenAI server can use the stick, given the address `http://127.0.0.1:8462/v1`.

```
.venv\Scripts\python examples\llm_server.py --warm 4,16,64
curl http://127.0.0.1:8462/v1/completions -H "Content-Type: application/json" -d "{\"prompt\": \"Once upon a time\", \"max_tokens\": 60}"
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8462/v1", api_key="none")
r = client.completions.create(model="tinystories-15m-edge-tpu", prompt="Once upon a time", max_tokens=60)
print(r.choices[0].text)
```

- The routes: `/v1/completions`, `/v1/chat/completions` (the contents of the messages become the text to continue), `/v1/models`, `/health`.
- `"stream": true` answers as it goes, as OpenAI does. Several prompts in one request are generated together.
- `"seed"` fixes the draw. `"temperature": 0` always gives the same story.
- One generation at a time: the other requests wait. The first request of a batch size never seen compiles its kernels (about fifteen seconds): `--warm` does it at start.

**In a browser.** A page to type a beginning and watch the text come, with the settings and up to 64 variants of the same prompt generated together:

```
.venv\Scripts\python examples\web.py --model mon-modele\model.bin --presets sujets.json
```

Then open http://127.0.0.1:8463. `--presets` takes a JSON list of `{"name", "prompt"}`: each becomes a button that fills the prompt box, a `|` in the prompt marking where the cursor goes.

**From Python.**

```python
from llm_reborn import TinyLM
lm = TinyLM()                                    # TinyStories-15M, 500 MHz; one per program
print(lm.generate("Once upon a time"))           # a story
print(lm.generate("Once upon a time", 60, temperature=0.8, seed=3))
for piece in lm.stream("Once upon a time", 100): ...        # piece by piece
stories = lm.generate_batch(["Once upon a time"] * 128)     # 128 stories in parallel
lm = TinyLM("tinystories42m")                    # another checkpoint
```

`TinyLM(…, clock="high")` stays at 250 MHz. Without the stick, `MOCKCORAL=1` runs the chip's theoretical model on the processor, at 36 words/s: enough to try before plugging in.

## The three paths

| Path | What happens | For which models |
|---|---|---|
| `chip` | the six layers in one chip program per token. The processor keeps the token's embedding, the conversation's memory (sent back at every token, which slows things down as the story grows) and the classifier | TinyStories-15M, and any model of its shape (288 dimensions, 768 hidden, 6 heads) |
| `fused` | three programs per layer, the weights of the 18 blocks lodged in the 16 tiles | same shape, layers under 7.4 MB |
| `matmuls` | one matrix per program; when the weights do not fit, they go back over USB at every step | any llama2.c checkpoint, grouped-query heads included |

`TinyLM` chooses: `chip` alone, `fused` in a batch, `matmuls` for the other shapes. The first two paths and the whole-model generator were written for the 15M's shape only.

## Which models fit

A checkpoint in llama2.c's format — that is, out of llama2.c's `export_meta_llama_bin.py` — with its vocabulary.

| Weight of the layers | Result |
|---|---|
| up to 7.4 MB | the weights stay on the chip: full speed |
| beyond | 25 MB for the 42M: 8.5 words/s alone, 135 for 32 in parallel. The crossing of the cable is paid once per step, for every row |
| karpathy's next ones (110M) | not tried |

The vocabulary of 32,000 words and its classifier stay on the processor; they do not count in the limit.

## Train your own model

A model of the 15M's shape (288 dimensions, 768 hidden, 6 layers, 6 heads, 256 of context) has the stick's three paths. The `train\` folder produces one from a text corpus, without a GPU: it was used to train one on a private corpus, in a language other than English.

1. **The vocabulary.** `get_models.py` brings `llama2-tokenizer.json` next to `tokenizer.bin`: the same vocabulary, in the form a fast tokenizer reads. Both give the same tokens, checked on 154 texts — and at every push on eight of them, by `train\check_model.py`.
2. **The corpus.** Every document becomes a unit that starts with its beginning marker, and that the model learns to end the same way: on the stick, it then stops by itself. Documents of 250 tokens at most, shorter than the context.

   ```
   .venv\Scripts\python train\build_tokens.py --tokenizer tinycoral\models\llama2-tokenizer.json --train corpus.txt --val validation.txt --out donnees
   ```

   A text file puts one document per paragraph, a blank line between them; a `.jsonl` file, one document per line in its `text` field.
3. **Start from TinyStories-15M.** It already knows how to read. Adapting it to a language or a domain takes far fewer tokens than random weights.
4. **Train.**

   ```
   .venv\Scripts\python train\train_model.py --data donnees --out mon-modele --init tinycoral\models\stories15M.bin --tokens 100e6 --prompts sujets.txt --tokenizer tinycoral\models\llama2-tokenizer.json
   ```

   About 6,000 tokens per second on a 16-core processor, in mixed precision: 100 million tokens take four and a half hours. The training folder receives `model.bin` (llama2.c's format), `ckpt.pt` (to resume with `--resume`), the loss (`log.txt`, `val.tsv`) and, for every line of `sujets.txt`, what the model writes after it (`samples.txt`). It receives `model.calib.txt` first: six passages of the training corpus, drawn at random, that set the calibration on the stick (see step 5). They are extracts of the corpus: the folder stays as private as it is. With `--garde-derniers N`, the last N checkpoints stay as `dernier_<step>.bin`: `train\average_models.py out.bin in.bin ...` averages them, and the average of the last steps is often a little better than the last one — measure it on your validation set.
5. **On the stick.** The chat and the server read `model.bin`, and find `model.calib.txt` next to it by themselves:

   ```
   .venv\Scripts\python examples\chat.py --model mon-modele\model.bin
   .venv\Scripts\python examples\llm_server.py --model mon-modele\model.bin --id mon-modele
   ```

   On these passages the processor runs the float model to know between which bounds every 8-bit result goes: they must then be written in the model's language and domain. Another file is given with `--calib passages.txt` (passages separated by blank lines). Only the batch path needs it: for one prompt alone, the calibration depends on the weights only.

`train\check_model.py` checks that the trainer's model and its export are right: the same logits as tinygrad on TinyStories-15M's weights, and the same logits from llama2.c's `.pt` when it finds one. It also checks, without the stick, that the calibration file is read as it should, and that the trainer writes it as it should. GitHub Actions runs it at every push, on Linux and on Windows.

Two limits to know. The 15M-parameter model stays small: it produces the turn of phrase of the corpus, with repetitions and mistakes. And the stick's 8-bit quantization pulls its text away from the float model's when the model hesitates between several words, which happens a lot at the beginning of a training.

## Checks made

| What is checked | How | Result |
|---|---|---|
| The text of the chip path is the one of tinycoral's original script | `bench\llm_check.py` | identical, twice in a row, and again after a batch pass that overwrites the weights on the chip |
| The batch path is tinycoral's | `bench\llm_vs_upstream.py` | 16 of 16 identical stories, with tinycoral's calibration ranges |
| Every call to the chip returns what the theoretical model says | `python examples\stories_chip.py --check` | 159 of 168 identical calls; the 9 others start from a softmax rounding and amplify afterwards |
| The quality | `python examples\stories_chip.py --eval 16` | perplexity 2.22 (float 1.94), same word 85 % of the time |
| The 260K and the 42M, which tinycoral does not know | `bench\llm_check.py tinystories260k` | the story begins like the float model's: 179 identical characters (260K), 56 (42M), then one word differs |
| The server | `bench\server_check.py` | 21 checks: routes, streams, seeds, four requests at once, 400 and 404 errors, and OpenAI's official Python client |
| The duration | `bench\llm_endurance.py` | 167 stories in 150 s, no error, no slowdown |
| Without the stick, on any machine | `train\check_model.py` | 14 checks: the model, its export, llama2.c's `.pt`, the vocabulary against Hugging Face's, the calibration file |

Two calibrations of the same model, in float, differ at the sixth digit: a few weights round the other way, and greedy decoding turns at the first token that changes. With its own calibration, 13 of 16 stories begin as tinycoral's; that is why the strict comparison is made with tinycoral's ranges.

## Traps found on the way

- **tinycoral keeps its calibration under a key that depends on the text, not on the model.** A second model read the first one's ranges and stopped at layer 7. Here the key contains the checkpoint.
- **tinycoral lays out the attention's weights for one query head per memory head.** The 260K has two; the general layout is in `llm_reborn.py`.
- **The fused blocks refuse any shape but 288 and 768.** Hence the `matmuls` path.
- **Under Windows, the chip's programs were built in a pool of processes**, which only works from a script guarded by `__main__`. They are now built in the current process, and kept in a file.
- **tinygrad reads its default device once, at import.** Loaded before the stick is designated, it took OpenCL on this PC. `llm_reborn` designates it again.
- **tinycoral's script for the 42M, in step-by-step mode, does a quarter of a word per second.** The same execution, compiled as one block for what stays on the processor, does 8.5.

## Leads

- **The conversation's memory on the chip.** Today it comes back over USB at every token, up to 886 KB at the 256th: that is what takes 300 words/s down to 186 on a long story. The tinycoral project has it in mind. Measured on 29 November 2026, one call of the whole-model path: it streams 306 KB of instructions at the first position (388 KB from the 200th on), plus the memory, 3.4 KB per position; 3.2 ms at the first position, 5.2 ms at the 100th, 7.4 ms at the 200th. Two things follow: without its memory a call would still take about 3 ms, so one prompt would stay near 300 words/s; and the memory is what grows with the rows in a batch too, so that is where a memory kept on the chip would count most.
- **A model in another language, or on another subject**: the recipe above. On a private corpus, it gave a model that writes in the turn of phrase of that corpus; its weights and its texts stay private.
- **Conversation**: a model of this size tuned on dialogues.
