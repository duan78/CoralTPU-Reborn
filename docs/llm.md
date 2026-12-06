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

Measured on 28 November 2026 on this stick and this PC, at 500 MHz. Tokens per second (the logs of that day say so: this table said words per second until 5 December 2026): alone, then several stories generated in parallel.

| Model | Weight of the layers | How it runs | Alone | In parallel | Context |
|---|---|---|---|---|---|
| TinyStories-260K | 0.23 MB | one matrix per program | 76 | 3,850 (128) | 512 |
| **TinyStories-15M** | 5.97 MB | **the whole transformer on the chip**; fused blocks for batches | **300** (80 tokens), 186 (200 tokens) | 770 to 885 (128), 1,470 (256) | 256 |
| TinyStories-42M | 25.3 MB | one matrix per program, its weights kept on the chip since 2 December (they crossed USB at every step on the 28th) | 8.5 | 135 (32) | 1,024 |

- **Quality of the 15M on the chip**: over 2,890 words of 16 stories, perplexity 2.22, against 1.94 for the model in float; it picks the same word as the float model 85 % of the time.
- **Against the processor**: the 15M in float on one core of this PC does 62 tokens/s alone and 620 for 256 texts. The stick beats it only from 8 texts in parallel, except with the whole transformer on the chip (300 tokens/s alone: 5 times the processor).
- **Heat slows nothing down**: 150 s of stories in a row at 500 MHz, 192 to 196 tokens/s over every 20 s, from the first word to the last.

Since that table, 5 and 6 December 2026 on the same stick and the same PC, in both units: the 15M with the whole transformer on the chip, one prompt, 490 tokens/s and 355 words/s over a 172-token story (7.9 times the processor alone, on the 6th); its 128 prompts in parallel 1,910 to 1,980 tokens/s and 1,427 to 1,479 words/s (the processor: 554 tokens/s for 128 texts, 620 for 256); the 42M 10 tokens/s and 8 words/s alone, 114 to 125 and 85 to 93 for 32 prompts. The French model, TinyStories-FR-11M: 525 tokens/s and 399 words/s on the chip (over 122 tokens, on the 6th); 8 prompts in parallel 1,311 and 1,015 with one program a layer and the list of its tokens, 1,354 and 1,066 by the model card's method on the 6th ([docs\results.md](results.md)). The 300 tokens/s alone of the table above was over a story of 80 tokens, whose positions are small; the same 80 tokens give 443 on the 5th, and the benchmark of that day (`bench\llm_check.py`) 2,351 tokens/s against 831 on 128 prompts.

## Getting started

```
setup.cmd                                      installs everything and fetches TinyStories-15M with its vocabulary
.venv\Scripts\python boot_coral.py --elevated   boots the stick (see the README)
```

The first use prepares things on the processor, once, kept in `tinycoral\models`. The first story takes a minute and a half (89 to 91 s: the chip's calibration, 34 s, and its 256 programs, 48 to 49 s); the first batch of stories, 86 to 87 s more (the calibration of the fused blocks). Then the model is ready in 7 s. Timed twice, the calibration files set aside each time (`results\2026-11-28\llm\premier_usage.txt`).

The two other models, optional: `.venv\Scripts\python get_models.py --all` (1 MB and 167 MB to download). Since 5 December 2026 a model the package knows is also fetched the first time it is asked for, by its name (`TinyLM("tinystories42m")`), its size and SHA-256 checked — the same after `pip install .` alone, without `setup.cmd` (README, "Quick start").

After a replug the stick is back in its bootloader and needs `boot_coral.py --elevated` again, with its administrator prompt. `tools\install_boot_task.cmd` installs two scheduled tasks that do it by themselves, without a prompt: at every sign-in, and once a minute (installing asks for the administrator's agreement once; what ran is in `boot_task.log`). Why once a minute: plugging the stick in writes nothing in any Windows log (Kernel-PnP's Configuration log records a device's setup only, its Device Management log the removal only), so no event can trigger anything; a first version on an event trigger, installed on 29 November 2026, never ran on two replugs. The minute task first asks `tools\coral_waiting.py` whether a Coral sits in its bootloader (a fifth of a second, silent, nothing written when there is none) and runs the boot tool only then. Seen on 29 November 2026: Task Scheduler runs the tool with the highest privileges and without a prompt (the stick came back in application mode in 0.73 s when the task was started by hand); the minute trigger after a real replug is the part that waits to be seen.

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

On Windows the page follows the stick. Every `/health` asks Windows whether a Coral is there (no device is opened): unplugged, the page says so and `/generate` answers 503; plugged in again, the stick sits in its bootloader until the boot tasks start it (a minute at most, `tools\install_boot_task.cmd`), and the server then starts again on it: its handles died with the unplug and a new model would meet the old one's lock, so the whole program goes again, the way it was started, and the page comes back by itself. The OpenAI server (`examples\llm_server.py`) follows the stick the same way (`examples\stick_follow.py`): `/health` says `away` or `bootloader`, a generation is answered 503, and once the stick is back the server starts again on it. Seen on 30 November 2026, on real replugs: the page said `bootloader` while the stick waited, the minute task started it, and at the first request the server went `back`, ready again ten seconds later, writing the same texts as before; the OpenAI server answered `away` and 503, `bootloader` and 503, then sixteen seconds after the unplug went `back`, was ready in 8.7 s and answered 200.

**The page and the api in one process.** The stick is one device: a page server and an api server started apart contend for it, and the second dies on the first's lock. `--api-port` has the page's process serve the api too, on another port, with the same model:

```
.venv\Scripts\python examples\web.py --model mon-modele\model.bin --api-port 8462 --id mon-modele
```

http://127.0.0.1:8463 is the page, http://127.0.0.1:8462/v1 the api (the routes of `examples\llm_server.py`); the page's `/health` says `api_port`. A generation asked from one side waits for the other's to end; when the stick comes back after an unplug the whole program starts again, both servers with it. `bench\web_check.py` asks both as clients would (under `MOCKCORAL=1` too, for the shape of the answers only).

**Write a page.** A keyword in, a whole page out: `--writer` gives the page a second tab, "Write a page", beside the playground. The writer is a Python file whose `ecrire(lm, keyword, guide, dire, **options)` returns a dict with at least `markdown`; `dire(text)` tells the page what it is doing, live, and the other keys go back with the page. `examples\writer_basic.py` is the simplest one (a plan, then every part in one batch, the first complete proposal kept): a starting point. A writer of your own is where the rules of a production go (the length window of each part, a grammar checker over every proposal, the likelihood of a float model to rank them, the model's own say on a correction): on a private French model that took the pages from 25 % to 8 of 8 that pass such rules (docs\results.md, 1 December). The writer borrows the page's model: it takes the stick's lock at each call (`lm.generate_batch` does it by itself), so a request of the playground or of the api passes between two of its calls; one page at a time.

**Chat.** A third tab, "Chat", talks to the model: a subject (optional), a message, the answer streamed as in the playground. A small model is not a conversational one, but it answers a few turns inside its 256 tokens of context when the conversation is written in the shape its corpus taught: `--chat` takes a Python file whose `prompt(messages, **options)` turns the conversation into the text the model continues (`STOP` lists the strings that end an answer, `DEFAULTS` the tab's first settings); without a file the messages' contents are joined by blank lines, as the api does. The tab sends the last messages and its settings; the server keeps the stick one generation at a time, as for the rest.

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

**Only the tokens of the corpus.** The Llama-2 vocabulary has 32,000 tokens; a corpus of one domain uses a third of them (9,615 for the private French one). Keep the list next to the checkpoint as `<name>.tokens.txt` (`train\used_tokens.py` writes it from the corpus's token file, `train\build_tokens.py` writes `used_tokens.txt`), and the classifier computes the logits of those only: three times fewer weights to read at every step, and a token of another language can no longer come out. `TinyLM(…, tokens=False)` ignores the list.

`TinyLM(…, clock="high")` stays at 250 MHz. Without the stick, `MOCKCORAL=1` runs the chip's theoretical model on the processor: 36 words/s on 28 November; 38.8 tokens/s and 27.8 words/s on 5 December (the median of three 172-token stories, 1.40 tokens a word, another job on the processor at the time). Enough to try before plugging in.

**A French model, ready to run.** `get_models.py --fr` fetches **TinyStories-FR-11M** from Hugging Face with its vocabulary, its form adjusted for one program a layer (`tinystories-fr-11m-layers`) and the base it was fine-tuned from (`fr-base-16k`); then `TinyLM("tinystories-fr-11m")`, `examples\chat.py --model tinystories-fr-11m` and `examples\web.py --model tinystories-fr-11m --presets examples\presets-fr.json` work as with TinyStories-15M. The six layers of TinyStories-15M around a French vocabulary of 16,384 pieces, trained from random weights on open data in 25 minutes on a rented A100: on the stick 184 words/s (245 tokens/s) on one prompt (the whole transformer on the chip) and 493 words/s (638 tokens/s) over eight stories, no decoding guide (docs\results.md, 3 December). Its vocabulary sits next to each checkpoint as `<name>.tokenizer.bin`: every tool reads a checkpoint's own vocabulary there before falling back to Llama-2's. The `-layers` checkpoint takes the one-program-a-layer path by default, through the empty file `get_models.py` writes, and gives 682 words/s (864 tokens/s) over eight stories (781 words/s, 996 tokens/s, with its `tokens.txt`).

**Guided decoding.** A small model writes words that do not exist, a word twice in a row, phrases the corpus would not allow. A guide looks at every step's candidates before the draw, and says what each has against it:

```python
guide = lr.load_guide("examples/guide_basic.py", lm)          # a Python file whose guide(lm) returns the function
print(lm.generate("Once upon a time", 100, temperature=0.8, guide=guide))
stories = lm.generate_batch(["Once upon a time"] * 32, 100, 0.8, guide=guide)
```

The function receives the candidate token ids (the best 256 of the step) and the text so far, and returns a penalty per candidate, added to its logit before top-k and the sample: `-inf` forbids. `examples\guide_basic.py` forbids a word after itself and a sentence already written. A guide of your own can hold a vocabulary (a word being written must begin like an existing one), banned phrases, facts to keep straight: anything a function of the text can see. `chat.py --guide`, `llm_server.py --guide` and `web.py --guide` load one (`"guide": false` in a request, or the page's box, does without it). Measured on a private model in French, with a guide holding a 130,000-word dictionary: without it 92.7 to 95.4 % of 368 texts had no unknown word and 0.3 to 1.6 % repeated a word; with it 99.2 to 100 % and 0 % — the reference pages of the corpus are at 99.1 % — at the same likelihood under the model (0.870 nats per token), and no slower (docs\results.md).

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

**The batch path's step, profiled on 29 November 2026 (63 rows).** 89 ms at the 20th position and 177 at the 200th, of which the chip's 19 (18 programs, 126 KB of instructions, 330 KB in, 550 KB out). The rest was the processor's: 53 ms for the classifier alone, a 288 × 32,000 float matmul in tinygrad's kernels, and the attention's share growing with the position, from 17 to 110 ms, in kernels written for generality. `FusedNumpy` keeps the 18 chip programs and does the rest in numpy: the same loss on the stick (1.054 against 1.055 on 64 passages, 88.4 % of the most likely tokens as the float model's), and a step of 27 ms for 63 rows at the 20th position and 35 at the 200th, where tinygrad's took 89 and 177: 2,320 then 1,815 tokens/s added up over the rows (709 and 357), the chip's share of the step going from a fifth to two thirds. `TinyLM(…, lean=False)` keeps tinygrad's steps (`bench\llm_vs_upstream.py` compares the batch path with tinycoral through them). The two give the same logits until a rounding tie, a value halfway between two 8-bit levels (the 34th position of a passage here), then part as two chip calls would.

The vocabulary of 32,000 words and its classifier stay on the processor; they do not count in the limit.

## Train your own model

A model of the 15M's shape (288 dimensions, 768 hidden, 6 layers, 6 heads, 256 of context) has the stick's three paths. The `train\` folder produces one from a text corpus, without a GPU: it was used to train one on a private corpus, in a language other than English.

1. **The vocabulary.** `get_models.py` brings `llama2-tokenizer.json` next to `tokenizer.bin`: the same vocabulary, in the form a fast tokenizer reads. Both give the same tokens, checked on 154 texts — and at every push on eight of them, by `train\check_model.py`.

   **A vocabulary of your own.** Llama-2's was learned on English: on French text it spends 1.85 tokens a word. `train\train_tokenizer.py` learns a byte-level BPE on your text and writes it twice, as `tokenizer.json` (what the fast tokenizer of this page reads) and `tokenizer.bin` (llama2.c's, what the stick reads): the same tokens from both, checked by the trainer itself on a hundred texts of the corpus and at every push by `train\check_model.py`. Learned on 100 MB of French web text (`allenai/c4`, its `fr` shard), a vocabulary of 16,384 tokens gives 1.44 tokens a word on 300 French pages kept out of a private corpus: 22 % fewer tokens for the same text, so 28 % more of it in the 256 of the context, and a classifier twice as small to train. Its conventions are Llama-2's (a space at the head of a piece, digits apart, rare characters falling back to their bytes), so a tool written for one reads the other. The token files hold `uint16`: any vocabulary up to 65,535 pieces.

   ```
   .venv\Scripts\python train\train_tokenizer.py --input corpus.txt --out mon-vocabulaire --vocab 16384
   ```

   Give `--tokenizer mon-vocabulaire\tokenizer.json` to the steps below. `train\train_model.py` and `train\qat.py` then copy the `.bin` next to their checkpoint as `model.tokenizer.bin`, which is where every tool of the stick looks for a checkpoint's vocabulary before falling back to Llama-2's.
2. **The corpus.** Every document becomes a unit that starts with its beginning marker, and that the model learns to end the same way: on the stick, it then stops by itself. Documents of 250 tokens at most, shorter than the context.

   ```
   .venv\Scripts\python train\build_tokens.py --tokenizer tinycoral\models\llama2-tokenizer.json --train corpus.txt --val validation.txt --out donnees
   ```

   A text file puts one document per paragraph, a blank line between them; a `.jsonl` file, one document per line in its `text` field. A corpus of Hugging Face comes in streaming with `train\prepare_hf_corpus.py` (`--hf-dataset HuggingFaceFW/fineweb-2 --hf-file data/fra_Latn/train/000_00000.parquet --min-lang-score 0.9 --chunk-chars 950 --target-tokens 3e8`): a parquet shard is read row group by row group, the long articles are cut into passages of about 950 characters, the documents are kept from a language score, and it stops at a token count. A `.txt`, `.jsonl` or `.json.gz` file goes through the same tool (`--local-file`).
3. **Start from TinyStories-15M.** It already knows how to read. Adapting it to a language or a domain takes far fewer tokens than random weights. For French, `fr-base-16k` (`get_models.py --fr`) is such a start: 800 million tokens of French web text from random weights, with a 16,384-token vocabulary. TinyStories-FR-11M is 50 million tokens of French stories on top of it.
4. **Train.**

   ```
   .venv\Scripts\python train\train_model.py --data donnees --out mon-modele --init tinycoral\models\stories15M.bin --tokens 100e6 --prompts sujets.txt --tokenizer tinycoral\models\llama2-tokenizer.json
   ```

   About 6,000 tokens per second on a 16-core processor, in mixed precision: 100 million tokens take four and a half hours. The training folder receives `model.bin` (llama2.c's format), `ckpt.pt` (to resume with `--resume`), the loss (`log.txt`, `val.tsv`) and, for every line of `sujets.txt`, what the model writes after it (`samples.txt`). It receives `model.calib.txt` first: six passages of the training corpus, drawn at random, that set the calibration on the stick (see step 5). They are extracts of the corpus: the folder stays as private as it is. With `--garde-derniers N`, the last N checkpoints stay as `dernier_<step>.bin`: `train\average_models.py out.bin in.bin ...` averages them, and the average of the last steps is often a little better than the last one — measure it on your validation set.

   On a CUDA GPU the same recipe runs as it is: `--device cuda`, the default when there is one. Measured on 1 December 2026 on rented cards, on a private corpus of the 15M's shape: 60,000 tokens/s on a T4 in float16, 220 million tokens in an hour, against 6,000 on a 16-core processor. The model is small; its vocabulary projection is not (32,000 outputs at every position): the card's speed counts. One trap: `torch.cuda.is_bf16_supported()` answers yes on a T4, where bfloat16 is only emulated (16,600 tokens/s there), so `train_model.py` keeps float16 on such cards, with a gradient scaler. Two additions that serve to rehearse a run on a new machine. The journal and `val.tsv` begin with the validation loss before the first step: a fixed point of a run (its starting weights on its validation sequences), which does not depend on the arithmetic; the trained losses do (0.04 on the validation between two thread counts of one processor). And `--max-steps N` stops after N optimizer steps while the learning rate keeps following `--tokens`.

   **On a rented A100 (3 December 2026).** With a French vocabulary of 16,384 tokens and `--compile` (the forward pass wrapped in `torch.compile`, for the cards of Ampere and Hopper), the same trainer ran at 870,000 tokens a second: 800 million from random weights in 19 minutes. On that card the recipe of TinyStories-FR-11M took 25 minutes, from the shard to its two checkpoints: one shard of FineWeb-2 streamed into tokens, the base, the fine-tune on French stories, the fine-tune under the 8 bits (docs\results.md).
5. **On the stick.** The chat and the server read `model.bin`, and find `model.calib.txt` next to it by themselves:

   ```
   .venv\Scripts\python examples\chat.py --model mon-modele\model.bin
   .venv\Scripts\python examples\llm_server.py --model mon-modele\model.bin --id mon-modele
   ```

   And `model.tokens.txt` next to it too: `python train\used_tokens.py donnees\train.bin > mon-modele\model.tokens.txt` (the token ids the corpus uses: with them the stick reads three times fewer weights a step, docs\results.md).

   On these passages the processor runs the float model to know between which bounds every 8-bit result goes: they must then be written in the model's language and domain. Another file is given with `--calib passages.txt` (passages separated by blank lines). Only the batch path needs it: for one prompt alone, the calibration depends on the weights only.

`train\check_model.py` checks that the trainer's model and its export are right: the same logits as tinygrad on TinyStories-15M's weights, and the same logits from llama2.c's `.pt` when it finds one. It also checks, without the stick, that the calibration file is read as it should, and that the trainer writes it as it should. GitHub Actions runs it at every push, on Linux and on Windows.

**A bigger corpus by distillation.** When a large model of the same domain is at hand (an API, or a model served in the OpenAI format), it can write the pages the corpus lacks: list the subjects the corpus covers little, ask it for one form at a time with the corpus's lengths, keep only the texts that pass the editorial rules and a language check (unknown words against a dictionary, a word twice), and the units obtained go through steps 2 and 4 like any other. The rules decide, not the teacher's name: on a private base of 33,000 subjects, 27,000 had no page judged good enough to keep, which is the room such a pass has. Run on 29 November 2026 as a pilot, 500 subjects of a private French base (docs\results.md): the 15M model took the teacher's turn of phrase (15.5 % less loss on the teacher's texts for subjects held out of the training, for +0.4 % on the gold pages) but not each subject's content; on the stick the candidate is worth the delivered model on the original corpus. A pilot the size of an evening tells whether a long pass is worth it. Four things learned on the way. A model that thinks before answering (Qwen3.8) answered nothing to a chat request, whatever was asked of it: it reasoned through the whole token budget; what worked was a prompt formatted by hand, with an empty reflection at the head of the answer. Asked for the corpus's editorial ranges the teacher wrote long (sections of 170 to 205 words); asked for the gold pages' typical lengths it fitted them, and 12 of 12 texts passed the filters. It left "Title:" or markdown marks in 6 % of its section titles and lost the accent of a frequent word in 1 % of the texts: both put right before the tokens. And the 8-bit fine-tune of such a candidate must be given the rate that was measured (1e-5): the pilot's stick step first ran with the script's old default, 1e-4, which damages the model.

**Distillation by the logits.** The pass above keeps the teacher's texts. `train\distill_kl.py` takes its probabilities: at every position the student loses half the cross entropy on the text and half the divergence of Kullback and Leibler between the teacher's distribution and its own (temperature 2, over the whole vocabulary, so that no mass escapes the comparison). The teacher must share the student's vocabulary: a model of the Llama-2 family for a Llama-2 checkpoint (`--teacher`, loaded in bfloat16 on the card), or another llama2.c checkpoint (`--teacher-bin`, which lets the loss be checked without `transformers`). On an A100 of 40 GB, a 13B teacher in bfloat16 takes 29 GB, and the run goes at 7,400 tokens a second: the teacher's forward pass is the price.

Two limits to know. The 15M-parameter model stays small: it produces the turn of phrase of the corpus, with repetitions and mistakes. And the stick's 8-bit quantization pulls its text away from the float model's when the model hesitates between several words, which happens a lot at the beginning of a training.

**What the 8 bits cost, and training under them.** `train\quant_twin.py` is the stick's arithmetic as a float PyTorch model, following tinycoral's own models of its programs: every weight on the grid the stick gives it, every intermediate result on its own, the norm weights folded into the matmuls as the whole-model program does. Given the stick's quantizations, its loss is the stick's: on 64 passages never trained on, 1.0428 against 1.0424 for the bit-exact model of the chip, the float model being at 0.9869. So it tells where the 0.056 goes, one operation at a time (whole-model path):

| On 8-bit grids | Loss | Against float | Most likely token as the float model's |
|---|---|---|---|
| the weights | 0.9983 | +0.011 | 95.6 % |
| the residual stream between the layers | 1.0042 | +0.017 | 94.2 % |
| what passes between the matmuls | 1.0153 | +0.028 | 91.9 % |
| everything, as on the stick | 1.0428 | +0.056 | 89.5 % |
| among it: the p·v products | 0.9949 | +0.008 | 96.2 % |
| among it: the outputs of `wo` and `w2` | 0.9935 | +0.007 | 95.4 % |
| among it: the feed-forward | 0.9935 | +0.007 | 95.3 % |
| among it: the probabilities of the attention | 0.9875 | +0.001 | 99.3 % |

```
.venv\Scripts\python train\quant_twin.py --model mon-modele\model.bin --val donnees\val.bin
.venv\Scripts\python train\qat.py --init mon-modele\model.bin --data donnees --out mon-modele-qat --tokens 8e6
```

`train\qat.py` fine-tunes a checkpoint under that twin, the gradient going straight through the roundings, for both paths a step at a time: the weights learn to lose less once on the stick, and the result is a checkpoint like any other. Measured on the private French model: 4 million tokens at a learning rate of 1e-5 falling to 1e-6 (a first run at 1e-4, the rate of a warm restart, damaged the model within a hundred steps and was stopped). The float model lost 0.010 (0.916 to 0.926 on the validation windows); the stick gained twice that. One prompt: 1.048 to 1.029 against float, the gap going from +0.061 to +0.033, the most likely token as the float model's from 89.4 to 90.4 %. Batches: 1.054 to 1.032, the gap from +0.068 to +0.035, 88.4 to 90.1 %. The twin says what moved: the weights +0.011 to +0.002, the residual stream +0.017 to +0.006, what passes between the matmuls +0.028 to +0.017. Two things to know. The run writes the ranges it trained under next to its checkpoint (`model.ranges.json`), and the stick reads them for the batch path: under ranges computed afresh on the new weights that path lost 1.119, one extreme value in a six-passage calibration widening one grid. And the float model is worth 0.010 less, which the ranking of proposals by likelihood sees. `--device cuda` sends the fine-tune to a card (a T4: 20,000 tokens/s); `--ranges` and `--layer-quants` take the two files a run leaves next to its checkpoint (`model.ranges.json`, `model.layer-quants.json`): with them, and `--res`, nothing here needs tinygrad or clang, so the fine-tune runs on any machine with PyTorch. `train\export_ranges.py model.bin --corpus passages.txt` writes those three files (`model.res.json` too) on the machine that has tinygrad and clang, for a rented card that has neither. `--paths` says what to train for (`chip,fused` by default; `layers` for the one-program-a-layer path, which then needs the residual ranges next to the checkpoint). `--depuis-debut` trains and validates on sequences that start where a document does, as the page does on the stick: windows taken anywhere, the default, made a fine-tune look five times better than it was on the page's own rows (docs\results.md, 30 November). A checkpoint fine-tuned for one path is worth nothing under another (1.049 against 1.188 nats on the stick), so `qat.py --paths layers` leaves an empty `<stem>.layers` file next to its checkpoint: every `TinyLM` (the page, the api, the tools) then takes the one-program-a-layer path by default; `--three-programs` on the servers refuses it. `--paths ...,float` sends one batch in two through the model itself, which keeps its float loss and, measured, teaches the grids nothing.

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
| Without the stick, on any machine | `train\check_model.py` | 60 checks (53 to 54 on the CI, which has neither Google's compiled test models nor llama2.c's `.pt`): the model, its export, llama2.c's `.pt`, the vocabulary against Hugging Face's, the calibration file, the float twin of the stick, a decoding guide, a checkpoint's token list, a vocabulary of one's own (both files give the same tokens, bit for bit) and the one read next to a checkpoint, token files from a Hugging Face dataset, the exact loss of a distillation by the logits, a short training and its `--resume`, the ranges of the residual stream, the boot tasks' probe (Windows only), that the lean batch path and tinygrad's steps give the same logits under MOCKCORAL; since 3 and 4 December, the batch paths, what is sent ahead of a call and the flush of a program left begun; since 5 December, the package alone (it imports without tinygrad, its USB firmware travels with it, it knows where its files are, and it fetches a model the first time it is asked for) |

Two calibrations of the same model, in float, differ at the sixth digit: a few weights round the other way, and greedy decoding turns at the first token that changes. With its own calibration, 13 of 16 stories begin as tinycoral's; that is why the strict comparison is made with tinycoral's ranges.

## Traps found on the way

- **tinycoral keeps its calibration under a key that depends on the text, not on the model.** A second model read the first one's ranges and stopped at layer 7. Here the key contains the checkpoint.
- **tinycoral lays out the attention's weights for one query head per memory head.** The 260K has two; the general layout is in `llm_reborn.py`.
- **The fused blocks refuse any shape but 288 and 768.** Hence the `matmuls` path.
- **Under Windows, the chip's programs were built in a pool of processes**, which only works from a script guarded by `__main__`. They are now built in the current process, and kept in a file.
- **tinygrad reads its default device once, at import.** Loaded before the stick is designated, it took OpenCL on this PC. `llm_reborn` designates it again.
- **tinycoral's script for the 42M, in step-by-step mode, does a quarter of a word per second.** The same execution, compiled as one block for what stays on the processor, does 8.5.

## Leads

- **The conversation's memory on the chip.** DONE on 3 December 2026 (`attention.keep_kv`, `stories_chip.Chip(keep=True)`, `TinyLM(keep=True)` by default, `bench\kv_keep.py`): one K/V block per layer in narrow memory (six of them: 37 KB per tile) at addresses that do not move with the number of positions (64 positions per tile column), the rows a call writes read by the next; outputs byte-identical on 256 positions; a call 5.20 -> 4.26 ms on average and 8.34 -> 5.71 ms at the last. **Sent ahead (4 December 2026, `coral.runtime.prefetch`):** a call's first instruction chunk (262 KB of 315: 19 622 words at about 53 ns each) does not depend on the token, so it leaves during the stick's idle time, while the host classifies and samples; a program begun is always finished (`Chip._flush`). On a 172-token story, both together: 206 -> 290 tokens/s and 149 -> 210 words/s. What sent it back until then: up to 886 KB at the 256th: that is what takes 300 words/s down to 186 on a long story. The tinycoral project has it in mind. Measured on 29 November 2026, one call of the whole-model path: it streams 306 KB of instructions at the first position (388 KB from the 200th on), plus the memory, 3.4 KB per position; 3.2 ms at the first position, 5.2 ms at the 100th, 7.4 ms at the 200th. Two things follow: without its memory a call would still take about 3 ms, so one prompt would stay near 300 words/s; and the memory is what grows with the rows in a batch too, so that is where a memory kept on the chip would count most. It does not fit as the programs are laid out. Counted with tinycoral's own placement plan, per tile: the memory's rows occupy 24.6 KB of a tile's wide memory at the 256th position (12.3 KB at the 128th, 6.1 KB at the 64th), while 7.7 KB is free there under everything a program writes and above the weights (36.4 KB at the 128th position, 51 KB at the 64th). To keep all 256 positions the parameter limit would have to come down to 7116 units: 20 of the 42 matmuls would then be streamed at every call, 2,637 KB instead of the 885 KB of memory they would save — a loss at every position. Keeping only the first 150 positions or so would fit, and would spare the upload for texts up to that length (about a fifth of the bytes of a call on a 150-token text); that takes a fixed region that no program writes, rows written into it by the program itself, and no memory in the input: tinycoral's generator to rewrite, each attempt validated on the device, where a mistake hangs the stick until it is replugged. Left as a lead on 29 November 2026. The narrow memory has 57 KB free per tile there, so it would take a new placement in tinycoral's generator, and the certainty that the runtime leaves that memory alone between two calls.
- **Fewer instructions per call.** The stream is 314 KB at the first position and 398 KB from the 64th on, in two USB transfers. A call is bound by the link from about the 60th position on (243 MB/s over 610 KB), after 0.6 to 0.7 ms of fixed latency; the host adds 0.6 to 1.0 ms, of which the classifier (37 MB of weights read for one 288-wide vector: 0.34 ms, memory-bound; torch's matvec is 3 to 4 times slower, a preallocated buffer for the conversation's memory changes nothing). What the 398 KB is made of, counted by stage with the generator run offline: the gathers between the two 1-D layouts 101 KB (a quarter), the element-wise multiplies 51 KB, the streamed matmuls 43 KB, the residual adds 41 KB, the attention's multiplies 30 KB at one position and 53 KB from the 64th, the resident matmuls 13 KB, the slot copies 13 KB, the norms 12 KB, the broadcasts 10 KB, the identity row's reloads 9 KB (they are needed: without them the next MUL reads garbage, tinycoral measured). The generator's compaction (`local=True`) is on. Cutting this means rewriting its stages and validating each attempt on the device, where a mistake hangs the stick until it is replugged: not done unattended. A layout for the 1-D vectors that needs no gather would be the first thing to try.
- **The processor's work between two calls.** A step of the lean batch path is 8 ms of the chip's calls whatever the number of rows, and 1.6 to 3.5 ms of the processor's (4 to 16 rows): the batch gains from its rows until the two meet. On the whole-model path the sample without a guide cost 0.57 ms a step (a full sort of the vocabulary and a noise for every token); `TinyLM.pick` draws among the best k only: 14 to 21 % more tokens on TinyStories-15M. A guide is paid once per row: written as operations over all its candidates at once, it went from 40 % of a 16-row step to 20. On Windows the thread slept between the 18 calls; polling for the stick for 200 us instead (`CORAL_SPIN`) gave 16 % over 4 rows with a guide. Measures in docs\results.md, 30 November 2026.
- **One program a layer** (30 November 2026; `TinyLM(layers=True)`, `--layers` on the servers; off by default). tinycoral's generator builds the whole layer as one program (`coral/codegen/fused_layer.py`, the bytes of Google's compiler) and places six of them on the chip together: a step of the batch path makes 6 calls instead of 18. What it needs: the ranges of the residual stream, which then crosses the link in 8 bits: `train\residual_ranges.py model.bin --corpus passages.txt --percentile 99.99` writes `<stem>.res.json` next to the checkpoint (the percentile matters: read the tables in [results.md](results.md) before choosing). On the private model of the evening: +26 % over 16 rows, +34 % over 4; without a fine-tune, half of the day's gain in retention is handed back and the near repeats double. Fine-tuned under these quantizations (`train\qat.py --paths layers`, 4 million tokens), the page keeps its retention and its language (900 texts of 150 subjects: as with three programs) for +0.010 nats on the validation passages; 30 minutes of continuous pages without an error. Such a checkpoint carries an empty `<stem>.layers` file and every `TinyLM` takes this path by default (`--three-programs` to refuse it); for any other checkpoint the path stays off.
- **Repeats.** A model of this size comes back to its own words: on a private French corpus, 2.5 repeated words per 100 against 0.9 in the corpus's own pages. A guide can carry a repetition rule (a word whose five-letter root is already in the text costs a point, more when it is close), calibrated like the rest of it: count the fault on the corpus's own pages, then try strengths with the same random draws (docs\results.md, 29 November). It takes away about a third of the near repeats; past that the model makes words up, and the rest is better handled by choosing among several proposals.
- **A model in another language, or on another subject**: the recipe above. On a private corpus, it gave a model that writes in the turn of phrase of that corpus; its weights and its texts stay private.
- **Conversation**: a model of this size tuned on dialogues.
