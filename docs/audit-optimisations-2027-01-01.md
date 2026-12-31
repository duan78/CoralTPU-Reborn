# Audit d'optimisation — 2027-01-01

Mesures sur le TPU réel (USB-C, `clock=max`), profils `cProfile` en session, benchmark
complet dans `docs/benchmark-2027-01-01.md` (classify 2,38 ms, detect 7,16 ms,
LLM solo 473–577 tok/s, batch ×8 764–799 tok/s agrégés, écarts entre passages 0,1–1,7 %).

## Verdict global

Le chemin chaud est déjà optimisé : plan de runtime mis en cache, prefetch du premier
chunk, KV gardé sur le chip, embedding quantifié par ligne à la demande (PR #44),
modèles vision à ~90 % de temps USB/chip. Il ne reste pas de micro-optimisation Python
sûre à > 5 % sur vision ni sur le solo. Les leviers restants sont structurels (P1/P2)
ou hors périmètre (NLP).

## Ce que les profils montrent

### Vision (`Classifier.classify`, 20 appels)
- 0,043 s sur 0,048 s dans `usbdev.end()` : le temps est le transfert + le calcul chip.
- Python (argsort, `tensor()`, `run_bytes`) : < 0,005 s. **Rien à gagner côté hôte.**
  Seul levier : le pipelinage multi-images (batch USB), déjà possible via `AsyncBatch`
  côté runtime mais non exposé dans `coral_reborn` — P2.

### LLM solo (`stories_chip.Chip.step`, 30 tokens)
- `step()` Python : ~0,85 ms/token — dominé par la projection finale
  `out_w @ h_norm` : matrice [32000 × 288] float32 = 36,9 Mo lus par token.
  C'est une limite de bande passante mémoire hôte, pas du code.
- `usbdev.end()` : ~0,6 ms/token (2 appels par step : exécution + prefetch).
- `inputs()` : < 0,05 ms/token après la quantification par ligne (PR #44).
- `quants()`, `time.perf_counter()`, `_chip_lost()` (comparaison d'attribut) : négligeables.

### NLP (`coral/nlp/`)
- Embeddings, classification, BM25 tournent en numpy côté hôte. `generate()` est un
  embedding déterministe de hachage, pas un vrai modèle : `_load_model()` est un
  placeholder (idem `quantized_models.py`, `text_classifier.py`). C'est un problème de
  **qualité/honnêteté**, pas de performance. P1 qualité, pas perf.

## Idées testées et rejetées (avec preuve)

| Idée | Résultat mesuré | Verdict |
|---|---|---|
| Projection finale `out_w` en float16 (moitié de bande passante) | 424 → **25 tok/s** ; texte identique mais numpy n'a pas de GEMV fp16 sur cette CPU (repli lent) | Rejeté |
| Garde `ASYNC_OUT_MAX` dans `_async_plan` (bascule synchrone) | Casse 3 tests : la séquentialisation se fait déjà par segment dans `_executer` | Rejeté (PR #43) |
| Bench LLM en un seul processus après les modèles vision | Solo 15M à ~205 tok/s contre 473–480 en processus frais | Mesure faussée, pas une régression ; le bench isole chaque modèle |

## Pistes restantes, par priorité

### P1 — Projection finale sur le chip (gros gain potentiel, risque moyen)
Déporter `out_w @ h_norm` dans un programme chip (comme `FusedArgmax` côté batch).
La moitié du temps hôte par token disparaîtrait (~+20–25 % de tok/s solo estimé).
Risque : nouvel exécutable, quantisation de `out_w` à valider bit-à-bit contre le
modèle de référence (`--check`), et le `keep`-KV doit rester cohérent. À prototyper
hors du chemin stable, avec tests d'accord d'argmax sur plusieurs centaines de tokens.

### P1 — Qualité NLP (pas de la perf)
Brancher un vrai modèle d'embedding quantifié Edge TPU (ou au minimum documenter
explicitement que l'implémentation actuelle est un placeholder déterministe) et
remplacer les `_load_model()` placeholder. Sans cela, `coral/nlp` ne doit pas être
présenté comme production.

### P2 — Batch : profiler les étapes hôte `FusedNumpy`
Batch ×8 à 764–799 tok/s agrégés (~1,7× le solo). Profiler `_batch_stream` pour voir
si les matmuls numpy entre programmes chip dominent ; si oui, passer plus de travail
dans les programmes chip (chemin `layers`, déjà présent pour les checkpoints dotés
des ranges résiduels).

### P2 — Vision : exposer le batch USB dans `coral_reborn`
`AsyncBatch` existe dans le runtime ; un `Program.run_batch()` amortirait le coût de
soumission USB par image en streaming vidéo. Gain attendu modeste (le temps est chip),
utile surtout pour le débit, pas la latence unitaire.

### P3 — Nettoyage
- `bench/object_detection_benchmark.py` et `examples/realtime_detect.py` importent
  `cv2`, absent de l'environnement : scripts morts ici. Dépendance à déclarer
  (optionnel) ou scripts à retirer.
- `scripts/full_benchmark.py` est un ancien script bas-niveau, remplacé par
  `bench/full_benchmark.py`. À supprimer pour éviter la confusion.

## Non-pistes (déjà fait, ne pas re-optimiser)
Plan `_rt_plan` en cache, prefetch, `keep`-KV sur le chip, chunking des instructions
(`OUT_CHUNK`), garde `ASYNC_OUT_MAX` par segment, quantification d'embedding par ligne,
`Classifier.classify` déjà en argsort top-k. Le `git log` des derniers mois couvre
chaque fois ces sujets avec mesures.
