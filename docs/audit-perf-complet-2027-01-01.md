# Audit performance complet — 2027-01-01

Objectif : gagner en rapidité ou en efficacité, sur preuves. Méthode : profils
`cProfile` en processus frais (le partage de processus fausse les mesures, voir
`docs/benchmark-2027-01-01.md`), benchmark à deux passages, mesures de
chargement/mémoire/horloge. Base : `docs/benchmark-2027-01-01.md`,
`docs/audit-optimisations-2027-01-01.md`, `docs/LIMITES.md`.

## Chiffres de référence (clock max, TPU réel)

| Mesure | Valeur |
|---|---|
| Classify MobileNetV2 | 2,38 ms (20 itérations/passage, écart 0,1 %) |
| Detect SSD COCO | 7,16 ms (écart 0,1 %) |
| LLM solo TinyStories-15M | 473–480 tok/s |
| LLM solo fr-base-16k | 575–577 tok/s |
| LLM solo TinyStories-260k (matmuls) | 103–105 tok/s |
| LLM batch ×8 (50 tok) | 764–799 tok/s agrégés |
| Chargement TinyLM (cache chaud) | 0,67 s, RSS 372 Mo |
| Chargement Classifier | 0,10 s ; 1er classify 12,5 ms, régime 2,32 ms |

## Constats par sous-système

### 1. Vision — au plafond matériel
Profile 20 classify : 0,043 s / 0,048 s dans `usbdev.end()` (transfert + chip).
Python (argsort, buffers, `run_bytes`) < 10 %. `load_image` (PIL/LANCZOS) est
hors mesure des exemples ; à comptabiliser si l'on mesure bout-en-bout.
- `Clock high` (250 MHz) : 3,84 ms contre 2,33 ms en `max` : l'overhead USB
  domine à basse fréquence. **Décision (2027-01-01) : objectif = max tok/s, pas
  l'économie d'énergie — 500 MHz partout.** Les classes `coral_reborn` et le
  défaut `CORAL_CLOCK` partaient en `high` : corrigés, défaut `max` partout.
  500 MHz est le plafond du diviseur `scu_ctrl_3[29:28]` (2 bits, 0 = le plus
  rapide, bit 30 AXI déjà au max) ; aucun registre PLL n'est exposé dans
  `coral/regs.py`, donc pas de voie sûre au-delà (overclock PLL non documenté,
  risque de thermal shutdown / hang).

### 2. LLM solo — plafond de bande passante hôte
- `step()` Python : ~0,85 ms/token, quasi tout la projection finale
  `out_w @ h_norm` ([32000×288] float32 = 36,9 Mo lus par token).
- `usbdev.end()` : ~0,6 ms/token (exécution + prefetch, déjà pipeliné).
- Prefill ≈ décodage par position : un prompt de ~240 mots (~300 tokens) coûte
  ~578 ms pour 10 tokens générés, soit ~1,9 ms/position contre 2,1 ms/token en
  décodage. **Aucune parallélisation entre positions du prompt** (un programme
  chip par position). Le prefill est donc linéaire, pas un goulot relatif.
- Premier appel : 12,5 ms vs 2,32 ms en vision, ~415 vs 473–480 tok/s en LLM —
  coût unique (programmes, upload paramètres), déjà réduit par la quantification
  par ligne (PR #44).

### 3. Batch — hôte déjà vectorisé, lever = chemin chip
Profile batch ×8, 50 tokens, 0,607 s :
- `usbdev.end()` 0,155 s + `_submit` 0,069 s (37 % : chip + transfert).
- `FusedNumpy.__call__` 0,120 s de tottime : attention déjà vectorisée
  (matmuls batchés, `q` pré-scalé, `Kt` contigu, softmax in-place possible mais
  gain < 1 %). Les `rms`/`rope`/softmax numpy par couche sont le reste, non
  évitables sans déplacer l'attention sur le chip.
- `argpartition` 0,049 s : top-k de sélection — incompressible en numpy.
- **Le seul vrai levier batch** : le chemin `FusedLayers` (un programme par
  couche, résiduel sur le chip) — mais il exige des checkpoints fine-tunés
  avec `.layers`/`.res.json` ; `stories15M.bin` ne les a pas, il reste en
  `FusedNumpy`. C'est un chantier d'entraînement, pas de code.

### 4. Chargement et mémoire
- Cache de programmes `v2` (zlib) : 14,7 Mo, chargement chaud 0,38–0,67 s.
  Sans cache : génération 34,3 s (mesuré). Le cache est le gain d'efficacité
  dominant au démarrage ; le garder, ne pas le « nettoyer ».
- RSS : 372 Mo à chaud pour le LLM 15M. Aucune fuite observée sur 6 générations
  consécutives (stables 468–485 tok/s).

### 5. Ce qui n'est pas une piste (mesuré ou déjà fait)
- `out_w` en float16 : 424 → 25 tok/s (pas de GEMV fp16) — rejeté.
- Micro-allocations (`rms`, copies cos/sin, `time.perf_counter()`) : µs par token.
- Plan runtime : mis en cache (`_rt_plan`), prefetch actif, `keep`-KV sur chip.
- NLP : pas de perf à optimiser — pas de modèle réel (voir `docs/LIMITES.md`).

## Pistes, par priorité

### P1 — Projection finale sur le chip
Déporter `out_w @ h_norm` dans un programme chip (pattern `FusedArgmax` déjà
présent côté batch). Gain estimé : +20–25 % de tok/s solo (supprime ~0,85 ms
sur ~2,1 ms/token). Risques : nouveau programme, quantisation de `out_w` à
valider **bit-à-bit** contre le modèle de référence (`--check`) et accord
d'argmax sur plusieurs centaines de tokens ; cohérence avec `keep`-KV.
Critère d'acceptation : sortie greedy identique sur 200 tokens, gain mesuré en
processus frais, tests verts.

### P1 — Prefill parallèle multi-clés (si 2 clés dispo)
Les positions du prompt sont indépendantes jusqu'à la KV ; avec 2 clés, un
second processus pourrait pré-remplir une moitié. Complexité élevée, gain
linéaire seulement sur le prefill (~1,9 ms/position). À ne faire que si un
cas d'usage long-prompt domine.

### P2 — `FusedLayers` pour TinyStories-15M
Fine-tune QAT avec les ranges résiduels (`.layers`/`.res.json`) pour passer le
batch de `FusedNumpy` à `FusedLayers`. Gain attendu : le batch ne paie plus
les `rms`/`rope`/softmax numpy. Chantier entraînement, hors périmètre code.

### P2 — Pipelinage vision multi-images
Exposer `AsyncBatch` dans `coral_reborn` (`run_batch`) : amortir la soumission
USB par image en streaming. Gain de débit, pas de latence unitaire.

### P3 — Nettoyage fait le 2027-01-01
Scripts morts supprimés, `cv2` en extra `[video]`, limites documentées.

## Recommandations immédiates (sans code)
- Toujours mesurer en processus frais ; le partage vision/LLM dans un processus
  divise le solo par ~2,3 (205 vs 473 tok/s).
- 500 MHz partout (défaut désormais `max` dans `coral_reborn` et `CORAL_CLOCK`).
- Ne jamais supprimer `tinycoral/models/*.pickle.z` : 34,3 s de génération
  économisés par chargement.
