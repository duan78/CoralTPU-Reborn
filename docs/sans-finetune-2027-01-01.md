# Sans fine-tune : ce qui reste à tester/réaliser — 2027-01-01

Poursuite de `docs/exp-perf-2027-01-01.md` : leviers sans entraînement,
testés sur le chip réel. Deux gains livrés, deux blocages prouvés.

## Livré

### Sampling limité à `CANDIDATS` (solo)
`TinyLM.pick()` échantillonnait sur les 32 000 logits quand `top_k <= 0`
(Gumbel + argmax sur tout le vocabulaire) : **334 tok/s** à température 0,8
contre 460 en greedy. Le batch limitait déjà à `CANDIDATS = 256`.
Correction : le solo tire maintenant parmi les 256 meilleurs (argpartition).
Mesuré : **428–434 tok/s** (+29 %), greedy inchangé, 98→100 tests OK.
Distribution tronquée à top-256, comme `_choose` et le batch — comportement
documenté dans le docstring.

### `load_image(..., resample=...)`
Le resize LANCZOS force 25,6 ms sur une source 2000×2000 (chip : 2,38 ms).
BILINEAR fait 9,5 ms mais a changé la top-1 sur 1 image sur 6 (`pets.jpg`,
faible confiance) : **défaut conservé (LANCZOS)**, paramètre opt-in ajouté,
2 tests unitaires.

## Blocages prouvés (ne pas retenter sans nouveau travail)

### Batch B=2 : structurel
`coral/codegen/fused.py:plan()` ne connaît que deux formes : Mp=1
(FULLY_CONNECTED) et Mp≥16 (conv, place réservée pour Mp=256). Le bucket
`coral/programs.py:29` (`next(m for m in GRIDS if M <= m)`) envoie donc
tout M>1 vers 16 rangées. B=2 (203 tok/s) est pire que B=1 (341 tok/s).
Corriger = ajouter des formes conv Mp=2/4/8 au codegen : projet, pas réglage.

### `batch_classify.py` : threads sur une seule clé
L'exemple lance `ThreadPoolExecutor` sur un `Classifier` unique : le driver
verrouille une clé par processus, les threads partagent le même `EdgeTPU`
et se disputent les transferts. À ne pas utiliser en l'état ; la voie
propre est le pipelinage (resize de l'image N+1 pendant le chip de N) ou
un `Program.run_batch()` (cf. audit perf, P2).

## Restant, sans fine-tune (par ROI)

1. ~~**Pipeliner resize + chip en vision**~~ — testé le 2027-01-01 : 34,4 → 30,2
   ms/image sur sources 2000×2000 (12 %, GIL). Pas de feature à en faire ;
   le resize parallèle des threads de `batch_classify.py` (corrigé, voir
   ci-dessous) couvre déjà ce cas.
2. **Formes conv Mp=2/4/8** : élimine l'anomalie B=2 et améliore B=4.
   Cause racine mesurée le 2027-01-01 : `GRIDS` (`coral/codegen/conv.py:15`)
   ne définit que 16/32/64/128/256 — `fused.programs(2|4|8)` échoue en
   `KeyError` dans `set_limit`/`ConvGeom`. Il faut ajouter des grilles
   (1×2, 2×2, 2×4) et valider le layout tuile/anneau 256 octets, puis
   bit-à-bit (`bench/paths_agree.py`) + réel. Travail de codegen, plusieurs
   heures, risque de régression sur les formes existantes.
   **Preuve d'impossibilité en forme conv** (vérifiée le 2027-01-01) :
   `ConvGeom.hp = H // 4` et `wp = W // 4` — les grilles doivent être des
   multiples de 4×4 sur le réseau de 16 tuiles. Mp<16 ne peut pas exister
   en forme conv ; il faudrait une autre forme (FC batchée), pas une
   grille de plus. L'anomalie B=2 est donc structurelle, pas un réglage.
3. ~~**B=64+** : `argmax_from=64` active l'argmax chip~~ — testé : B=64 en
   régime établi ~1 918 tok/s contre 1 565 pour B=32. Le seuil ne dégrade
   pas (le premier passage est gonflé par la génération de programmes).
4. **Serveurs** (`examples/llm_server.py`) : auditer le hot path HTTP
   (sérialisation, santé) — non mesuré à ce jour.
5. **Vision `run_batch`** : exposer `AsyncBatch` dans `coral_reborn`.

## Corrigé le 2027-01-01

- **Prefill partagé en batch** : 4 prompts longs identiques = 822 ms
  (prefill + 10 tokens) contre 1 302 ms pour 4 prompts distincts (-37 %,
  copie de la rangée 0 vers les autres, `llm_reborn.py:385`). Batcher des
  prompts à préfixe commun profite du partage ; le prefill reste sinon
  séquentiel, une position par programme complet (~1,9 ms/position).
  Chunking multi-positions = programmes multi-positions (codegen), même
  classe de chantier que les grilles Mp<16.
- `examples/batch_classify.py` : verrou autour de `clf.classify()` — les
  appels chip se sérialisent, la préparation hôte reste parallèle
  (vérifié : 4/4 images, bonnes classes). Sans le verrou, deux transferts
  USB simultanés sur la même clé risquent de la bloquer.
- `argmax_from` désactivé par défaut (`1 << 30`) : mesuré sur le chip,
  l'argmax chip n'apporte rien en régime établi (B=64 : 1 868 vs 1 874
  tok/s agrégés, chemin FusedNumpy), coûte au premier passage et à
  B=128, et fait basculer sur le chemin tinygrad qui perd guide et token
  list. B=128 régresse d'ailleurs sous B=64 (1 140–1 820 contre
  1 792–1 987 tok/s agrégés) : **B=64 est le point optimal mesuré**.
  Réactiver avec `argmax_from=64`.

## Non-pistes (testées/rejetées)
- `keep=False`, `tokens=False`, sans prefetch : tous plus lents que les
  défauts (cf. `docs/exp-perf-2027-01-01.md`).
- Projection finale sur le chip : P1 abandonné avec preuve
  (`docs/audit-p1-projection-chip-2027-01-01.md`).
- Overclock > 500 MHz : plafond du diviseur, aucun registre PLL exposé.
- Firmware plus récent : identique à l'upstream depuis 2020.
