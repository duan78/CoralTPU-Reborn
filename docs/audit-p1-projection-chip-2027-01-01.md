# Audit P1 : projection finale sur le chip — faisabilité

Suite de `docs/audit-perf-complet-2027-01-01.md` (P1 : déporter
`out_w @ h_norm` du solo sur le chip, +20–25 % de tok/s estimé).
Vérifié dans le code et par mesures, 2027-01-01.

## Ce qui existe déjà

- `coral/fused.py:57` `argmax_block()` : la classification entière comme un
  bloc chip (grille vocabulaire 160×200, pooling 8 → 20×25 blocs de 64 ids),
  poids quantifiés uint8 (9,2 Mo), rendant des **ids de tokens**, pas des
  logits.
- `coral/nn.py:52` `FusedArgmax` : quantifie l'entrée, lance le bloc, raffine
  les maxima de blocs côté hôte avec les activations float.
- `llm_reborn.py:298` `quantize(..., argmax_on_chip=False)` : le flag existe,
  mais **aucun appel de production ne l'active** (`bench/paths_agree.py`
  passe `False`). Le chemin solo (`stories_chip.Chip.step`) et `FusedNumpy.__call__`
  font la projection en numpy float32.

## Pourquoi ça ne se branche pas tel quel sur le solo

1. **Conflit de mémoire large.** Les programmes du modèle entier occupent la
   mémoire wide des 16 tuiles (couches, KV gardé). Le bloc argmax (9,2 Mo
   uint8) ne peut pas cohabiter : le runner (`coral/tpu.py`) place les poids
   au-dessus d'un `floor` et évince ce qui dépasse. Relire les poids argmax à
   chaque token annulerait le gain ; les relire une fois par génération
   réinitialiserait le KV gardé (rejeu de toutes les positions, 2–6 ms
   chacune).
2. **Greedy uniquement.** `FusedArgmax` renvoie un id. Le solo supporte
   température/top-k/guide (`_chip_stream`, `_choose`) qui exigent les
   logits complets. Déporter sans les logits = dégrader le décodage.
3. **Calibration.** Le bloc exige les ranges `ispan("output")`/`span("output")`
   de `quantize()` ; le solo utilise ses propres quants `qm`/`qb` (résiduels,
   entrée/sortie par position). Réconcilier les deux quantisations demande un
   travail de calibration, pas un branchement.

## Pourquoi le batch n'a pas besoin de ça

Mesuré : projection hôte B=8 = **4,01 ms/étape** (~0,5 ms/token) contre
~12 ms d'étape. En batch, la projection est déjà amortie ; le bloc argmax
remplaçait un classifieur tinygrad de 53 ms (note de `FusedNumpy`), pas le
GEMM numpy actuel. Gain potentiel < 7 % d'étape, pour un risque de
régression de décodage. **Non prioritaire.**

## Alternatives testées/rejetées pour le solo

- float16 `out_w` : 424 → 25 tok/s (pas de GEMV fp16 dans numpy).
- Allocation des temporaires (`rms`, copies) : µs/token, négligeable.
- `out=` préalloué pour le GEMV : gain µs, pas un commit.

## Verdict

Le P1 est **faisable seulement comme un nouveau chemin greedy-dédié** :
programme argmax résident dans un slot de mémoire wide dédié, KV gardé
conservé, calibration `qm`/`qb` alignée, et le chemin température/top-k
restant sur la projection hôte. C'est un prototype de plusieurs jours avec
critère d'acceptation strict (sortie greedy identique sur 200 tokens +
gain mesuré en processus frais), pas un branchement. Tant que ce prototype
n'est pas validé, le solo reste à 473–480 tok/s et c'est le plafond
documenté.

Levier suivant plus sûr : `FusedLayers` pour TinyStories-15M (fine-tune QAT
avec `.layers`/`.res.json`) — gain batch via le résiduel sur le chip, sans
toucher au décodage greedy.

## Test empirique (2027-01-01, `bench/p1_argmax_probe.py`)

Sonde sur le chip réel, processus frais, activation réelle d'un `Chip.step` :

- Le bloc argmax n'est **planifié que pour `Mp > 1`** (`coral/fused.py:101`
  exclut `kind == "argmax"` quand `Mp == 1`) : le solo M=1 est exclu par
  construction, pas seulement par prudence.
- En batch (M=16) : **32,7 ms/appel** en régime établi (2,0 ms/row),
  contre **4,01 ms/étape** pour la projection hôte à B=8. ~8× plus lent.
- **Désaccord greedy** sur l'échantillon testé : le bloc renvoie le token
  30536, la projection hôte 8099. (Calibration des quants du bloc vs
  `qm`/`qb` du solo non alignée — un autre travail avant même la vitesse.)
- Cohabitation OK : un `Chip.step` après le bloc est identique (1,3 ms).

Conclusion : le P1 tel quel est **abandonné avec preuve** — ni plus rapide,
ni fidèle. Le solo reste sur la projection hôte ; le prochain levier réel
est `FusedLayers` (fine-tune), pas la classification sur le chip.
