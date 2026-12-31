# Benchmark complet — 2027-01-01

TPU réel branché en USB-C, `clock=max`, deux passages par méthode (pass 0 puis pass 1),
warmup jeté avant chaque méthode. Données brutes : `results/benchmark-2027-01-01.json`.

| Méthode | Pass 0 (min / moy / max / médiane) | Pass 1 | Écart médianes |
|---|---|---|---|
| `classify_mobilenet_v2` | 2.34 / 2.39 / 2.45 / 2.38 ms | 2.29 / 2.38 / 2.45 / 2.38 ms | 0.1 % |
| `detect_ssd_coco` | 6.83 / 7.08 / 7.29 / 7.16 ms | 6.83 / 7.13 / 7.29 / 7.16 ms | 0.1 % |
| `llm_solo_tinystories15m` | 477.9 / 472.9 / 467.9 / 472.9 tok/s | 482.2 / 480.2 / 478.2 / 480.2 tok/s | 1.5 % |
| `llm_solo_tinystories260k` | 103.9 / 103.0 / 102.2 / 103.0 tok/s | 105.0 / 104.8 / 104.7 / 104.8 tok/s | 1.7 % |
| `llm_solo_fr-base-16k` | 579.1 / 577.2 / 575.4 / 577.2 tok/s | 575.1 / 574.5 / 573.9 / 574.5 tok/s | 0.5 % |
| `llm_batch_tinystories15m_x8` | 0.501 s (798.7 tok/s agr.) | 0.523 s (764.1 tok/s agr.) | 4.4 % |

## Lecture

- Les écarts entre passages indiquent la stabilité : < 5 % = reproductible, au-delà = chauffe/état. Ici : 0,1–1,7 % partout, batch 4,4 % sur les secondes.
- Le LLM solo est mesuré après warmup ; le coût unique du premier appel (quantification des lignes d'embedding, désormais par ligne à la demande) n'entre pas dans ces chiffres.
- Chaque modèle LLM tourne dans un processus frais : en un seul processus, après les modèles vision, le solo 15M tombait à ~205 tok/s (contre 473–480 frais) — l'état laissé par le stick fausse la mesure, à ne pas reproduire.
- `fr-base-16k` (577 tok/s) dépasse TinyStories-15M (477 tok/s) ; `tinystories260k` (104 tok/s) passe par `matmuls`, pas par le chemin chip. Le batch x8 atteint 764–799 tok/s agrégés, soit ~1,7x le solo.
