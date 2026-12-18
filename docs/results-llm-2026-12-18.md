# Benchmark petits LLM — Coral TPU — 18 décembre 2026

**Machine** : mini-NucBox-M7-Ultra — Ubuntu 24.04.5, noyau 7.0.0-44-generic, Ryzen 7 PRO 6850U, 12 Go RAM.
**Clé** : Coral USB (`18d1:9302`), runtime CoralTPU-Reborn branche `linux-full-models` (`e1c8afb` codé avant ce test).
**Outil** : `bench/llm_check.py <modèle> --no-upstream --no-float --batch 16|128` (horloge max 500 MHz).
**Prompt** : « Once upon a time », 80 jetons gloutons ; batch = prompts multiples (température 0,8, seed 0).
**Validation** : tous les contrôles internes (`PASS`) et `ALL PASS` pour les 6 modèles, en batch 16 et en batch 128.

| Modèle | Poids couches | Chemin | Solo glouton (tok/s) | Batch 16 (tok/s) | ms/pas @16 | Batch 128 (tok/s) | ms/pas @128 | Ready |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| tinystories260k | 0.23 Mo | matmuls | 101.6 | 1346 | 11.9 | 5477 | 23.4 | 0.1 s |
| tinystories15m | 5.97 Mo | chip | 512 | 1501 | 10.7 | 2711 | 47.2 | 5.2 s |
| tinystories-fr-11m | 5.97 Mo | chip | 618 | 2135 | 7.5 | 3982 | 32.1 | 5.2 s |
| tinystories-fr-11m-layers | 5.97 Mo | chip / un programme par couche | 616 | 3049 | 5.2 | 4835 | 26.5 | 5.2 s |
| fr-base-16k | 5.97 Mo | chip | 619 | 1780 | 9.0 | 3386 | 37.8 | 5.2 s |
| tinystories42m | 25.30 Mo | matmuls (poids sur USB à chaque pas) | 10.0 | 104 | 153.7 | 265 | 483.3 | 0.1 s |

## Points clés

- Les cinq modèles qui tiennent sur la puce (`chip`) tournent entre **512 et 619 tok/s en solo** ; le français `fr-11m-layers` atteint **4 835 tok/s en batch 128** (26,5 ms par pas).
- `tinystories15m` : 512 tok/s solo, 1 501 en batch 16, 2 711 en batch 128 — cohérent avec le benchmark du 17 décembre.
- `tinystories260k` (chemin `matmuls`, pas de chemin `chip`) : 101 tok/s solo mais **5 477 tok/s en batch 128**.
- `tinystories42m` (25,3 Mo de poids traversant l'USB à chaque pas) : 10 tok/s solo, 104 en batch 16, 265 en batch 128 (483 ms par pas).
- Tous les contrôles `llm_check` sont PASS : déterminisme glouton, reproductibilité du seed, cohérence après le batch (les poids ont été réécrits sur la puce), et pour `stories15M` le texte de `stories_chip.py` de tinycoral.

## Limite de taille pour tenir entièrement sur la puce

- Budget du runtime : `ON_CHIP = 7 400 000` octets de **poids de couches** (16 tuiles de 496 640 B ; embeddings, normes et classifieur restent sur le PC).
- Architecture du 15M (dim 288, hidden 768, 6 têtes) : **une couche = 995 328 paramètres de poids** ; 6 couches = 5 971 968 B (15M actuel) ; **7 couches = 6 967 296 B → tient** ; 8 couches = 7 962 624 B → ne tient pas.
- En paramètres totaux (vocab 32 000, embeddings 9 216 000 partagés) : 6 couches ≈ **15,19 M** ; 7 couches ≈ **16,19 M** ; 8 couches ≈ 17,18 M (hors limite).
- Le code actuel (`shape_ok`, ligne 741 de `llm_reborn.py`) impose `n_layers <= 6` et `stories_chip` code `plan(6)` en dur : le maximum **réellement exécutable aujourd'hui** par le chemin `chip` est donc le 15M (6 couches). Pour atteindre 7 couches (~16,2 M paramètres), il faut généraliser le générateur (`plan(6)` → `plan(n_layers)`) puis valider sur la clé.

## Commandes de reproduction

```bash
cd ~/CoralTPU-Reborn
../coralvenv/bin/python bench/llm_check.py tinystories15m --no-upstream --no-float --batch 16
../coralvenv/bin/python bench/llm_check.py tinystories-fr-11m-layers --no-upstream --no-float --batch 128
# logs : results/2026-12-18-linux/llm_*_b16.txt et llm_*_b128.txt
```
