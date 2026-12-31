# Limites actuelles — 2027-01-01

État vérifié sur le TPU réel (USB-C, `clock=max`) et dans le code. Complète
`docs/benchmark-2027-01-01.md` (mesures) et `docs/audit-optimisations-2027-01-01.md`
(pistes). Version du paquet : 0.6.0.

## Matériel et driver

- **Une clé à la fois par processus.** Le driver pose un verrou (`.coral.lock`) :
  deux `EdgeTPU` sur la même clé dans le même ou deux processus font planter la
  clé. Conséquence mesurée : partager un processus entre modèles vision et LLM
  fausse les performances (solo 15M à ~205 tok/s au lieu de 473–480 en processus
  frais). Multi-clés possible via `index=k` / `CORAL_DEVICE_INDEX`, une instance
  par clé.
- **Firmware perdu à chaque mise sous tension.** Le firmware USB n'est pas persistant
  en RAM : `coral-boot.service` (installé par `setup.sh`) le renvoie au boot et à
  la détection, sinon `python -m coral.dfu` à la main.
- **Modèles stateful dangereux.** `keras_lstm_mnist_ptq_edgetpu.tflite` et
  `efficientdet_lite3x` ont bloqué la clé (replug requis). `bench/anatomy.py` les
  refuse. Ne pas les relancer.
- **Permissions udev** : la règle `0666` n'est pas appliquée sans `sudo` sur la
  machine de dev ; le service de boot reste la voie de repli.

## LLM

- **Premier appel coûteux.** Le premier `generate()` paie le travail unique
  (programmes, upload des paramètres) ; depuis la quantification d'embedding par
  ligne (PR #44), il tourne à ~415 tok/s au lieu de ~65, contre 473–480 en régime
  établi. Les benchmarks mesurent après warmup.
- **Projection finale côté hôte.** `out_w` [32000×288] est multiplié en numpy à
  chaque token (36,9 Mo lus) : c'est le plafond actuel du solo (~480 tok/s sur
  TinyStories-15M). Déporter sur le chip = P1 de l'audit, non fait.
- **Modèles qui ne tiennent pas sur le chip.** `tinystories42m` (25 Mo de couches)
  ne passe pas sur le chip ; `tinystories260k` tombe sur le chemin `matmuls`
  (103–105 tok/s mesurés). Le chemin `chip` exige la forme TinyStories-15M
  (dim 288, 6 couches).
- **Batch : débit agrégé, pas latence.** Batch ×8 : 764–799 tok/s agrégés, soit
  ~95 tok/s par prompt — utile pour le débit, pas pour l'interactivité.
- **Mesures d'endurance anciennes.** Le « 306 tok/s sur 120 s » et « 2 691 tok/s
  en batch de 128 » du README datent d'autres passes ; le benchmark du 1er
  janvier ne les reproduit pas (batch ×8, pas ×128). Ne pas les citer comme
  chiffres actuels sans re-mesure.

## Vision

- **Latence = chip + USB.** Classify 2,38 ms et detect 7,16 ms (médianes, 1er
  janvier) : ~90 % est dans le transfert/calcul chip, pas Python. Pas de
  pipelinage multi-images exposé dans `coral_reborn` (P2 de l'audit).
- **Post-processing sur le chip** pour les détecteurs `*_postprocess_*` ; les
  autres modèles Google passent par `host_graph.py`.

## NLP (`coral/nlp/`)

- **Pas de modèle réel.** Les embeddings sont déterministes (hachage), pas un
  Sentence-BERT ; `_load_model()` est un placeholder dans `coral_embeddings.py`,
  `text_classifier.py`, `quantized_models.py`. BM25 et la classification par
  règles sont fonctionnels, mais rien de ce module n'est « sur le TPU » :
  tout tourne en numpy côté hôte. Ne pas présenter `coral/nlp` comme production
  tant que le P1 qualité de l'audit n'est pas fait.
- **Monitoring honnête** depuis la PR #42 : aucune métrique simulée (plus de
  `np.random`) ; sans opérations enregistrées, les compteurs valent 0.

## CI et installation

- **CI sans clé.** Les jobs GitHub Actions tournent en mode mock / wheel seule :
  ils prouvent l'import, les tests et la première utilisation, pas la
  performance sur le vrai matériel. Toute mesure de perf doit être refaite à la
  main sur la clé branchée.
- **Linux dépend de tinygrad** pour les bindings libusb (extra `[tinygrad]`,
  figé sur un commit) ; la voie sans tinygrad n'existe que sur Windows (WinUSB).
  Les chemins batch (fused, un programme par couche) et l'entraînement exigent
  tinygrad.
- **`tokenizers<1`** : pinné dans l'extra `[train]` ; la compatibilité 1.0 n'est
  pas validée (gardes `compile()` en place, pin conservé).
- **Dépendances optionnelles** : `cv2` n'est plus importé sans garde —
  `examples/realtime_detect.py` exige l'extra `[video]` (opencv-python-headless).

## Ce qui a été nettoyé le 2027-01-01

- Supprimés : `bench/object_detection_benchmark.py` (cv2 absent, remplacé),
  `scripts/full_benchmark.py` (remplacé par `bench/full_benchmark.py`),
  sorties JSON racine figées (`benchmark_results.json`,
  `final_benchmark_results.json`) — désormais gitignorées, régénérables.
- Local : `__pycache__` nettoyés ; `.venv` (3,7 Go) et les caches de programmes
  `tinycoral/models/` (ignorés par git) conservés : ils accélèrent les
  régénérations, ils ne polluent pas le repo.
