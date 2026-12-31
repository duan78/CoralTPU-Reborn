# Coral reborn

[English](README.md) | **Français**

[![CI](https://github.com/duan78/CoralTPU-Reborn/actions/workflows/ci.yml/badge.svg)](https://github.com/duan78/CoralTPU-Reborn/actions/workflows/ci.yml)
[![Windows 11](https://img.shields.io/badge/Windows-11%20test%C3%A9-0078D6?logo=windows&logoColor=white)](#démarrage-rapide)
[![Ubuntu 24.04](https://img.shields.io/badge/Ubuntu-24.04%20test%C3%A9-E95420?logo=ubuntu&logoColor=white)](#démarrage-rapide)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](#démarrage-rapide)
[![bâti sur tinycoral et tinygrad](https://img.shields.io/badge/b%C3%A2ti%20sur-tinycoral%20%2B%20tinygrad-8A2BE2)](#crédits-et-licences)
[![Licence : MIT](https://img.shields.io/badge/Licence-MIT-yellow.svg)](LICENSE)

**Donner une seconde vie à une clé Google Coral USB Accelerator.** Faire tourner un modèle de langage de 15 millions de paramètres jusqu'à 603 jetons/s (4 608 jetons/s par lot de 128) et le modèle français 11M à 686 jetons/s en solo (jusqu'à 6 520–6 758 jetons/s par lot de 128), le charger à chaud en 0,38 s, le servir par une API au format OpenAI, entraîner votre propre mini modèle sur un processeur, et relancer les modèles compilés il y a des années — depuis Python 3.12 sous Windows ou Linux, sur une chaîne entièrement ouverte : WinUSB sous Windows, libusb (sans gasket) sous Linux, pas de DLL libusb à chercher, pas de pilote de 2021.

![Le chat sur la clé, et le serveur au format OpenAI interrogé par le client officiel openai](docs/images/demo.png)

*Sortie réelle, rien retouché : TinyStories-15M, toutes les matrices sur la puce, écrit une histoire dans un terminal ; la même clé répond au client officiel `openai` par `examples\llm_server.py`.*

## Pourquoi

La clé Coral USB Accelerator (2019) est un Edge TPU sur une clé USB. Sa pile officielle est figée : Python 3.9 au maximum, un `edgetpu.dll` de 2021, une libusb patchée à la main, un compilateur fermé et un dépôt abandonné.

[tinycoral](https://github.com/FrederikRogalski/tinycoral) a tout reconstruit : un pilote USB en Python pur, un générateur de programmes écrit depuis le jeu d'instructions reconstruit, et [tinygrad](https://github.com/tinygrad/tinygrad) comme cadre de calcul. Depuis le 3 décembre 2026, son paquet `coral` vit dans ce dépôt (`coral\`, MIT, depuis le commit 6079494 de tinycoral) avec le portage Windows, les correctifs du runtime et notre propre travail sur son générateur : plus rien ici n'a besoin d'une copie de tinycoral, et ses tests, exemples et outils restent facultatifs. Ce dépôt est ce qui rend la clé utilisable au quotidien :

- un **pilote USB natif sur chaque système** : WinUSB sous Windows (plus de libusb, plus de DLL à chercher), libusb via tinygrad sous Linux (sans module gasket ni apex) ;
- un **outil de démarrage** qui envoie le firmware, le relit et redémarre le port ;
- **la vision, de bout en bout** : détection d'objets et classification d'images avec les modèles compilés de Google ;
- **le langage** : `TinyLM`, un point de contrôle llama2.c sur la clé (de 260K à 42M de paramètres), un chat dans le terminal, un serveur au format OpenAI ;
- **l'entraînement, avec ou sans GPU** : adapter TinyStories-15M à un corpus qui vous appartient, sur un processeur (dix fois plus vite sur une carte CUDA), et l'exporter pour la clé ;
- **des mesures** : chaque nombre de ce document a été chronométré, comparé à la pile de Google, et écrit.

## Démarrage rapide

**Il faut** une clé Coral USB Accelerator, Python 3.12, `git`, et un compilateur C pour les noyaux que tinygrad garde sur le PC : [LLVM](https://github.com/llvm/llvm-project/releases) avec `clang` sous Windows (cherché dans `C:\Program Files\LLVM\bin`), le `clang` de la distribution sous Linux (18.1 ici). Deux systèmes sont testés : Windows 11 et Ubuntu 24.04 (noyau 7.0). Pas de lieur Microsoft, pas de CUDA, pas de Docker.

### Windows

**Le pilote, une seule fois.** La clé doit être liée au pilote *WinUSB* intégré à Windows, dans ses deux identités : chargeur de démarrage (`1a6e:089a`) et mode application (`18d1:9302`). Si la pile officielle a déjà été installée sur le PC, c'est déjà le cas (c'était le cas sur le PC où ce projet a été bâti). Sinon, [Zadig](https://zadig.akeo.ie/) le fait : *Options → List All Devices*, choisir *Coral USB Accelerator*, prendre **WinUSB**, *Replace Driver* — puis la même chose pour le chargeur, listé avec *(DFU)*.

```
git clone https://github.com/duan78/CoralTPU-Reborn reborn
cd reborn
setup.cmd
```

`setup.cmd` crée `.venv`, installe les paquets de ce dépôt (le pilote et le générateur `coral`, avec le firmware USB), récupère tinygrad au commit exact avec lequel tinycoral a été développé, clone tinycoral pour ses tests, ses exemples et les modèles de test compilés de Google (son dossier `coral` devient un lien vers le nôtre), installe le greffon, et rapporte TinyStories-15M avec son vocabulaire. Chaque étape est sautée si son résultat existe déjà : le script peut être relancé. Validé trois fois depuis rien, la troisième avec le modèle de langage téléchargé et générant.

```
.venv\Scripts\python boot_coral.py --elevated
.venv\Scripts\python examples\chat.py "Once upon a time, there was a dragon"
.venv\Scripts\python examples\detect.py photo.jpg
.venv\Scripts\python get_models.py --fr
.venv\Scripts\python examples\chat.py --model tinystories-fr-11m "Il était une fois"
```

À chaque mise sous tension, la clé revient dans son chargeur de démarrage : `boot_coral.py` envoie le firmware, le relit, puis redémarre le port — par une invite administrateur sur ce PC (`pnputil /restart-device`) : acceptez-la. Sans `--elevated`, le script tente le redémarrage sans droits et s'arrête si le hub le refuse.

### Linux

**Vérifié sur Ubuntu 24.04 (noyau 7.0, Python 3.12)**, sans pilote gasket ni apex installé (`/dev/apex_0` absent) : la clé reste dans son chargeur (`1a6e:089a`) tant que le firmware n'est pas envoyé par libusb ; `python -m coral.dfu` le fait en 0,08 s, puis la clé redémarre en mode application (`18d1:9302`) ; `boot_coral.py` n'est pas utilisé. Les liaisons libusb du pilote passent par tinygrad.

```
git clone https://github.com/duan78/CoralTPU-Reborn reborn
cd reborn
bash setup.sh
```

`setup.sh` est l'équivalent POSIX de `setup.cmd` : il crée `.venv`, clone `tinycoral/tinygrad-src` au commit de tinygrad et l'installe en éditable, installe ce dépôt, installe le greffon CORAL, copie `udev/99-coral.rules` dans `/etc/udev/rules.d` (les deux identités, `0666`), installe et active `coral-boot.service` pour ce dépôt (firmware au démarrage et à chaque branchement), et récupère TinyStories-15M.

```
. .venv/bin/activate
python -m coral.dfu
python examples/classify.py image.jpg
python examples/chat.py "Once upon a time, there was a dragon"
```

Mesuré sur cette machine : MobileNet V2 a nommé l'image en 2,35 ms, le détecteur COCO en 23,8 ms, TinyStories-15M a écrit 60 tokens en 0,23 s (431 tok/s) ; sur 120 s sur la puce il tient 306 tok/s, et 2 691 tok/s en lot de 128. Après chaque mise sous tension le firmware a disparu de la RAM : `coral-boot.service` (installé par `setup.sh`) le renvoie au démarrage et à chaque branchement ; à la main, `python -m coral.dfu`.

La passe complète — les 30 modèles de `test_data` de Google aux deux horloges, les cinq qui streament leurs poids, six points de contrôle, les essais de charge soutenue — et les correctifs qu'elle a apportés sont dans [docs/results-linux.md](docs/results-linux.md) : Inception v3 et v4 tournent de nouveau, le pool de calibration n'attend plus indéfiniment.

### Le paquet sur l'un ou l'autre système

Le dépôt est aussi un paquet, `coraltpu-reborn` (`pyproject.toml`) : `coral` (pilote, runtime, jeu d'instructions, générateur, firmware) avec `coral_reborn`, `host_graph` et `llm_reborn` et ce qu'ils importent. Sous Windows, le paquet se suffit à lui-même : `pip install .` (ou le wheel, `pip wheel . --no-deps -w dist`) installe ce qui ouvre une clé — le pilote n'importe plus tinygrad (WinUSB), et le firmware USB voyage avec le paquet (il était ignoré comme un fichier de modèle : un clone n'en avait pas). Sous Linux, les liaisons libusb du pilote passent par tinygrad : installer `.[tinygrad]` (ce que fait `setup.sh`), ou utiliser le checkout tel que `setup.sh` le laisse. Installé par pip, le paquet retrouve ses fichiers où qu'il soit, et rapporte ce qu'il connaît la première fois qu'on le lui demande : un modèle de langage par son nom (`TinyLM("tinystories15m")` sur une machine qui ne l'a jamais vu télécharge 63 Mo), les modèles de vision de Google par le leur (`examples\classify.py` et `examples\detect.py` le font). Chaque fichier est contrôlé par sa taille et son SHA-256. Les modèles vont dans `tinycoral/models` dans un dépôt, ou là où pointe `CORALTPU_MODELS`, ou dans un dossier de l'utilisateur : `%LOCALAPPDATA%\CoralTPU-Reborn\models` sous Windows, `$XDG_DATA_HOME/coraltpu-reborn/models` (sinon `~/.local/share/...`) sous Linux. Vérifié sans la clé à chaque push : la CI installe le wheel seul dans un environnement vide et joue son premier usage (`tools\wheel_smoke.py` : 33 s) sous Windows, et lance toute la batterie de contrôles sous Ubuntu et sous Windows. Vu sur une clé branchée le même jour, depuis un environnement où il n'y avait que le wheel : il a ouvert la clé, le MobileNet V2 de Google a nommé le perroquet (un ara, 99,6 %) en 2,4 ms, son détecteur COCO a trouvé les deux chiens en 7,2 ms, son détecteur de visages quatre visages en 5,3 ms. Ce qui demande encore tinygrad : les chemins par lots (fusionné, un programme par couche) et l'entraînement — l'extra `[tinygrad]` du wheel (`pip install dist\coraltpu_reborn-0.6.0-py3-none-any.whl[tinygrad]`, puis `python -m coral.install` une fois), ou `setup.cmd` sous Windows.

`get_models.py --fr` rapporte **TinyStories-FR-11M** depuis Hugging Face avec son vocabulaire français, sa forme pour les lots (`tinystories-fr-11m-layers`) et le socle sur lequel il a été ajusté (`fr-base-16k`) : le premier modèle français entraîné pour la clé, sur des données ouvertes seulement ([docs\results.fr.md](docs/results.fr.md), 3 décembre 2026). Sur la page : `examples\web.py --model tinystories-fr-11m --presets examples\presets-fr.json`.

À chaque mise sous tension, la clé revient dans son chargeur de démarrage : `boot_coral.py` envoie le firmware, le relit, puis redémarre le port — par une invite administrateur sur ce PC (`pnputil /restart-device`) : acceptez-la. Sans `--elevated`, le script tente le redémarrage sans droits et s'arrête si le hub le refuse.

Aussi : `examples\classify.py image.jpg` dit ce que montre une image ; `examples\llm_server.py` sert une API au format OpenAI sur http://127.0.0.1:8462/v1 (il suit la clé lui aussi) ; `examples\web.py` sert une page pour essayer le modèle dans un navigateur, http://127.0.0.1:8463 (sous Windows la page suit la clé : débranchée, elle le dit ; rebranchée, la clé démarre toute seule en moins d'une minute et la page revient d'elle-même ; `--api-port 8462` fait servir l'api par le même processus : un modèle, une clé, pas de conflit entre deux serveurs) ; [docs\llm.fr.md](docs/llm.fr.md) contient tout sur les modèles de langage ; `MOCKCORAL=1` remplace la clé par son modèle numpy pour le modèle de langage, pour l'essayer sans le matériel (les modèles de vision ouvrent la clé quoi que dise cette variable).

## Ce qui marche

Mesuré le 28 novembre 2026, sur une clé et un PC (Windows 11, Ryzen AI, USB 3). Le détail, les tableaux et les journaux bruts : [docs\results.fr.md](docs/results.fr.md). La passe Linux (Ubuntu 24.04, noyau 7.0, 17 décembre 2026) est dans [docs\results-linux.md](docs/results-linux.md).

| Ce qui marche | Résultat |
|---|---|
| Démarrer la clé : firmware envoyé par le nouveau pilote, relu, puis port redémarré | 10 783 octets en 44 blocs, 0,03 s, relecture identique, mode application en 0,8 s |
| 16 modèles compilés en août avec le compilateur de Google, tels quels, en Python 3.12 | tous tournent ; à 500 MHz, 1,6 à 2,2 fois plus vite qu'avec la pile de Google, 40 fois sur le DeepLab v3 |
| Les 8 qui ne sont qu'un programme de puce | sorties identiques à l'octet près à celles de la pile de Google |
| 14 modèles de pycoral ayant une opération Edge TPU, toutes les sorties de l'opération contre le runtime de Google (4 décembre 2026) | 2 672 392 octets identiques (`bench\official_reference.py`) ; la comparaison a trouvé un modèle à plusieurs entrées mal alimenté depuis le 3 décembre (corrigé), et que MobileDet répond d'une façon la première fois qu'il tourne après un reset, d'une autre ensuite — dans le runtime de Google aussi |
| Détection d'objets et classification d'images en Python 3.12, avec les modèles compilés de Google | SSD COCO : 12 à 14 ms par image à 500 MHz, décodage compris ; MobileNet v2 : 2,4 ms |
| Détections de host_graph contre l'opération officielle du runtime TFLite actuel, sur les mêmes octets | modèle de circulation, SSD MobileNet v2 et MobileDet : une image et 40 tirages aléatoires chacun, mêmes nombre, classes, scores et coins (`bench\postprocess.py`) ; jusqu'au 4 décembre 2026 les boîtes étaient bornées avant la suppression, et quelques-unes des dernières détections différaient |
| Matrices entières générées par tinycoral, 25 formes (jusqu'à 1024 × 4096) | identiques au bit près, 0,3 s |
| TinyStories-15M : toutes les matrices sur la puce | texte cohérent ; de 1 427 à 1 479 mots/s (de 1 910 à 1 980 jetons/s) cumulés sur 128 histoires en parallèle |
| TinyStories-15M : **le transformeur entier sur la puce**, un appel par mot | **300 mots/s** (186 sur une histoire de 200 mots) |
| Un modèle de langage utilisable : bibliothèque, chat dans le terminal, serveur d'API au format OpenAI | vérifié avec le client officiel d'OpenAI ; de 260K à 42M paramètres, en 150 s en continu sans ralentir |
| En continu | 20 s à 250 MHz et 30 s à 500 MHz sans dérive, sorties identiques du premier au dernier appel |
| Le pas du chemin par lots en numpy entre les programmes de la clé (29 novembre) | la même perte sur la clé ; **1 910 jetons/s cumulés sur 32 histoires** (708 dans les noyaux de tinygrad), 1 815 sur 63 histoires à la 200ᵉ position (357) |
| Le classifieur sur les seuls jetons du corpus (un tiers du vocabulaire ; `<nom>.tokens.txt` à côté d'un point de contrôle) | 5 à 15 % plus vite sur les deux chemins, mêmes textes, même perte |
| Un guide de décodage sur un modèle français privé (un dictionnaire de 130 000 mots) | **99,2 à 100 % des textes sans mot inconnu**, 92,7 à 95,4 % sans le guide ; aucun mot deux fois ; même probableté sous le modèle |
| Une règle de répétition dans le guide de décodage, étalonnée sur les pages or du corpus (29 novembre) | **37 % de répétitions rapprochées en moins**, même probableté ; les pages or répètent 0,9 mot pour 100, le modèle 2,5, avec la règle 1,7 |
| Un corpus plus grand par distillation sur une base française privée (29–30 novembre) | un modèle de 27B du domaine écrit des textes pour des sujets sans bonne page ; ajusté sur 4 694 puis 7 449 d'entre eux, le modèle de 15M retient mieux chaque sujet : **chevauchement avec le texte du professeur au-dessus du hasard sur 44 sujets tenus à l'écart de tout entraînement : +2,1 → +5,5 points (chapôs)**, +7,4 → +9,5 (réponses), pour +0,004 nats sur les fenêtres de validation ; 99,6 % des textes sans mot inconnu (docs\results.md) |
| Le travail du processeur entre deux appels (30 novembre) | sans guide, le tirage se fait parmi les k meilleurs trouvés par `argpartition`, au lieu de trier le vocabulaire et tirer un bruit par jeton : **21 % de jetons en plus sur 110 jetons, 14 % sur 200 avec TinyStories-15M** ; un pas du chemin par lots rapide vaut 8 ms d'appels à la clé quel que soit le nombre de lignes, et 1,6 à 3,5 ms du processeur pour 4 à 16 lignes (docs\results.md) |
| Attendre la clé en tournant (30 novembre) | sous Windows, le fil qui parle à la clé ne s'endort plus entre les appels d'un pas de lot (`CORAL_SPIN`, 200 µs) : **16 % de jetons en plus sur 4 lignes avec un guide de décodage** sur le modèle privé (363 → 420 jetons/s), 14 % sur 16 lignes sans guide, 3 % sur le chemin entier ; mêmes textes ; `CORAL_SPIN=0` dort comme avant |
| Un programme par couche (30 novembre) | une couche entière (produits de matrices, additions, normes, activation, les q, k, v de la couche suivante) en UN seul programme, construit par le générateur de tinycoral lui-même (`coral/codegen/fused_layer.py`) : **octet pour octet celui du compilateur de Google, vérifié sur la clé avec les six couches en cache** ; dans le chemin par lots un pas passe de 18 à 6 appels : **+26 % sur 16 lignes, +34 % sur 4** sur le modèle privé du soir ; un point de contrôle ajusté sous ses quantifications (`train\qat.py --paths layers`) garde ce qu'écrit la page (900 textes sur 150 sujets : rétention et langue comme avec trois programmes) et porte un fichier `<nom>.layers` qui fait prendre ce chemin à tous les serveurs ; pour tout autre point de contrôle, `--layers` reste une option, hors service par défaut (docs\results.md) |
| Un point de contrôle ajusté sous les 8 bits de la clé (`train\qat.py`) | sur la clé, l'écart au modèle flottant passe de +0,061 à +0,033 nats pour un prompt seul, de +0,068 à +0,035 par lots ; le modèle flottant perd 0,010 |
| **Un modèle français, prêt à tourner (3 décembre 2026)** | **TinyStories-FR-11M** : les six couches de TinyStories-15M autour d'un vocabulaire français de 16 384 pièces — 1,44 jeton par mot, contre 1,85 dans celui de Llama-2 — entraîné depuis des poids aléatoires sur 800 millions de jetons de FineWeb-2, puis sur 50 millions de TinyStories français : 25 minutes d'une A100 louée, du shard aux deux points de contrôle, données ouvertes seulement. Sur la clé, **306 mots/s seul (402 jetons/s), le transformeur entier sur la puce**, 1 015 sur 8 histoires en parallèle (1 311 jetons/s), sans guide de décodage. Il vient avec le socle sur lequel il a été ajusté, pour lancer un modèle français à vous (docs\results.fr.md) |

| Ce qui reste bloqué ou à vérifier | Pourquoi |
|---|---|
| Démarrer la clé après un rebranchement **sans** administrateur | le firmware est en RAM et ne démarre qu'après une réinitialisation du port USB ; le hub de ce PC la refuse aux programmes ordinaires. `tools\install_boot_task.cmd` demande une fois l'accord de l'administrateur et installe deux tâches planifiées qui démarrent ensuite la clé toutes seules, à l'ouverture de session et au branchement (vu le 29 novembre 2026 : après un rebranchement, la tâche a démarré la clé toute seule en moins d'une minute, et la page web est revenue d'elle-même ; la tâche passe une fois par minute, puisque brancher la clé ne laisse aucune trace dans les journaux de Windows) |
| Un programme à plusieurs tenseurs d'entrée (LSTM : l'image et l'état précédent) | TOURNENT depuis le 3 décembre 2026 : `coral.runtime` prend un tampon par entrée ; le modèle de circulation (3 entrées, 4 sorties) à 6,9 ms sur la clé, ses valeurs non comparées à une référence. Le MNIST LSTM avec état de Keras est refusé par `bench\anatomy.py` : son programme ne rend rien à lire et a figé la clé |
| Modèles plus gros que la puce, aux activations renvoyées au PC | TOURNENT depuis le 3 décembre 2026 : un programme streamed (indices de barrière ou de débordement) prend le chemin « un transfert à la fois » du runtime, et ce chemin garde désormais le débordement puis le renvoie comme une entrée, le protocole USB de Google n'ayant pas de tag pour lui (`bench\streamed.py`). EfficientDet-Lite1 384 : 42 ms sur la clé (77 à 142 ms avec la sigmoïde et la suppression sur le PC ; les deux chiens de `pets` à 0,86 et 0,82, Grace Hopper et sa cravate) ; DeepLab Cityscapes en 513 px : 52 ms sur la clé, 9,5 Mo de poids renvoyés à chaque appel. Trois inférences de chaque, la clé répond comme avant ensuite. Ce qui avait bloqué le 28 novembre, c'était un chemin qui n'implémentait pas ces transferts |
| Pose (MoveNet) et segmentation (DeepLab v3), détection EfficientDet, empreinte (MobileNet v1 L2) côté PC | `host_graph.py` rejoue en numpy, avec l'arithmétique de référence de TFLite 2.5, ce qui suit l'opération Edge TPU : `host_graph.Compiled(modèle, tpu=clé)` ; 59 opérations pour MoveNet, 8 pour DeepLab v3, 7 pour EfficientDet-Lite0 ; mêmes points, mêmes masques (99 % des pixels) et mêmes détections que pycoral |
| Une conversion de MobileDet (août) | elle tourne, mais ses détections sont invérifiables (pas de modèle jumeau) et bizarres sur les images de test, sous l'une comme sous l'autre pile |
| Modèles en plusieurs programmes (plusieurs opérations Edge TPU avec des opérations de PC entre elles) | `host_graph.Host` associe désormais plusieurs nœuds `edgetpu-custom-op` dans un même `.tflite` (rétrocompatible mono-op) ; la validation matérielle de bout en bout sur des fichiers multi-segments reste à lancer localement |
| Comparaisons avec le compilateur de Google (programmes identiques à l'octet) | exigent Docker et le compilateur x86-64 ; non lancées ici |
| Tests des couches et de l'attention sur la clé | non lancés (150 s d'histoires en continu à 500 MHz, sans ralentir ; le 29 novembre 2026, sur un modèle privé, cinq minutes d'histoires en continu puis deux minutes et demie de lots : aucun échec, la clé répond comme avant ensuite) |
| Un seul processus à la fois sur la clé | deux pilotes sur les mêmes points de terminaison la bloquent |

## Vitesse

| | |
|---|---|
| MobileNet v1 224, compilé par Google | 2,14 ms à 500 MHz (3,66 ms avec la pile de Google à 250 MHz) |
| SSD COCO, de bout en bout | 12 à 16 ms |
| DeepLab v3, sur la puce | 20 ms (796 ms avec la pile de Google) |
| TinyStories-15M, un prompt seul, le modèle entier sur la puce | 602,9 jetons/s (31 décembre 2026, 100 jetons gloutons ; 490 jetons/s / 355 mots/s le 6 décembre) |
| TinyStories-15M, chargement à chaud | 0,384 s (contre 4,36 s, ×11,4 plus rapide ; cache `v2` avec `hints` DMA précalculés) |
| TinyStories-15M, 128 prompts en parallèle (`FusedNumpy`) | 4 608 jetons/s (27,78 ms/pas à P=1..30 avec `prefetch` + `Kt` transposé ; 2 223 jetons/s à B=16) |
| TinyStories-42M (25 Mo de couches, une matrice par programme, préfixe épinglé + fenêtre scratch) | 10 jetons/s (8 mots/s) seul, de 114 à 125 jetons/s (de 85 à 93 mots/s) pour 32 en parallèle |
| TinyStories-FR-11M-layers, un prompt seul, le modèle entier sur la puce | 686,4 jetons/s (31 décembre 2026, 60 jetons gloutons ; 525 jetons/s / 399 mots/s le 6 décembre) |
| TinyStories-FR-11M-layers, 16 / 128 prompts en parallèle (`FusedLayers`) | 3 805 / 6 520 jetons/s à P=1..30 (4,21 / 19,63 ms/pas) ; 2 623 / 3 678 jetons/s à P=180..210 |
| TinyStories-FR-11M, 8 prompts en parallèle | 1 311 jetons/s (1 015 mots/s) avec un programme par couche et la liste de ses jetons ; 785 jetons/s (607 mots/s) avec trois programmes par couche |
| YOLOv8n-160 (puce + USB, 500 MHz) | 5,05–5,08 ms (196–198 img/s) ; ~6,2 ms de bout en bout avec `letterbox` à canevas réutilisé |

Le 31 décembre 2026, trois passes complètes de performances et de robustesse ont apporté : un cache de programmes `v2` compressé en `zlib` stockant un unique blob `caching` et des `hints` DMA précalculés (89,4 Mo → 14,7 Mo sur disque, chargement à chaud **4,36 s → 0,38 s**, ×11,4 plus rapide, avec `n_layers` dans la clé de cache), un `AsyncBatch` persistant réutilisé par `prefetch()` (médiane hôte **0,433 → 0,308 ms**, −29 %, **602,9 jetons/s** sur TinyStories-15M), la suppression des copies KV mortes côté hôte quand `keep=True` (**686,4 jetons/s** solo sur `FR-11M-layers`), des buffers OUT pré-découpés zéro-copie (incluant entrées `> 1 Mo` et compatibilité `memoryview`), `prepare()` + `prefetch()` + tampons réutilisés dans `FusedLayers` et `FusedNumpy` (**2 037 → 2 223 jetons/s** sur 15M B=16, **4 430 → 4 608 jetons/s** sur 15M B=128), un cache KV transposé `Kt` contigu en `P` à croissance dynamique avec `q` pré-normalisé (**−47 %** sur `Q@K^T` à `P=200` ; **3 805 / 6 520 jetons/s** sur `FR-11M-layers` B=16 / B=128), `_fast_wkey()` échantillonné (**6,43 → 0,624 ms**, ×10,3 sur les poids 42M), le **déblocage de 7 couches résidentes sur la puce** avec `keep=True` (`LY.plan(7)` et `fused_layer.plan_layers(7)` passent à 7 692 unités wide), le streaming asynchrone IN-avant-OUT au-delà de `ASYNC_OUT_MAX`, un `_reap()` Linux `libusb` protégé contre la boucle infinie + réassemblage multi-IN, l'annulation WinUSB `CancelIoEx`-d'abord et un `EdgeTPU.close()` propre (`flush` puis `discard`), le Multi-TPU complet (`index=k`, `CORAL_DEVICE_INDEX`, DFU & `boot_coral.py`), la vérification de taille + retries dans `coral/model_files.py`, l'éviction par préfixe épinglé dans `TPURunner._place()`, le mapping multi-`edgetpu-custom-op` dans `host_graph.py`, la détection de `stop` en `O(1)` + cache TTL dans les serveurs, un codec `W4A8` bit-exact (`coral/w4a8.py`), et 90 tests unitaires/régression intégrés à la CI.

Depuis le 5 décembre 2026, l'hôte prend 0,74 ms entre deux appels au lieu de 1,08 (les blocs envoyés en avance pendant que l'hôte travaille, des tables pour les entrées de l'appel, 8 fils pour le classifieur) : les mêmes histoires, l'ancien et le nouveau code en alternance dans une même séance, passent de 350 à 387 jetons/s et de 253 à 281 mots/s pour le 15M, de 371 à 402 jetons/s et de 282 à 306 mots/s pour le modèle français ([docs\results.fr.md](docs/results.fr.md)). Depuis le soir, le programme répond par un seul transfert de sortie au lieu de sept : les mêmes histoires de nouveau en alternance, de 380 à 407 jetons/s et de 275 à 295 mots/s pour le 15M (quatre passages chacun en deux séances), de 397 à 437 jetons/s et de 301 à 332 mots/s pour le modèle français (trois passages chacun). Et les entrées de l'appel partent en un seul paquet au lieu de trois : de 408 à 433 jetons/s et de 295 à 314 mots/s pour le 15M (deux passages chacun), de 444 à 454 jetons/s et de 338 à 345 mots/s pour le modèle français (trois passages chacun). Depuis le 6 décembre 2026, le bloc envoyé en avance est soumis par l'appelant, sans fil d'exécution, et ce que chaque appel recalculait est fait une fois au chargement : de 426 à 478 jetons/s et de 308 à 346 mots/s pour le 15M, de 446 à 504 jetons/s et de 339 à 383 mots/s pour le modèle français (trois passages chacun, une séance). L'après-midi, les transferts propres de l'appel ont été mis en file derrière le bloc envoyé en avance, sans l'attendre : de 478 à 490 jetons/s et de 346 à 355 mots/s pour le 15M, de 504 à 525 jetons/s et de 383 à 399 mots/s pour le modèle français (trois passages chacun, une séance). D'une séance à l'autre le même code ne mesure pas pareil (284 jetons/s pour le 15M le 4 décembre) : seuls les passages d'une même séance se comparent.

Les lignes en parallèle sont des passages entiers du 5 décembre 2026 eux aussi (200 jetons au plus, la lecture de l'invite comprise). Le benchmark du 28 novembre (`bench\llm_check.py`), rejoué tel quel le 5, donne 443 jetons/s contre 303 pour un prompt seul du 15M sur 80 jetons, 2 351 contre 831 jetons/s pour ses 128 prompts (54 contre 154 ms un pas), 10,2 contre 8,5 pour un prompt seul du 42M et 152 contre 135 pour ses 32. OpenBLAS à 8 ou à 32 fils ne change rien en parallèle (2 % au plus sur 128 prompts).

Sur une seule séquence, la clé ne bat pas un processeur récent en flottant quand chaque matrice a son programme : c'est aussi le constat de l'auteur de tinycoral. Son intérêt est dans le traitement en parallèle, et sur un petit hôte.

## Comment ça marche

```mermaid
flowchart LR
  subgraph pc["Votre PC — Python 3.12"]
    direction TB
    v["coral_reborn.py<br/>Detector, Classifier"]
    l["llm_reborn.py<br/>TinyLM"]
    t["tinygrad<br/>ce qui ne tient pas sur la puce"]
  end
  g["tinycoral<br/>écrit les programmes de la puce"]
  u["coral/usbwin.py, coral/usbdev.py<br/>WinUSB (Windows) · libusb (Linux)"]
  e["Edge TPU<br/>uint8, 500 MHz"]
  v --> u
  l --> t
  t --> u
  g -.-> u
  u <--> e
```

Un modèle compilé pour l'Edge TPU est un programme, suivi parfois d'opérations que l'interpréteur de TFLite exécutait sur le PC. Le runtime de tinycoral exécute le programme et s'arrête là. `coral_reborn.py` remet les sorties larges en ordre et fait en numpy ce que l'interpréteur faisait autour : déquantification, boîtes à partir des ancres, suppression des non-maxima, avec les paramètres lus dans le modèle.

Pour le langage, un point de contrôle llama2.c tourne de trois façons, choisies par ce que la puce peut tenir :

| Chemin | Comment | Pour |
|---|---|---|
| `chip` | le transformeur entier dans un programme Edge TPU, un appel par jeton ; depuis le 3 décembre 2026 **la mémoire de la conversation reste sur la puce** : un bloc K/V par couche à des adresses fixes, les lignes qu'un appel écrit sont celles du suivant, x, cos et sin seules entrées (`bench\kv_keep.py` : sorties identiques à l'octet sur 256 positions), et **les instructions du jeton suivant partent pendant que le processeur classe et tire** (le premier bloc d'instructions, 262 Ko, ne dépend pas du jeton : `coral.runtime.prefetch`) | un prompt à la fois, aux dimensions de TinyStories-15M : sur une histoire de 172 jetons 206 -> 290 jetons/s, 149 -> 210 mots/s (l'appel à la 256ᵉ position 8,34 -> 5,71 ms) |
| `fused` | trois programmes par couche, sur des poids qui restent résidents (couches jusqu'à 7,4 Mo) | des dizaines de prompts en parallèle |
| `matmuls` | un programme par matrice ; les poids qui ne tiennent pas traversent l'USB à chaque pas | tout point de contrôle llama2.c, têtes de requête groupées comprises |

Tout y est détaillé dans [docs\llm.fr.md](docs/llm.fr.md) : les trois chemins, ce que la puce peut tenir, les vérifications.

## Entraîner votre propre modèle

Pas de GPU nécessaire. Découper un corpus de texte en jetons, adapter TinyStories-15M (il sait déjà lire : cela demande bien moins de jetons que des poids au hasard), exporter au format llama2.c, puis lancer le résultat sur la clé avec `examples\chat.py --model mon-modele\model.bin`. Les outils ont été essayés sur un corpus privé, dans une autre langue et un autre domaine que TinyStories.

```
.venv\Scripts\python train\build_tokens.py --tokenizer tinycoral\models\llama2-tokenizer.json --train corpus.txt --val validation.txt --out donnees
.venv\Scripts\python train\train_model.py --data donnees --out mon-modele --init tinycoral\models\stories15M.bin --tokens 100e6 --prompts sujets.txt --tokenizer tinycoral\models\llama2-tokenizer.json
```

Environ 6 000 jetons par seconde sur un processeur de 16 cœurs, en précision mixte : 100 millions de jetons font quatre heures et demie ; sur une carte CUDA (`--device cuda`), la même recette va dix fois plus vite (60 000 sur une T4). La recette entière, et à quoi s'attendre : [docs\llm.fr.md](docs/llm.fr.md#entraîner-votre-propre-modèle).

En français, partez de `fr-base-16k` et de son vocabulaire (`get_models.py --fr`) : le vocabulaire de Llama-2 dépense 1,85 jeton par mot français, celui-ci 1,44, le même contexte tient donc 28 % de texte en plus. Un vocabulaire à vous s'apprend en une minute par `train\train_tokenizer.py` ; un corpus de Hugging Face est découpé en jetons par `train\prepare_hf_corpus.py` ; un professeur qui partage le vocabulaire prête ses probabilités avec `train\distill_kl.py`. Sur une A100 louée, avec un vocabulaire français et `--compile`, l'entraînement va à 870 000 jetons/s : 800 millions de jetons en 19 minutes.

## Ce que contient le dépôt

| Fichier | Rôle |
|---|---|
| `README.md`, `README.fr.md`, `setup.cmd`, `setup.sh`, `env.cmd`, `env.sh`, `udev\` | ce document en deux langues, les installations (Windows, Linux), l'environnement de travail, la règle udev et le service de démarrage |
| `boot_coral.py` | démarrer la clé : envoi et relecture du firmware, redémarrage du port |
| `coral_reborn.py` | utiliser un modèle compilé : `Detector`, `Classifier`, remise en ordre des sorties |
| `examples\detect.py`, `examples\classify.py` | objets et visages sur une image ; ce qu'elle montre |
| `labels\` | les listes de classes qui vont avec les modèles de Google |
| `llm_reborn.py`, `get_models.py` | `TinyLM` : un point de contrôle llama2.c sur la clé, seul ou par lots ; rapporter TinyStories et son vocabulaire, et les modèles français (`--fr`) |
| `train\train_tokenizer.py` | un vocabulaire à vous : une BPE au niveau des octets apprise sur votre texte, écrite deux fois — `tokenizer.bin` pour la clé, `tokenizer.json` pour le tokenizer rapide — avec les mêmes jetons des deux côtés |
| `train\prepare_hf_corpus.py` | des fichiers de jetons depuis un jeu de données de Hugging Face (une partition parquet, lue en flux) ou depuis un fichier texte local |
| `train\distill_kl.py` | ajuster un point de contrôle depuis les probabilités d'un professeur (divergence de Kullback–Leibler et entropie croisée), pour un professeur qui partage son vocabulaire |
| `examples\chat.py`, `examples\llm_server.py`, `examples\web.py` | écrire une histoire avec le modèle ; l'API au format OpenAI ; une page pour l'essayer dans un navigateur. Tous trois acceptent un guide de décodage avec `--guide` ; la page accepte aussi un rédacteur de pages avec `--writer` (docs\llm.fr.md, « Écrire une page ») et une forme de dialogue avec `--chat` (« Discuter ») |
| `examples\guide_basic.py` | un guide de décodage (docs\llm.fr.md) : ce que chaque jeton candidat a contre lui. Celui-ci interdit un mot après lui-même et une phrase déjà écrite |
| `train\build_tokens.py`, `train\train_model.py`, `train\average_models.py`, `train\check_model.py` | entraîner, sur un processeur ou sur une carte CUDA, un modèle de la forme du 15M sur votre propre corpus de texte, faire la moyenne de ses derniers points de contrôle, l'exporter pour la clé, et vérifier tout cela sans la clé |
| `train\quant_twin.py`, `train\qat.py` | l'arithmétique 8 bits de la clé sous forme d'un modèle en flottant : ce qu'elle coûte, opération par opération ; ajuster un point de contrôle dessous, sur un processeur ou sur une carte |
| `train\export_ranges.py`, `train\residual_ranges.py` | les fichiers de plages qu'un ajustement sous les 8 bits lit sur une machine qui n'a ni la clé ni tinygrad ; les plages du flux résiduel, pour un programme par couche |
| `examples\presets-fr.json` | des débuts d'histoires en français, pour la page (`web.py --presets`) |
| `tools\` | deux tâches planifiées qui démarrent la clé toutes seules, à l'ouverture de session et au branchement (`install_boot_task.cmd`) ; depuis le 5 décembre, `wheel_smoke.py` : le paquet seul dans un environnement, son premier usage sans la clé |
| `docs\` | le modèle de langage et les résultats détaillés, en anglais et en français |
| `coral\` | le paquet `coral` lui-même (pilote, runtime, jeu d'instructions, générateur, firmware USB), depuis le commit 6079494 de tinycoral avec tout ce que ce projet y a ajouté ; `coral\LICENSE` est celui de tinycoral |
| `coral\paths.py`, `coral\model_files.py` | depuis le 5 décembre : où un paquet installé par pip garde ses fichiers (modèles, verrou de la clé), et le manifeste des fichiers de modèles avec leur taille et leur SHA-256 — rapportés la première fois qu'on les demande (TinyStories, les modèles français, les modèles de vision de Google) |
| `bench\` | `streamed.py` (un modèle plus gros que la puce, sur la clé), `multi.py` (plusieurs tenseurs d'entrée), `narrow_keep.py` (la mémoire d'une tuile survit-elle entre deux programmes : oui), `kv_keep.py` (la mémoire de la conversation sur la puce), `anatomy.py` (ce qu'un modèle compilé demande à la clé, sans la toucher), `catalog.py` (chronométrer un dossier de modèles), `compare.py`, `endurance.py`, `samesign.py`, `ssd_check.py`, `ssd_reference.py`, `native_py39.py` (l'ancienne pile), `official_reference.py` (toutes les sorties de l'opération Edge TPU contre le runtime de Google, octet pour octet), `postprocess.py` (le post-traitement de détection contre le noyau lui-même), `scalar_cost.py` (ce que coûtent le cœur scalaire et les barrières, et ce qu'ils répondent), `scalar_cost3.py` (le softmax de l'attention, la séquence du compilateur contre la nôtre : les mêmes p et le temps), `llm_check.py`, `llm_vs_upstream.py`, `llm_endurance.py`, `server_check.py` |
| `results\` | les mesures du 28 novembre 2026 |
| `.github\` | ce qui n'a pas besoin de la clé, vérifié à chaque poussée ; les formulaires de ticket (un bug, un essai sur une autre machine) |

Le portage Windows et les correctifs, dans `coral\` :

| Fichier de tinycoral | Changement |
|---|---|
| `coral/usbwin.py` (nouveau) | le pilote sur WinUSB : plus de libusb, plus de DLL à trouver. Lectures d'un lot toutes en attente avant le premier envoi, comme sous libusb ; transferts de contrôle, dont ceux du démarrage. Le fil attend la clé en tournant au plus `CORAL_SPIN` microsecondes (200), puis s'endort sur un événement : un bloc du modèle de langage répond en 175 µs, et dormir jusque là coûte des réveils et un cœur refroidi. Depuis le 2 décembre : une échéance pour tout un lot, une requête bloquée annulée par `CancelIoEx` (`WinUsb_AbortPipe` refuse le tuyau de contrôle), écritures courtes, paquets de longueur nulle et entrée finie court pendant qu'une autre attend sur son tuyau refusées, les octets d'un lot envoyés sur place, les attentes au-delà de 63 poignées par une fenêtre tournante |
| `coral/usbdev.py` | sous Windows, fournit les mêmes noms depuis `usbwin.py` ; depuis le 2 décembre, la même logique de lot sous libusb, et les transferts libérés par `close()` |
| `coral/device.py` | le verrou d'accès exclusif utilisait `fcntl`, propre à Unix : verrou par plage d'octets sous Windows, et `close()` libère poignées et verrou ; depuis le 2 décembre, le verrou et la poignée libérés quand l'ouverture échoue, l'horloge vérifiée, les blocs de sortie à 1 Ko en SuperSpeed et 256 o en USB 2.0, une sortie de longueur nulle refusée |
| `coral/runtime.py` | pré-encapsule les blocs d'instructions et de paramètres statiques une seule fois par exécutable ; depuis le 2 décembre, le plan asynchrone calculé une fois par exécutable, les paramètres pré-encapsulés seulement quand ce sont des octets immuables et jamais pour un exécutable `PARAMETER_CACHING`, les étiquettes d'interruption vérifiées, un échec marque la clé bloquée |
| `coral/install.py` | le lien symbolique vers tinygrad exige un privilège : copie à la place |
| `coral/codegen/fused_layer.py` (nouveau) | générateur d'un programme par couche pour le chemin par lots (`llm_reborn.FusedLayers`), identique à l'octet près à `edgetpu_compiler` ; depuis le 2 décembre, ses décalages d'entrée suivent les tailles, et le plan est vérifié (tuile, lignes, alignement de 256 octets) |
| `docs/isa/codegen_fused_layer.md` (nouveau) | notes ISA et placement du générateur couche-fusionnée |
| `test/test_codegen_fused_layer.py` (nouveau) | tests du générateur couche-fusionnée |
| `bench/hw_session.py` | trouve l'interpréteur quand l'environnement virtuel est ailleurs |
| `README.md` | les lignes sur Windows |
| `coral/tpu.py` | depuis le 2 décembre : un cache de blobs de paramètres borné à 128, le plus vieux dehors ; une région de paramètres plus grande que sa tuile refusée ; le périphérique fermé à la sortie |
| `coral/dfu.py`, `coral/recover.py` | depuis le 2 décembre : le périphérique fermé dans tous les cas pendant l'envoi du firmware ; un délai dépassé pendant la récupération rattrapé aussi |
| `coral/quantize.py`, `coral/nn.py`, `coral/isa/eltwise.py` | depuis le 2 décembre : des échelles qui ne tombent jamais à 0, le biais quantifié borné à int32, les plages d'une couche vue plusieurs fois fusionnées, la fusion ReLU sautée là où une connexion résiduelle lit la sortie avant activation, pas de division par zéro sur des rapports d'échelle extrêmes |
| `coral/programs.py`, `coral/fused.py`, `coral/codegen/layer.py` | depuis le 2 décembre : la sortie remise en ordre par un seul gather au lieu d'une boucle Python, un bloc occupant une ligne entière de 256 octets, les tables RoPE gardées par position, la sigmoïde sans débordement |
| `examples/stories_chip.py` | depuis le 2 décembre : les paramètres construits une fois, un pas empaqueté dans un seul tampon |

## Règles d'emploi de la clé

- **Un seul processus à la fois.** Un fichier `.coral.lock` dans `coral\` dit à qui elle appartient.
- **Ne réinitialisez jamais le port USB** pendant que la clé répond : une clé bloquée disparaît alors jusqu'au rebranchement.
- Après un programme bloqué, le pilote réinitialise la puce et la vérifie avec un programme témoin ; si `.coral.hung` reste, débranchez et rebranchez.
- **Un programme commencé est terminé.** Le programme suivant du modèle de langage part avant son entrée (son premier bloc d'instructions est envoyé pendant que l'hôte tire) ; la clé lirait tout autre mot comme la fin de ce programme et cesserait de répondre. `coral.runtime.flush` le termine, et `run_executable` comme `prefetch` l'appellent (4 décembre 2026 : une histoire, puis un autre benchmark, dans un seul processus, a laissé une clé à rebrancher).
- Les poids restent sur la puce entre deux appels. Un modèle tient entièrement si ses poids pèsent moins d'environ 8 Mo ; au-delà, ils sont renvoyés à chaque appel.

## Suite

1. **Plusieurs modèles sur une clé** : `Program(modèle, tpu=clé)` prend une clé déjà ouverte, mais un changement de modèle renvoie ses poids (SSD COCO 9,4 ms seul, 26 ms en alternance avec un autre modèle). Garder sur la puce les poids des petits modèles souvent utilisés ensemble demande un autre placement dans le générateur de tinycoral.
2. **Modèles en plusieurs programmes** : faire enchaîner au runtime les parties de puce, avec les opérations de PC entre elles. YOLOv8n en 160 px, compilé par Ultralytics, n'en est pas le cas : il tient dans un seul programme de puce (5 Mo de poids, 5,3 ms, rien laissé au PC) et `coral_reborn.Yolo` le fait tourner (image encadrée en gardant ses proportions, boîtes décodées à partir des fractions de l'entrée que rend la puce, une suppression par classe). Vu le 3 décembre 2026 : Grace Hopper (personne 0,96, sa cravate), un chat, un oiseau, une chouette, une personne accroupie ; rien sur une pizza à cette taille. Ce sont les YOLO à entrée plus grande qui prennent plusieurs programmes.
3. **Détection avec des modèles récents** (YOLO11n, YOLO26n). Un YOLO écrit dans tinygrad demande de garder les activations sur la puce entre une convolution et son activation, sinon elles font l'aller-retour par USB à 55 Mo/s.
4. **Démarrage automatique** après rebranchement : `tools\install_boot_task.cmd` installe les deux tâches planifiées, à l'ouverture de session et une fois par minute (vu le 3 décembre 2026 : la tâche de la minute a redémarré le firmware 0,73 s après un vrai rebranchement ; l'installation demande une fois l'accord de l'administrateur). Sous Linux, `udev/99-coral.rules` demande `coral-boot.service` à systemd quand le chargeur apparaît : un rebranchement réduit aussi la clé (17 décembre 2026).
5. **Un wheel qui installe tout en une commande.** Depuis le 5 décembre 2026, le wheel se suffit à lui-même sous Windows : `pip install dist\coraltpu_reborn-0.6.0-py3-none-any.whl` donne le pilote, le runtime, le firmware, la vision et le chemin puce du modèle de langage, et rapporte les modèles au premier usage ; `[tinygrad]` ajoute tinygrad à son commit, pour les chemins par lots. Depuis le 3 décembre, un programme à plusieurs tenseurs d'entrée prend un tampon par entrée (`bench\multi.py` : le modèle de circulation, 6,9 ms), donc 20 des 21 modèles compilés de Google qui ont des opérateurs Edge TPU tournent ; le dernier, le MNIST LSTM avec état de Keras, a un programme qui ne rend rien à lire et a figé la clé : `bench\anatomy.py` le refuse. Ce qu'un wheel ne fait toujours pas : mettre le greffon CORAL dans tinygrad (`python -m coral.install`, une fois).
6. **Le softmax de l'attention sur les tuiles.** Depuis que la mémoire de la conversation reste sur la puce (3 décembre 2026), un appel n'envoie plus 886 Ko à la 256ᵉ position, mais il passait encore de 1,9 ms à 5,7 ms : ce qui grandit avec la longueur est l'attention sur les positions. Depuis le 4 décembre 2026, le cœur scalaire est mesuré (`bench\scalar_cost.py`) et son softmax prend 15 paquets d'instruction par score au lieu des 51 du compilateur, avec les mêmes probabilités : 3,3 fois plus court à 256 positions, un appel à la 256ᵉ position de 5,6 à 4,4 ms, une histoire de 172 jetons de 273 à 284 jetons/s et de 198 à 206 mots/s ([docs\results.fr.md](docs/results.fr.md)). Ce qui grandit avec la longueur désormais : les scores et p.V, 0,27 ms par couche à 256 positions. Les calculer, et le softmax, avec les opérateurs des tuiles rendrait un appel constant.
7. **Un paquet installable.** Fait le 5 décembre 2026 pour Windows : seul, le paquet s'importe, retrouve ses fichiers et rapporte les modèles qu'il connaît (l'installation, plus haut), et le firmware USB est dans le dépôt. Depuis le 17 décembre 2026, les versions [v0.5.0](https://github.com/duan78/CoralTPU-Reborn/releases/tag/v0.5.0) et [v0.6.0](https://github.com/duan78/CoralTPU-Reborn/releases/tag/v0.6.0) portent le wheel en pièce jointe. Reste : les liaisons libusb sans tinygrad ailleurs que sous Windows. Le portage Windows reste proposé en amont : [tinycoral#2](https://github.com/FrederikRogalski/tinycoral/pull/2).

## Contribuer

- **Vous l'avez fait tourner ailleurs** — un autre PC, une autre clé, un autre modèle ? Un ticket avec ce que vous avez mesuré aide plus qu'une étoile.
- **Ce qui n'a pas besoin de la clé est vérifié à chaque poussée** : `.github\workflows\ci.yml` lance `train\check_model.py` sous Linux et sous Windows. Ce qui a besoin de la clé est mesuré par les scripts de `bench\`, un processus à la fois ; leurs journaux sont dans `results\`.
- **Le portage Windows vit dans `coral\`** (copié de tinycoral le 3 décembre 2026) ; il reste proposé en amont jusqu'à y être accepté.
- **Le côté Linux** est `setup.sh` et `udev\` (la règle udev, `coral-boot.service`) ; il a été testé sur Ubuntu 24.04, noyau 7.0, avec libusb via tinygrad et sans pilote gasket (17 décembre 2026).
- Questions, résultats, idées : les [Discussions](https://github.com/duan78/CoralTPU-Reborn/discussions) du dépôt.

## Crédits et licences

Le code de ce dépôt est sous [licence MIT](LICENSE). Le paquet `coral` : celui de tinycoral, MIT (Frederik Rogalski, `coral\LICENSE`). tinygrad : MIT. Firmware et registres : [libedgetpu](https://github.com/google-coral/libedgetpu), Apache 2.0. Modèles de test : [edgetpu](https://github.com/google-coral/edgetpu), Apache 2.0. TinyStories : [llama2.c](https://github.com/karpathy/llama2.c), MIT.

Les modèles français ont été entraînés sur des données ouvertes, qui gardent leurs propres licences : [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (français, `fra_Latn`), ODC-By 1.0 ; [TinyStories-fr](https://huggingface.co/datasets/btecsec/tinystories-fr), traduction française par btecsec de [TinyStories](https://arxiv.org/abs/2305.07759) (Ronen Eldan et Yuanzhi Li, Microsoft Research, 2023), CDLA-Sharing-1.0 ; et [C4](https://huggingface.co/datasets/allenai/c4) (français), ODC-By 1.0, pour le vocabulaire seulement. Leurs poids sont sur Hugging Face : [Arnaud7513/TinyStories-FR-11M](https://huggingface.co/Arnaud7513/TinyStories-FR-11M).
