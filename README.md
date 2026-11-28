# Coral reborn

Rendre la clé **Google Coral USB Accelerator** (Edge TPU, 2019) utile en 2026 sous Windows, sans la pile logicielle abandonnée de Google.

La pile officielle est figée : Python 3.9 maximum, pilote `edgetpu.dll` de 2021, libusb patchée à la main, compilateur fermé et dépôt abandonné.
Ici, tout passe par [tinycoral](https://github.com/FrederikRogalski/tinycoral) : un pilote USB en Python pur, un générateur de programmes pour la puce écrit depuis le jeu d'instructions reconstruit, et [tinygrad](https://github.com/tinygrad/tinygrad) comme cadre de calcul. Ce projet ajoute ce qui manquait pour Windows, et d'abord un pilote USB sur WinUSB, intégré à Windows : plus de libusb du tout.

## État, en un coup d'œil

Mesuré le 28 novembre 2026 sur une clé et un PC (Windows 11, Ryzen AI, USB 3).

| Ce qui marche | Résultat |
|---|---|
| Démarrer la clé : firmware envoyé par le nouveau pilote, relu, puis port redémarré | 10 783 octets en 44 blocs, 0,03 s, relecture identique, mode application en 0,8 s |
| Vos 16 modèles compilés en août, tels quels, en Python 3.12 | tous tournent ; à 500 MHz, 1,6 à 2,2 fois plus vite qu'avec la pile de Google, et 40 fois sur le DeepLab v3 |
| Les 8 qui ne sont qu'un programme de puce | sorties identiques à l'octet près à celles de la pile de Google |
| Détection d'objets et classification d'images en Python 3.12, avec les modèles compilés de Google | SSD COCO : 12 à 14 ms par image à 500 MHz, décodage compris ; MobileNet v2 : 2,4 ms |
| Détections du SSD, contre l'opération officielle du runtime TFLite actuel | scores égaux, boîtes à 0,018 de la taille de l'image au plus |
| Matrices entières générées par tinycoral, 25 formes (jusqu'à 1024 × 4096) | identiques au bit près, 0,3 s |
| Programmes de référence, convolutions natives, softmax, L2, somme, moyenne | écart nul |
| TinyStories-15M : toutes les matrices sur la puce | texte cohérent ; de 770 à 885 mots/s cumulés sur 128 histoires en parallèle |
| TinyStories-15M : **le transformeur entier sur la puce**, un appel par mot | **300 mots/s** (186 sur une histoire de 200 mots) |
| Un modèle de langage utilisable : bibliothèque, chat dans le terminal, serveur d'API au format OpenAI | vérifié avec le client officiel d'OpenAI ; de 260K à 42M paramètres, en 150 s en continu sans ralentir |
| En continu | 20 s à 250 MHz et 30 s à 500 MHz sans dérive, sorties identiques du premier au dernier appel |

| Ce qui reste bloqué ou à vérifier | Pourquoi |
|---|---|
| Démarrer la clé après un rebranchement **sans** administrateur | le firmware est en RAM et ne démarre qu'après une réinitialisation du port USB ; le hub de ce PC la refuse aux programmes ordinaires |
| Modèles plus gros que la puce, aux activations renvoyées au PC | `deeplab_cityscapes` a bloqué la clé ; `bench\catalog.py` les refuse désormais |
| Pose (MoveNet) et segmentation (DeepLab v3, EfficientDet) côté PC | fait pour la détection et la classification ; le décodage de la pose et de la segmentation reste à écrire |
| Votre conversion de MobileDet | tourne, mais ses détections sont invérifiables (pas de modèle jumeau) et bizarres sur les images de test, sous l'une comme sous l'autre pile |
| Modèles en plusieurs programmes (plusieurs opérations Edge TPU avec des opérations de PC entre elles) | le runtime n'enchaîne qu'un programme ; `bench\anatomy.py --list` les signale |
| Comparaisons avec le compilateur de Google (programmes identiques à l'octet) | exigent Docker et le compilateur x86-64 ; non lancées ici |
| Tests des couches et de l'attention sur la clé ; endurance au-delà de quelques minutes | non lancés (150 s d'histoires en continu à 500 MHz, sans ralentir) |
| Un seul processus à la fois sur la clé | deux pilotes sur les mêmes points de terminaison la bloquent |

## Installer

Prérequis : Python 3.12 (`py -3.12`), `git`, et LLVM avec `clang` dans `C:\Program Files\LLVM\bin` (tinygrad compile avec clang les noyaux qui tournent sur le PC ; pas de lieur Microsoft nécessaire).

```
git clone https://github.com/duan78/CoralTPU-Reborn reborn
cd reborn
setup.cmd
```

Le script crée `.venv`, clone tinycoral et lui applique `patches\tinycoral-windows.patch`, récupère tinygrad au commit exact voulu, clone les deux dépôts de référence (firmware, modèles compilés par Google) installe le greffon, et rapporte TinyStories-15M avec son vocabulaire. Chaque étape est sautée si son résultat existe déjà. Validé trois fois depuis rien dans un dossier vide, la troisième avec le modèle de langage téléchargé et générant.

## Utiliser

**Brancher la clé.** À chaque mise sous tension elle revient en chargeur de démarrage :

```
.venv\Scripts\python boot_coral.py --elevated
```

Le firmware est envoyé et relu, puis le port est réinitialisé. Sur ce PC cela passe par une invite administrateur (`pnputil /restart-device`) : acceptez-la. Sans `--elevated`, le script tente la réinitialisation sans droits et s'arrête si le hub la refuse. `--cycle` laisse le firmware en place et ne redémarre que le port.

**Travailler.** Ouvrez une console, lancez `env.cmd` (ou `source env.sh` sous Git Bash), puis tapez les commandes dans `tinycoral\` :

```
python test\test_hw_fc.py                      matrices sur la clé, comparées au modèle numpy
python bench\hw_session.py mobilenet fc select la série de tests, un processus chacun
python bench\ours.py max ref\edgetpu\test_data\mobilenet_v1_1.0_224_quant_edgetpu.tflite
python examples\stories.py --prompt "Once upon a time"
python examples\stories_chip.py --steps 200    transformeur entier sur la puce
```

- `MOCKCORAL=1` remplace la clé par son modèle numpy : tout se teste sans la clé.
- `CORAL_CLOCK=max` passe la puce de 250 à 500 MHz.
- Le texte : `models\stories15M.bin` et `models\tokenizer.bin` de [karpathy/llama2.c](https://github.com/karpathy/llama2.c) vont dans `tinycoral\models\` (le vocabulaire se prend sur le dépôt GitHub ; Hugging Face demande un compte).

**Un dossier de modèles compilés.** Depuis la racine du dépôt, sans la clé :

```
.venv\Scripts\python bench\anatomy.py --list ..\pycoral\test_data    ce que chaque modèle demande
```

Avec la clé, chronométré, aux deux fréquences, puis comparé à l'ancienne pile :

```
.venv\Scripts\python bench\catalog.py high ..\pycoral\test_data > results\catalog_250MHz.txt
.venv\Scripts\python bench\catalog.py max  ..\pycoral\test_data > results\catalog_500MHz.txt
.venv\Scripts\python bench\compare.py results
```

La troisième commande lit aussi `results\catalog_google_py39.txt`, les lignes que donne `py39\python.exe bench\native_py39.py modèle` pour chaque modèle (l'environnement de août). `bench\endurance.py` suit un modèle en continu, `bench\samesign.py` compare les octets de sortie de deux exécutions.

**Reconnaître ce que montre une image.** Depuis la racine du dépôt, la clé en mode application :

```
.venv\Scripts\python examples\detect.py image.jpg                      objets (COCO), boîtes dessinées dans detections\
.venv\Scripts\python examples\detect.py photo.jpg --model face        visages
.venv\Scripts\python examples\classify.py image.jpg                    ImageNet, les 5 meilleures réponses
```

Les modèles sont ceux de Google, dans `tinycoral\ref\edgetpu\test_data`, rapatriés par `setup.cmd`. `coral_reborn.py` est la bibliothèque derrière : `Detector` et `Classifier` exécutent le programme de puce par le runtime de tinycoral, remettent ses sorties en ordre et font en numpy ce que l'interpréteur TFLite faisait autour. `--model` accepte le chemin de tout autre modèle compilé d'un seul programme.

**Un modèle de langage.** Depuis la racine du dépôt, sans besoin de `env.cmd`. TinyStories-15M, que `setup.cmd` rapporte :

```
.venv\Scripts\python examples\chat.py "Once upon a time, there was a dragon"     écrit la suite, mot par mot
.venv\Scripts\python examples\llm_server.py                                      API au format OpenAI sur http://127.0.0.1:8462/v1
.venv\Scripts\python examples\chat.py --model mon-modele\model.bin               un modèle entraîné sur votre corpus (docs\llm.md)
```

`llm_reborn.py` est la bibliothèque derrière : un objet, `TinyLM`, qui génère une histoire, en flux, ou des dizaines en parallèle, et lit d'autres points de contrôle llama2.c (260K, 42M, ou les vôtres, avec à côté d'eux le fichier des passages qui règlent leur quantification). Tout est dans [docs\llm.md](docs/llm.md) : les trois chemins d'exécution, ce que la clé peut tenir, les vérifications, et comment en entraîner un.

## Résultats

### Contre la pile de Google, même modèle, mêmes octets

MobileNet v1 224 compilé par Google, 300 inférences, entrée identique, sorties identiques dans les cinq cas.

| Pile | Fréquence | Minimum | Médiane |
|---|---|---|---|
| Google : Python 3.9, pycoral, pilote 2021 | 250 MHz | 3,55 ms | 3,66 ms |
| tinycoral, libusb | 250 MHz | 3,53 ms | 3,66 ms |
| tinycoral, libusb | 500 MHz | 2,09 ms | 2,17 ms |
| tinycoral, **WinUSB natif** | 250 MHz | 3,49 ms | 3,62 ms |
| tinycoral, **WinUSB natif** | 500 MHz | **2,05 ms** | **2,14 ms** |

À fréquence égale, les deux piles se valent sur ce PC. Le gain vient de la fréquence : 1,69 fois plus rapide.

### Vos 16 modèles compilés en août

Médiane, et minimum entre parenthèses, de 100 inférences. « Hors puce » : ce que le modèle contient après son programme de puce. L'interpréteur de Google l'exécute sur le processeur ; le nouveau runtime laisse ça au programme appelant, donc son temps est celui de la puce seule (\*). « Sorties identiques » ne se juge que là où les deux piles produisent le même tenseur.

| Modèle | Hors puce | Google 250 MHz | Nouveau 250 MHz | Nouveau 500 MHz | Rapport à 500 MHz | Sorties identiques |
|---|---|---|---|---|---:|---|
| DeepLab v3 (MobileNet v2, Pascal VOC) | 3 redimensionnements, 2 convolutions, argmax | 795,68 (650,13) | 30,80 (30,04) * | 19,89 (19,45) * | 40,00 | — |
| EfficientDet-Lite0 320 | concaténation, sigmoïde, post-traitement de détection | 103,21 (100,38) | 67,23 (60,42) * | 59,83 (53,28) * | 1,73 | — |
| MoveNet Thunder (pose) | décodage de la pose (27 opérations) | 36,73 (34,26) | 20,21 (18,07) * | 16,54 (13,60) * | 2,22 | — |
| MobileDet SSD 320 (COCO) | post-traitement de détection | 19,22 (18,77) | 15,01 (13,53) * | 10,97 (9,71) * | 1,75 | — |
| MoveNet Lightning (pose) | décodage de la pose (27 opérations) | 19,09 (17,99) | 9,72 (8,31) * | 8,58 (7,20) * | 2,22 | — |
| SSD MobileNet v2 (COCO) | post-traitement de détection | 16,84 (16,58) | 13,79 (12,63) * | 10,20 (8,99) * | 1,65 | — |
| EfficientNet-EdgeTPU-M | rien | 12,56 (12,49) | 12,97 (12,84) | 7,74 (7,58) | 1,62 | oui |
| MobileNet v1 224, L2-norm | L2-norm, convolution, softmax | 10,09 (9,56) | 3,52 (3,45) * | 2,14 (2,09) * | 4,72 | — |
| EfficientNet-EdgeTPU-S | rien | 8,65 (8,57) | 8,63 (8,52) | 4,83 (4,75) | 1,79 | oui |
| SSD MobileNet v2 (visages) | post-traitement de détection | 8,55 (8,41) | 8,36 (8,13) * | 5,03 (4,81) * | 1,70 | — |
| MobileNet v2 224 (iNat oiseaux) | rien | 4,40 (4,27) | 4,31 (4,23) | 2,75 (2,68) | 1,60 | oui |
| MobileNet v2 224 | rien | 4,36 (4,27) | 4,35 (4,25) | 2,76 (2,69) | 1,58 | oui |
| MobileNet v2 224 (iNat insectes) | rien | 4,16 (4,01) | 4,02 (3,95) | 2,53 (2,45) | 1,65 | oui |
| `custom_compiled` (MobileNet v2 224) | rien | 4,10 (4,01) | 4,04 (3,95) | 2,48 (2,42) | 1,65 | oui |
| MobileNet v2 224 (iNat plantes) | rien | 4,06 (3,98) | 4,02 (3,94) | 2,52 (2,44) | 1,61 | oui |
| MobileNet v1 224 (empreinte) | rien | 3,63 (3,47) | 3,49 (3,41) | 2,14 (2,08) | 1,70 | oui |

Temps en millisecondes.

- **Sur les modèles qui ne sont que de la puce**, les deux piles se valent à 250 MHz, et les sorties sont identiques à l'octet près.
- **L'EfficientDet-Lite0 ne gagne que 12 % à 500 MHz** : ses 1,8 Mo de sortie reviennent par USB à 55 Mo/s, soit un tiers du temps.
- **Le DeepLab v3 à 796 ms sous Google** : trois redimensionnements, deux convolutions et un argmax exécutés sur le processeur par le vieil interpréteur. Sur la puce, le programme prend 20 ms ; ces opérations restent à réécrire côté PC pour avoir une image segmentée.
- **La variation d'une passe à l'autre** atteint 10 à 15 % sur les modèles à grosse sortie (fluctuations de l'hôte et du bus) ; les minimums sont stables à 4 % près.
- Les six autres de vos 22 fichiers : trois débordent de la puce et sont refusés (DeepLab Cityscapes, EfficientDet-Lite1 et Lite3x), deux ont plusieurs tenseurs d'entrée, et `aiy_food_v1` ne contient aucun programme Edge TPU : c'est un modèle de processeur malgré son nom.

Les journaux bruts sont dans `results\2026-11-28\`, le détail par modèle dans `results\2026-11-28\comparaison_modeles.md`.

### Détection et classification, de bout en bout

Le runtime de tinycoral exécute le programme de puce et s'arrête là. Pour en faire quelque chose d'utilisable, `coral_reborn.py` ajoute deux choses :

- **Remettre les sorties en ordre.** Une sortie large (1 917 boîtes, 1 917 × 91 scores) revient de la puce rangée par tuiles : 480 positions dans la première, 479 dans chacune des trois autres, chaque position suivie de ses canaux. Les tables qui décrivent ce rangement sont dans l'exécutable ; vérifiées contre le même modèle int8 exécuté sur le processeur.
- **Décoder en numpy** ce que l'interpréteur TFLite faisait autour : déquantification, décodage des boîtes à partir des ancres, suppression des non-maxima. Les paramètres (seuils, nombre maximal de détections, échelles) et les ancres sont lus dans le modèle. D'après le code publié de l'opération.

Deux pièges trouvés en route. Un tenseur signé a son point zéro stocké en convention non signée dans l'exécutable (200 pour 72) : les octets se lisent toujours comme non signés. Et ce SSD numérote ses classes comme la liste COCO de TensorFlow (90 emplacements, 10 inutilisés), pas comme le fichier `coco_labels.txt` de 80 noms du dépôt de Google : la bonne liste est dans `labels\coco_ssd.txt`.

**Vérification.** L'arbitre est l'opération `TFLite_Detection_PostProcess` du runtime TFLite actuel, exécutée sur le processeur avec le même modèle privé de sa partie puce. Les deux fichiers ne quantifient pas exactement pareil leurs couches internes, donc on attend un accord à quelques pas près, pas à l'octet.

| Modèle | Images | Détections nettes (score ≥ 0,2) | Scores | Boîtes |
|---|---|---|---|---|
| SSD visages (Google) | 3 | même liste, même ordre | égaux | 0,002 au plus |
| SSD COCO (Google) | 5 | 4 images identiques ; sur la 5ᵉ, une détection tombe d'un côté du seuil | égaux | 0,018 au plus |
| SSD COCO (votre copie d'août) | 5 | 4 images identiques ; sur la 5ᵉ, même effet de seuil | 0,004 au plus | 0,018 au plus |

**Temps à 500 MHz**, inference, décodage et suppression des non-maxima compris : SSD COCO 12 à 16 ms, SSD visages 7 à 8,5 ms, classification MobileNet v2 2,4 à 2,7 ms. Avec le chargement et le redimensionnement d'une photo : 16 à 21 ms.

| Image | Résultat |
|---|---|
| `pets.jpg` | deux chiens, 0,988 et 0,965 |
| `cat_720p.jpg` | un chat, 0,965 |
| `bird.bmp`, `parrot.jpg`, `owl.jpg` | un oiseau, 0,977 à 0,980 |
| `grace_hopper.bmp` | une personne, 0,789 ; une cravate, 0,789 |
| `face.jpg` (SSD visages) | quatre visages, 0,832 à 0,992 |
| `cat_720p.jpg` (MobileNet v2) | chat d'Égypte 77,7 % ; `bird.bmp` : mésange 98,4 % ; `parrot.jpg` : ara 99,6 % |

Les images annotées sont dans `results\2026-11-28\images\`. La commande qui reproduit la vérification : `bench\ssd_check.py modèle image...`.

**L'ancienne pile ne donne pas les mêmes boîtes.** Sur `pets.jpg`, le pilote de 2021 répond 0,075 / 0,211 / 0,579 / 0,498 pour le premier chien, là où l'opération officielle du runtime actuel, sur le processeur, répond 0,040 / 0,206 / 0,693 / 0,500, et ce projet pareil. Ce pilote fermé embarquait sa propre implémentation du post-traitement ; sa source n'est pas publiée. Votre conversion de MobileDet n'a pas de modèle jumeau : elle tourne, mais ses détections ne sont pas vérifiées, et elles sont étranges sur ces images sous les deux piles.

### Un transformeur de langage sur la puce

TinyStories-15M, six couches, chaque matrice en uint8 sur la clé. Décodage de B séquences en parallèle.

| Séquences | PC, flottant, un cœur | Clé, sur ce PC | Clé, sur le Mac de l'auteur |
|---|---|---|---|
| 1 | 61,8 mots/s | 52 | 61 |
| 8 | 252 | 275 | 333 |
| 32 | 471 | 564 | 666 |
| 128 | 554 | 1 070 | 1 308 |
| 256 | 620 | **1 471** | 1 815 |

Le transformeur entier en un seul programme par mot, ce que le compilateur de Google ne sait pas produire : **186 mots/s** sur une histoire de 200 mots (4,33 ms d'appel à la puce, transport USB compris, et 0,82 ms sur le PC), **300** sur 80 mots, contre 176,7 sur le Mac de l'auteur. La mémoire de la conversation revient par USB à chaque mot, d'où l'écart.

Extrait obtenu :

> Once upon a time, there was a little girl named Lily. She loved to play outside and pick flowers. One day, she saw a big, red strawberry in the garden. She wanted to eat it, but her mom told her not to touch it because it might be poison.

À une seule séquence, la clé ne bat pas un processeur récent en flottant quand chaque matrice a son programme : c'est aussi le constat de l'auteur. Son intérêt est dans le traitement en parallèle et sur un petit hôte.

D'autres modèles tiennent aussi, avec le même objet :

| Modèle | Poids des couches | Seul | En parallèle |
|---|---|---|---|
| TinyStories-260K | 0,23 Mo | 76 mots/s | 3 850 (128) |
| TinyStories-42M, poids circulant par USB à chaque pas | 25,3 Mo | 8,5 mots/s | 135 (32) |

Qualité du 15M sur la puce : perplexité 2,22, contre 1,94 en flottant ; même mot que le flottant dans 85 % des cas. Le détail et les vérifications sont dans [docs\llm.md](docs/llm.md).

### Le blocage du 28 novembre

`bench\catalog.py` a lancé `deeplab_cityscapes` : ses activations ne tiennent pas sur la puce, le compilateur les fait ressortir (1,4 Mo) et rentrer, avec six points de synchronisation, et 9 Mo d'entrée à chaque image. Le runtime de tinycoral ne prend ce cas qu'en envoyant les transferts un par un, et une lecture n'est jamais arrivée. La clé a cessé de répondre aux transferts de contrôle ; la pile de Google n'a plus pu charger son délégué non plus. C'est le blocage que documente l'auteur, où seul un rebranchement aide. La clé s'est ensuite annoncée en mode démarrage.

Trois leçons. `bench\catalog.py` refuse désormais ces modèles sans y toucher, et il s'arrête au premier échec. Le chemin « un transfert à la fois » du runtime ne pose pas le marqueur de blocage : une erreur dedans ne dit pas que la clé est bloquée. Sur le chemin libusb ou sur Mac, le même modèle bloquerait-il aussi ? Pas essayé. Après rebranchement et redémarrage, le pilote a réinitialisé la puce et son programme témoin est revenu exact.

## Ce que contient le dépôt

| Fichier | Rôle |
|---|---|
| `README.md`, `setup.cmd`, `env.cmd`, `env.sh` | ce document, l'installation, l'environnement de travail |
| `boot_coral.py` | démarrer la clé : envoi et relecture du firmware, redémarrage du port |
| `coral_reborn.py` | utiliser un modèle compilé : `Detector`, `Classifier`, remise en ordre des sorties |
| `examples\detect.py`, `examples\classify.py` | objets et visages sur une image ; ce qu'elle montre |
| `labels\` | les listes de classes qui vont avec les modèles de Google |
| `llm_reborn.py` | `TinyLM` : un point de contrôle llama2.c sur la clé, seul ou par lots |
| `get_models.py` | rapporter TinyStories et son vocabulaire |
| `examples\chat.py`, `examples\llm_server.py` | écrire une histoire avec le modèle ; l'API au format OpenAI |
| `docs\llm.md` | le modèle de langage : mise en route, chemins, limites, vérifications, et comment en entraîner un |
| `train\build_tokens.py`, `train\train_model.py`, `train\check_model.py` | entraîner, sans GPU, un modèle de la forme du 15M sur votre propre corpus de texte et l'exporter pour la clé |
| `patches\tinycoral-windows.patch` | le portage Windows de tinycoral (5 fichiers, +286 / −14), applicable tel quel sur un clone neuf, version 6079494 |
| `bench\anatomy.py` | ce qu'un modèle compilé demande à la clé, et ses opérations, sans la toucher |
| `bench\catalog.py` | chronométrer un dossier de modèles compilés sur la clé |
| `bench\native_py39.py` | l'ancienne pile, mêmes entrées et mêmes empreintes de sortie |
| `bench\compare.py` | les trois journaux en une table |
| `bench\endurance.py`, `bench\samesign.py` | un modèle en continu ; comparer des octets de sortie |
| `bench\ssd_check.py`, `bench\ssd_reference.py` | détections contre l'opération officielle du runtime actuel ; l'ancienne pile sur une image |
| `bench\llm_check.py`, `bench\llm_vs_upstream.py` | le modèle de langage sur la clé ; ses textes contre ceux de tinycoral |
| `bench\llm_endurance.py`, `bench\server_check.py` | des minutes d'histoires en continu ; le serveur d'API interrogé, client OpenAI compris |
| `results\` | les mesures du 28 novembre 2026 |

Le portage, dans `patches\tinycoral-windows.patch` :

| Fichier de tinycoral | Changement |
|---|---|
| `coral/usbwin.py` (nouveau) | le pilote sur WinUSB : plus de libusb, plus de DLL à trouver. Lectures d'un lot toutes en attente avant le premier envoi, comme sous libusb ; transferts de contrôle, dont ceux du démarrage |
| `coral/usbdev.py` | sous Windows, fournit les mêmes noms depuis `usbwin.py` |
| `coral/device.py` | le verrou d'accès exclusif utilisait `fcntl`, propre à Unix : verrou par plage d'octets sous Windows |
| `coral/install.py` | le lien symbolique vers tinygrad exige un privilège : copie à la place |
| `bench/hw_session.py` | trouve l'interpréteur quand l'environnement virtuel est ailleurs |

### La réinitialisation du port

Le firmware reste en RAM : il lui faut une réinitialisation du port USB pour démarrer. Trois voies examinées, aucune n'en sort sans administrateur sur ce PC :

- `IOCTL_USB_HUB_CYCLE_PORT` : la requête du hub qui fait ce que fait `pnputil /restart-device`. Les en-têtes du SDK lui donnent le code `0x220444`. Le hub racine la refuse (« périphérique ne fonctionne pas »), quel que soit le mode d'ouverture de son handle. En août, un essai avait utilisé `0x220421`, qui n'est pas cette requête.
- Les requêtes « utilisateur » du pilote USB (`USBUSER_OP_RAW_RESET_PORT`) : le SDK les dit « actives seulement quand le hub racine est désactivé ». Cela coupe tous les périphériques de ce hub. Non tenté.
- `libusb_reset_device` sous WinUSB : ne réinitialise que les tuyaux. La pile de Google s'en sort d'habitude par UsbDk, installé sur ce PC mais muet sur cette version de Windows.

## Règles d'emploi de la clé

- **Un seul processus à la fois.** Un fichier `.coral.lock` dans `tinycoral\` signale le propriétaire.
- **Ne réinitialisez jamais le port USB** pendant que la clé répond : une clé bloquée disparaît alors jusqu'au rebranchement.
- Après un programme bloqué, le pilote réinitialise la puce et la vérifie avec un programme témoin ; si `.coral.hung` reste, débranchez et rebranchez.
- Les poids restent sur la puce entre deux appels. Un modèle tient entièrement si ses poids pèsent moins d'environ 8 Mo ; au-delà, ils sont renvoyés à chaque appel.

## Suite

1. **Pose et segmentation côté PC** : décoder MoveNet (27 opérations) et DeepLab v3 (redimensionnements, deux convolutions, argmax) en numpy, comme cela est fait pour les SSD.
2. **Modèles en plusieurs programmes** : faire enchaîner au runtime les parties de puce, avec les opérations de PC entre elles. C'est le cas des YOLO compilés par Ultralytics.
3. **Détection avec des modèles récents** (YOLO11n, YOLO26n). Un YOLO écrit dans tinygrad demande de garder les activations sur la puce entre une convolution et son activation, sinon elles font l'aller-retour par USB à 55 Mo/s.
4. **Démarrage automatique** après rebranchement : une tâche planifiée créée une seule fois en administrateur.
5. **Le chemin « un transfert à la fois »** du runtime : signaler le blocage, comprendre pourquoi `deeplab_cityscapes` décroche.
6. **La mémoire de la conversation sur la puce** pour le modèle de langage : elle revient par USB à chaque mot, d'où 300 mots/s sur une histoire courte et 186 sur une longue.
7. **Un modèle en français**, entraîné aux dimensions de TinyStories-15M avec llama2.c, à lire avec `TinyLM`.
8. **Paquet installable**, et proposer le portage en amont.

## Licences

tinycoral et tinygrad : MIT. Firmware et registres : [libedgetpu](https://github.com/google-coral/libedgetpu), Apache 2.0. Modèles de test : [edgetpu](https://github.com/google-coral/edgetpu), Apache 2.0. TinyStories : [llama2.c](https://github.com/karpathy/llama2.c), MIT.
