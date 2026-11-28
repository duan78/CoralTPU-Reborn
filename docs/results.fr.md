# Résultats mesurés le 28 novembre 2026

Tout a été mesuré sur une seule clé et un seul PC (Windows 11, Ryzen AI, USB 3). Les journaux bruts sont dans `results\2026-11-28\` à la racine du dépôt. La version anglaise de ce document : [results.md](results.md).


## Contre la pile de Google, même modèle, mêmes octets

MobileNet v1 224 compilé par Google, 300 inférences, entrée identique, sorties identiques dans les cinq cas.

| Pile | Fréquence | Minimum | Médiane |
|---|---|---|---|
| Google : Python 3.9, pycoral, pilote 2021 | 250 MHz | 3,55 ms | 3,66 ms |
| tinycoral, libusb | 250 MHz | 3,53 ms | 3,66 ms |
| tinycoral, libusb | 500 MHz | 2,09 ms | 2,17 ms |
| tinycoral, **WinUSB natif** | 250 MHz | 3,49 ms | 3,62 ms |
| tinycoral, **WinUSB natif** | 500 MHz | **2,05 ms** | **2,14 ms** |

À fréquence égale, les deux piles se valent sur ce PC. Le gain vient de la fréquence : 1,69 fois plus rapide.

## Les 16 modèles compilés en août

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
- Les six autres de ces 22 fichiers : trois débordent de la puce et sont refusés (DeepLab Cityscapes, EfficientDet-Lite1 et Lite3x), deux ont plusieurs tenseurs d'entrée, et `aiy_food_v1` ne contient aucun programme Edge TPU : c'est un modèle de processeur malgré son nom.

Les journaux bruts sont dans `results\2026-11-28\`, le détail par modèle dans `results\2026-11-28\comparaison_modeles.md`.

## Détection et classification, de bout en bout

Le runtime de tinycoral exécute le programme de puce et s'arrête là. Pour en faire quelque chose d'utilisable, `coral_reborn.py` ajoute deux choses :

- **Remettre les sorties en ordre.** Une sortie large (1 917 boîtes, 1 917 × 91 scores) revient de la puce rangée par tuiles : 480 positions dans la première, 479 dans chacune des trois autres, chaque position suivie de ses canaux. Les tables qui décrivent ce rangement sont dans l'exécutable ; vérifiées contre le même modèle int8 exécuté sur le processeur.
- **Décoder en numpy** ce que l'interpréteur TFLite faisait autour : déquantification, décodage des boîtes à partir des ancres, suppression des non-maxima. Les paramètres (seuils, nombre maximal de détections, échelles) et les ancres sont lus dans le modèle. D'après le code publié de l'opération.

Deux pièges trouvés en route. Un tenseur signé a son point zéro stocké en convention non signée dans l'exécutable (200 pour 72) : les octets se lisent toujours comme non signés. Et ce SSD numérote ses classes comme la liste COCO de TensorFlow (90 emplacements, 10 inutilisés), pas comme le fichier `coco_labels.txt` de 80 noms du dépôt de Google : la bonne liste est dans `labels\coco_ssd.txt`.

**Vérification.** L'arbitre est l'opération `TFLite_Detection_PostProcess` du runtime TFLite actuel, exécutée sur le processeur avec le même modèle privé de sa partie puce. Les deux fichiers ne quantifient pas exactement pareil leurs couches internes, donc on attend un accord à quelques pas près, pas à l'octet.

| Modèle | Images | Détections nettes (score ≥ 0,2) | Scores | Boîtes |
|---|---|---|---|---|
| SSD visages (Google) | 3 | même liste, même ordre | égaux | 0,002 au plus |
| SSD COCO (Google) | 5 | 4 images identiques ; sur la 5ᵉ, une détection tombe d'un côté du seuil | égaux | 0,018 au plus |
| SSD COCO (une copie d'août) | 5 | 4 images identiques ; sur la 5ᵉ, même effet de seuil | 0,004 au plus | 0,018 au plus |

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

**L'ancienne pile ne donne pas les mêmes boîtes.** Sur `pets.jpg`, le pilote de 2021 répond 0,075 / 0,211 / 0,579 / 0,498 pour le premier chien, là où l'opération officielle du runtime actuel, sur le processeur, répond 0,040 / 0,206 / 0,693 / 0,500, et ce projet pareil. Ce pilote fermé embarquait sa propre implémentation du post-traitement ; sa source n'est pas publiée. Une conversion de MobileDet faite en août n'a pas de modèle jumeau : elle tourne, mais ses détections ne sont pas vérifiées, et elles sont étranges sur ces images sous les deux piles.

## Un transformeur de langage sur la puce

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

Qualité du 15M sur la puce : perplexité 2,22, contre 1,94 en flottant ; même mot que le flottant dans 85 % des cas. Le détail et les vérifications sont dans [llm.fr.md](llm.fr.md).

## Le blocage du 28 novembre

`bench\catalog.py` a lancé `deeplab_cityscapes` : ses activations ne tiennent pas sur la puce, le compilateur les fait ressortir (1,4 Mo) et rentrer, avec six points de synchronisation, et 9 Mo d'entrée à chaque image. Le runtime de tinycoral ne prend ce cas qu'en envoyant les transferts un par un, et une lecture n'est jamais arrivée. La clé a cessé de répondre aux transferts de contrôle ; la pile de Google n'a plus pu charger son délégué non plus. C'est le blocage que documente l'auteur, où seul un rebranchement aide. La clé s'est ensuite annoncée en mode démarrage.

Trois leçons. `bench\catalog.py` refuse désormais ces modèles sans y toucher, et il s'arrête au premier échec. Le chemin « un transfert à la fois » du runtime ne pose pas le marqueur de blocage : une erreur dedans ne dit pas que la clé est bloquée. Sur le chemin libusb ou sur Mac, le même modèle bloquerait-il aussi ? Pas essayé. Après rebranchement et redémarrage, le pilote a réinitialisé la puce et son programme témoin est revenu exact.


## La réinitialisation du port

Le firmware reste en RAM : il lui faut une réinitialisation du port USB pour démarrer. Trois voies examinées, aucune n'en sort sans administrateur sur ce PC :

- `IOCTL_USB_HUB_CYCLE_PORT` : la requête du hub qui fait ce que fait `pnputil /restart-device`. Les en-têtes du SDK lui donnent le code `0x220444`. Le hub racine la refuse (« périphérique ne fonctionne pas »), quel que soit le mode d'ouverture de son handle. En août, un essai avait utilisé `0x220421`, qui n'est pas cette requête.
- Les requêtes « utilisateur » du pilote USB (`USBUSER_OP_RAW_RESET_PORT`) : le SDK les dit « actives seulement quand le hub racine est désactivé ». Cela coupe tous les périphériques de ce hub. Non tenté.
- `libusb_reset_device` sous WinUSB : ne réinitialise que les tuyaux. La pile de Google s'en sort d'habitude par UsbDk, installé sur ce PC mais muet sur cette version de Windows.
