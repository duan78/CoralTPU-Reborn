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

Les journaux de ce jour-là (`results\2026-11-28\`) donnent des jetons par seconde : les tables de cette section ont dit des mots par seconde jusqu'au 5 décembre 2026.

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

## 29 novembre 2026 : ce que coûtent les 8 bits, et un guide de décodage

Même PC, même clé. Le modèle : un modèle privé, entraîné avec `train\` sur un corpus français privé (15M paramètres, la forme de TinyStories-15M). 64 passages de sa validation, jamais entraînés. Perte flottante 0,9869 ; sur la clé 1,048 ; 1,0424 pour le modèle bit à bit de la puce exécuté sur le processeur (`coral\codegen\layer.py`).

**Où partent les 0,056.** `train\quant_twin.py` met l'arithmétique de la clé en flottant : chaque tenseur sur la grille que la clé lui donne. Son « tout » est le nombre de la puce à 0,0004 près. Une sorte de tenseur à la fois :

| Sur des grilles de 8 bits | Perte | Écart au flottant | Mot le plus probable comme le flottant |
|---|---|---|---|
| les poids | 0,9983 | +0,011 | 95,6 % |
| le flux résiduel entre les couches | 1,0042 | +0,017 | 94,2 % |
| ce qui passe entre les multiplications | 1,0153 | +0,028 | 91,9 % |
| tout | 1,0428 | +0,056 | 89,5 % |
| dont : les produits p·v | 0,9949 | +0,008 | 96,2 % |
| dont : les sorties de `wo` et `w2` | 0,9935 | +0,007 | 95,4 % |
| dont : le feed-forward | 0,9935 | +0,007 | 95,3 % |
| dont : les produits q·k | 0,9904 | +0,004 | 96,9 % |
| dont : les normes | 0,9897 | +0,003 | 97,0 % |
| dont : les probabilités de l'attention | 0,9875 | +0,001 | 99,3 % |

Pas de coupable unique : des probabilités en 8 bits ne coûtent rien, l'erreur est répartie sur les arrondis ordinaires. Seul un entraînement dessous peut en reprendre une part (`train\qat.py`).

**Neuf jeux de calibration, pour le chemin du modèle entier.** tinycoral le calibre sur huit récits que le modèle flottant écrit (le minimum et le maximum de chaque tenseur). Modèle bit à bit sur le processeur, mêmes 64 passages :

| Sur quoi le modèle flottant est lancé pour trouver les plages | Perte | Écart au flottant |
|---|---|---|
| 8 récits, graine 0 (ce qu'utilise la clé) | 1,0424 | +0,0556 |
| 8 récits, graine 1 | 1,0475 | +0,0607 |
| 8 récits, graine 2 | 1,0406 | +0,0538 |
| 32 récits | 1,0488 | +0,0620 |
| 64 passages du corpus | 1,0545 | +0,0677 |
| 256 passages du corpus | 1,0617 | +0,0748 |
| 8 récits et 64 passages | 1,0512 | +0,0644 |
| 32 récits et 256 passages | 1,0577 | +0,0709 |
| 8 récits, chaque plage coupée à ses percentiles 0,1 % et 99,9 % | 1,6300 | +0,6432 |

La graine compte pour ±0,004 ; plus de matière coûte plus que les quelques valeurs extrêmes que ça attrape (le texte réel a des extrêmes plus larges que les récits du modèle) ; couper les plages est une catastrophe. Le réglage par défaut est le meilleur des neuf.

**Un guide de décodage.** `TinyLM.generate(…, guide=…)` : à chaque pas le guide voit les 256 meilleurs candidats et le texte écrit jusqu'ici, et ajoute une pénalité à chaque logit avant le tirage. Le guide ici tient un dictionnaire de 130 000 mots (les listes du corpus, Lexique 382, Grammalecte, les mots des cibles d'entraînement) et interdit un tic du corpus, une année, « de le », « à le », « des des », un mot juste après lui-même ; un mot qui se forme et n'est plus le début d'un mot connu (trois lettres au moins) coûte 8 points. 368 textes (chapôs, sections, réponses sur des plans que le modèle a proposés pour 12 mots-clés mis de côté), les mêmes tirages d'une règle à l'autre :

| Règle | Mots inconnus pour 100 | Textes sans mot inconnu | Un mot deux fois | Nats par jeton | Jetons/s dans un lot de 48 |
|---|---|---|---|---|---|
| aucune, température 0,7 | 0,07 | 95,4 % | 1,1 % | 0,870 | 280 |
| les interdits seuls (le tic, une année, un mot après lui-même) | 0,08 | 95,1 % | 1,1 % | 0,871 | 251 |
| interdits + préfixes doux (4 points, 4 lettres) | 0,02 | 98,9 % | 0,8 % | 0,870 | 217 |
| **interdits + préfixes fermes (8 points, 3 lettres)** | **0,01** | **99,2 %** | 0,8 % | 0,870 | 225 |
| aucune, température 0,5 | 0,03 | 97,8 % | 0,3 % | 0,734 | 235 |
| interdits + préfixes doux, température 0,5 | 0,01 | 99,5 % | 0,3 % | 0,737 | 232 |
| *les pages or du corpus, pour référence* | *0,01* | *99,1 %* | *0,5 %* | | |

La probableté des textes sous le modèle flottant ne bouge pas (0,870 nats par jeton avec ou sans les règles à 0,7) : le guide n'échange pas le sens contre l'orthographe, il retire les tirages qui étaient des glissades. Deux à deux, 14 textes assainis, aucun sali.

Par le crochet public (les 256 meilleurs candidats regardés ; le guide coûte 0,04 ms par pas), sur les mêmes 368 débuts : sans règles 92,7 % des textes sans mot inconnu et 1,6 % avec un mot deux fois ; avec les règles 100 % et 0 %, à la même probableté (0,870 contre 0,866 nats par jeton) et au même débit (260 contre 257 jetons/s) ; le chemin par lots passé en numpy, 99,2 à 99,5 % et 0 %. Les huit pages d'essai réécrites avec le guide : 0,01 mot inconnu pour 100 (0,10 avant), 99,2 % des 240 propositions sans (92,9 % avant), aucune avec un mot deux fois (0,8 % avant).

Une leçon de la mesure elle-même : sa première version comptait « de les intégrer », « de le tenir » comme des fautes, un pronom devant un verbe, français correct ; le « 2,7 % de constructions fautives » du premier essai était cela, et son interdiction interdisait des phrases correctes. La règle regarde maintenant la catégorie du mot suivant dans Lexique 382, et ces fautes sont rares de toute façon : 0,3 % des textes du modèle, 0 % des pages or. Une mesure de la langue n'est meilleure que ses règles.

**Les répétitions.** La mesure ci-dessus ne voyait pas qu'un texte revient à ses propres mots. Compté sur les pages or du corpus (un mot de quatre lettres au moins qui n'est pas un outil, revu dans le même texte ; par sa racine de cinq lettres, si bien qu'un nom et son adjectif n'en font qu'un) : 0,94 mot revu pour 100 mots, 0,12 à huit mots ou moins du premier. Le modèle, même compte : 2,46 et 0,43. Donc une règle de plus dans le guide : un candidat qui commence ou complète un mot dont la racine est déjà dans le texte coûte 1 point, 3 à huit mots ou moins. 368 textes, les mêmes tirages :

| Guide | Mots revus pour 100 | À huit mots ou moins | Textes sans répétition rapprochée | Textes sans mot inconnu | Nats par jeton | Jetons/s dans un lot de 48 |
|---|---|---|---|---|---|---|
| *les pages or du corpus, pour référence* | *0,94* | *0,12* | *91,9 %* | *99,1 %* | | |
| les règles ci-dessus | 2,14 | 0,35 | 78,8 % | 99,5 % | 0,826 | 825 |
| + 0,5 point, 2 de près | 1,78 | 0,26 | 83,7 % | 98,9 % | 0,828 | 767 |
| **+ 1 point, 3 de près (gardé)** | **1,69** | **0,22** | **85,9 %** | **98,9 %** | **0,828** | **771** |
| + 2 points, 5 de près | 1,61 | 0,22 | 85,9 % | 98,6 % | 0,836 | 768 |
| + 3 points, 8 de près | 1,44 | 0,14 | 91,0 % | 98,1 % | 0,876 | 765 |

37 % de répétitions rapprochées en moins, sans coût de probableté, pour 5 % de vitesse et deux textes sur 368 avec un mot inconnu en plus. Une pénalité plus forte atteint le compte des pages or, mais le modèle fabrique alors des mots et sa probableté monte : ce qui reste tient au vocabulaire actif du modèle, pas au décodage. Deux choses apprises : une pénalité qui croît avec le nombre d'occurrences n'a rien changé (1,69 à 1,68) ; les deux mots inconnus ajoutés étaient des impasses (« la cachemir »), des états où aucune suite du mot n'est plus parmi les 256 meilleurs candidats du modèle, si bien que le fermer à -8 était le moindre mal. Ce qu'un guide ne peut pas corriger, le choix entre propositions le peut : sur 100 blocs de quatre propositions, les classer par probableté alourdie de 0,05 nats par mot revu pour 100 mots, et mettre en dernier les propositions hors sujet, coupées ou à mot inconnu, a fait passer les textes retenus de 20 % à 5 % avec une répétition rapprochée, et de 2,07 à 0,95 mots revus pour 100. Mesurer d'abord un défaut sur les pages or du corpus : les élisions absentes (« de élastiques ») n'y montraient aucun écart (1,6 pour 100 textes contre 0,5 sur 16 cas) et n'ont pas eu de règle.

**Le pas du chemin par lots, et un plus léger.** `coral.runtime.run_executable` enveloppé, le même modèle :

| Lignes | Pas à la 20ᵉ position | dont la clé | Pas à la 200ᵉ position | dont la clé |
|---|---|---|---|---|
| 8 | 23,6 ms | 7,8 | 33,5 | 7,8 |
| 16 | 29,4 | 7,7 | 52,1 | 8,1 |
| 32 | 45,2 | 10,9 | 86,8 | 11,5 |
| 48 | 74,8 | 18,5 | 137,9 | 19,3 |
| 63 | 88,8 | 18,6 | 176,6 | 19,5 |
| 63, un classifieur de 64 sorties au lieu de 32 000 | 35,4 | 18,0 | 130,2 | 19,6 |

La part de la clé bouge à peine (18 programmes par pas, 126 Ko d'instructions, 330 Ko en entrée, 550 Ko en sortie) ; le pas était celui du processeur. `FusedNumpy` garde les 18 programmes et fait le reste en numpy : la même perte sur la clé (1,054 contre 1,055 sur 64 passages, 88,4 % contre 88,3 % des mots les plus probables comme le flottant), et 
| Lignes | tinygrad, 20ᵉ position | numpy, 20ᵉ | tinygrad, 200ᵉ | numpy, 200ᵉ | Jetons/s cumulés sur les lignes, numpy (20ᵉ, puis 200ᵉ) |
|---|---|---|---|---|---|
| 8 | 23,6 ms | 11,5 | 33,5 | 12,1 | 698, 662 |
| 16 | 29,4 | 12,1 | 52,1 | 14,0 | 1 324, 1 143 |
| 32 | 45,2 | 16,8 | 86,8 | 20,1 | 1 910, 1 595 |
| 48 | 74,8 | 25,6 | 137,9 | 31,9 | 1 872, 1 507 |
| 63 | 88,8 | 27,2 | 176,6 | 34,7 | 2 320, 1 815 |

La part de la clé dans un pas passe d'un cinquième à deux tiers : ce qui reste à gagner sur le chemin par lots est sur la clé (18 programmes par pas, environ 1 ms chacun quelle que soit leur taille).

**Seulement les jetons du corpus.** Le corpus français privé utilise 9 615 des 32 000 jetons. Avec la liste gardée à côté du point de contrôle (`<nom>.tokens.txt`), le classifieur calcule 9 615 logits au lieu de 32 000 sur les deux chemins. Sur la clé, mêmes tirages, mêmes textes :

| | Tout le vocabulaire | Les jetons du corpus |
|---|---|---|
| Prompt seul, un appel à la 12ᵉ position | 2,95 ms | 2,57 ms |
| Prompt seul, un appel à la 211ᵉ position | 6,16 ms | 5,64 ms |
| 8 histoires en lot, un pas | 11,0 ms (729 jetons/s) | 9,8 ms (820) |
| 32 histoires, un pas | 16,9 ms (1 891 jetons/s) | 15,6 ms (2 053) |
| 63 histoires, un pas | 28,3 ms (2 225 jetons/s) | 26,8 ms (2 355) |
| Perte sur 64 passages, prompt seul / par lots | 1,0293 / 1,0315 | 1,0287 / 1,0311 |

Cinq à quinze pour cent plus vite, rien de perdu : les 0,006 % des jetons des pages mises de côté que le corpus n'a jamais vus sont les seuls qu'il ne peut plus prédire.

**Ce que dépense un appel du chemin du modèle entier.** Mesuré le 29 novembre 2026 sur la clé à 500 MHz, l'appel d'un jeton partagé entre le temps de l'exécutable (USB et puce) et celui de l'hôte :

| Positions | Appel | USB et puce | Hôte |
|---|---|---|---|
| 12 | 2,85 ms | 2,17 | 0,66 |
| 24 | 3,01 | 2,26 | 0,76 |
| 61 | 3,05 | 2,51 | 0,60 |
| 111 | 4,00 | 3,20 | 0,77 |
| 161 | 5,14 | 4,16 | 0,92 |
| 211 | 5,91 | 4,91 | 1,00 |

Les octets envoyés sont 318 Ko à la 12ᵉ position et 1 097 Ko à la 211ᵉ : à partir de la 60ᵉ, le lien les porte à 243 Mo/s et rien d'autre ne compte. La part de l'hôte est le classifieur (0,34 ms) et de petits pas. De quoi le flot d'instructions est fait est dans [llm.fr.md](llm.fr.md#pistes).

**S'entraîner sous les 8 bits.** Mesuré sur le modèle français privé : 4 millions de jetons à un taux de 1e-5 descendant à 1e-6 (un premier essai à 1e-4, le taux d'une reprise d'entraînement, a abîmé le modèle en cent pas et a été arrêté). Le modèle flottant perd 0,010 (0,916 à 0,926 sur les fenêtres de validation) ; la clé gagne deux fois plus. Prompt seul : 1,048 à 1,029 contre le flottant, l'écart passant de +0,061 à +0,033, le mot le plus probable comme celui du flottant de 89,4 à 90,4 %. Par lots : 1,054 à 1,032, l'écart de +0,068 à +0,035, 88,4 à 90,1 %. Le jumeau dit ce qui a bougé : les poids de +0,011 à +0,002, le flux résiduel de +0,017 à +0,006, ce qui passe entre les multiplications de +0,028 à +0,017. Deux choses à savoir. L'entraînement écrit les plages sous lesquelles il a travaillé à côté de son point de contrôle (`model.ranges.json`), et la clé les lit pour le chemin par lots : sous des plages recalculées sur les nouveaux poids, ce chemin perd 1,119, une valeur extrême d'une calibration sur six passages élargissant une grille. Et le modèle flottant vaut 0,010 de moins, ce que voit le classement des propositions par probabilité.

**Un corpus plus grand par distillation, un pilote.** Sur une base française privée, 500 sujets sans page jugée assez bonne : un modèle de 27B du domaine (celui qui a écrit les meilleures pages de la base) en a écrit 1 500 textes (un chapô, une section, une question et sa réponse chacun), 1 403 ont passé les filtres, et le modèle a été ajusté sur 20 millions de jetons avec ces unités à 30 copies dans le corpus. Pertes flottantes, unité par unité :

| Point de contrôle | Pages or | Les textes du professeur pour 44 sujets tenus à l'écart de l'entraînement |
|---|---|---|
| Modèle remis, avant son passage sous les 8 bits | 0,9219 | 1,0384 |
| Après l'ajustement, dernier point | 0,9255 | 0,8765 |
| Après l'ajustement, moyenne des derniers points | 0,9246 | 0,8866 |

Sur la clé, après l'ajustement sous les 8 bits à 1e-5 : un prompt seul 1,0453 (dernier point) et 1,0421 (moyenne) contre 1,0293 pour le modèle remis ; par lots 1,0397 et 1,0395 contre 1,032 ; même vitesse. Recouvrement de ce que la clé écrit avec le texte du professeur pour le même sujet (ROUGE-L au-dessus du hasard, le score d'un texte écrit pour un autre sujet) : chapôs +2,1 (modèle remis) à +4,3 et +4,9 sur les 44 sujets tenus à l'écart, sections +2,7 à +0,9 et +1,6, réponses +7,4 à +8,8 et +7,8 ; sur 44 sujets que le modèle avait lus, chapôs +1,3 à +2,4. Douze pages d'essai (4 sujets, 3 modèles) : même qualité de langue (aucun bloc retenu avec un mot inconnu), un peu plus de répétitions rapprochées, des textes plus longs (16 % des textes générés coupés à 160 jetons, 10 % pour le modèle remis). Pas remis : un modèle de 15M prend la tournure du professeur, pas le contenu de chaque sujet. Un passage sur dix fois plus de sujets est en cours.

**Deux passages de plus (30 novembre 2026).** Même professeur, mêmes filtres, même recette (le dernier point, puis l'ajustement sous les 8 bits à 1e-5) : 4 694 sujets (13 200 textes), puis 7 449 (27 969 textes). Le premier a été remis sur la parole d'Arnaud ; le second est mesuré, pas remis. Chevauchement avec le texte du professeur au-dessus du hasard, en points de ROUGE-L, sur 44 sujets tenus à l'écart de tout entraînement et sur 44 sujets lus par les modèles :

| Sujets distillés | Tenus à l'écart : chapôs / sections / réponses | Lus : chapôs / sections / réponses |
|---|---|---|
| aucun (le modèle du 29 novembre) | +2,1 / +2,7 / +7,4 | +1,3 / +1,3 / +7,5 |
| 500 (le pilote) | +4,3 / +0,9 / +8,8 | +2,4 / +1,7 / +8,7 |
| 4 694 | +3,5 / +2,9 / +8,4 | +3,0 / +1,1 / +9,4 |
| 7 449 | +5,5 / +2,3 / +9,5 | +3,7 / +2,5 / +8,2 |

Ce que ça coûte ailleurs, en nats (plus bas = mieux), pour aucun, 4 694 et 7 449 sujets : le modèle flottant sur les fenêtres de validation 0,9263, 0,9276, 0,9313 ; sur la clé un prompt seul 1,0293, 1,0407, 1,0413 ; par lots sur 16 passages 1,032, 1,0522, 1,0683. Même vitesse. La langue tient : 99,6 % des textes sans mot inconnu (99,8 % pour le modèle du 29 novembre), 1,5 répétition rapprochée pour 100 mots (1,7) ; les modèles distillés écrivent plus long : 22 % des textes coupés à 160 jetons, contre 10 %. Doubler les sujets a gagné 3,6, 1,2 et 1,9 points de ROUGE-L sur les sujets tenus à l'écart, pour 0,004 nats. Un passage sur les 26 990 sujets est en génération.

## 30 novembre 2026 : le travail du processeur entre deux appels

Même PC, même clé. Deux mesures sur le modèle français privé de la forme de TinyStories-15M (textes de 200 jetons, température 0,7, top-k 40), une sur TinyStories-15M.

**Un pas du chemin par lots** (le chemin rapide : les trois programmes d'une couche sur la clé, numpy entre eux), chronométré ligne par ligne :

| Lignes | Positions | Un pas | Les 18 appels à la clé | Le processeur |
|---|---|---|---|---|
| 4 | 12 à 41 | 9,7 ms | 8,0 ms (83 %) | 1,6 ms |
| 4 | 120 à 149 | 9,8 ms | 8,0 ms (82 %) | 1,8 ms : les scores de l'attention 0,35, le classeur 0,6 |
| 16 | 12 à 41 | 10,1 ms | 8,1 ms (80 %) | 2,0 ms |
| 16 | 120 à 149 | 11,7 ms | 8,2 ms (70 %) | 3,5 ms : scores 1,1 (K est recopié à chaque couche, la mémoire de la conversation étant rangée position par position), le mélange 0,7, le classeur 0,8 |

La part de la clé ne dépend pas du nombre de lignes : un lot gagne par ses lignes jusqu'à ce que la part du processeur la rejoigne. Sans guide : 1 408 jetons/s sur 16 lignes, 408 sur 4.

**Le tirage sans guide** triait tout le vocabulaire et tirait un bruit par jeton : sur le chemin entier, 0,57 ms d'un pas de 4,09 ms au 200ᵉ jeton. `TinyLM.pick` prend les k meilleurs par `argpartition` et tire k bruits (même loi ; avec une graine donnée, plus le même jeton). Mesuré en alternance sur TinyStories-15M (température 0,8, top-k 40) : 224 → 272 jetons/s sur 110 jetons (+21 %), 204 → 232 sur 200 (+14 %) ; sur le modèle privé (température 0,7) : 245 → 284.

**Attendre la clé.** Sous Windows, le fil poste les transferts d'un bloc puis s'endort sur les événements jusqu'à ce que la clé réponde. Un appel du chemin par lots rapide dure 376 µs : 64 pour envoyer, 173 endormi (2,9 réveils), le reste pour récupérer. En l'attendant par une interrogation active de 200 µs au plus (`CORAL_SPIN`, le défaut) : 332 µs, et le cœur reste chaud pour le numpy d'entre deux. Mesuré avant et après sur le modèle privé (200 jetons, température 0,7) : 4 lignes sans guide 398 → 472 jetons/s, avec le guide vectorisé 363 → 420 ; 16 lignes 1 303 → 1 483 et 1 111 → 1 159 ; le chemin entier +3 %. Les textes sont les mêmes. Monter la priorité du fil donnait 4 % seul et rien avec l'attente active.

**Un guide** regarde 256 candidats à chaque pas, et son coût est payé une fois par ligne. Sur le modèle privé : 0,44 à 0,63 ms par appel (deux fois son temps en boucle serrée : les caches sont froids après l'attente de l'USB), 16 % d'un pas du chemin entier, 40 % d'un pas de 16 lignes. Les mêmes pénalités, calculées par des opérations sur tous les candidats à la fois au lieu d'une boucle (vérifiées jeton par jeton contre la première version) : 0,18 à 0,27 ms, 27 % de jetons en plus sur 16 lignes, 11 % sur 4, 9 à 10 % sur le chemin entier. Avec lui, 16 lignes écrivent à 1 111 jetons/s avec guide, 1 408 sans.

Reste : la mémoire de la conversation rangée transposée épargnerait la copie de K (environ 1 ms d'un pas de 16 lignes à la 150ᵉ position) ; les 8 ms de la clé sont au générateur de tinycoral, et la section qui suit dit ce que vaut un programme par couche et ce qui le bloque.

## 30 novembre 2026 : un programme par couche

Même PC, même clé, le modèle français privé.

**La couche en un seul programme, écrit pour le compilateur de Google.** Le générateur de tinycoral émet les produits de matrices et laisse le reste de la couche au PC : les additions, les normes, l'activation. `edgetpu_compiler` de Google (son binaire Linux dans un conteneur Docker ; `tinycoral/tools/compiler.py` le lance et garde le résultat par contenu) mappe une couche entière dès qu'elle est écrite en TFLite quantifié, en « forme conv » : chaque produit de matrices une `CONV_2D` 1×1 sur une image des M positions ([1, H, W, C] ; 16 lignes : 4×4), le résidu par `ADD`, la norme par `L2_NORMALIZATION` (l'échelle de sa sortie est imposée à 1/128 : le poids de la norme revient par un `MUL` par une constante), l'activation par `LOGISTIC` et deux `MUL`, puis les q, k, v de la couche suivante. Le programme prend le résultat de l'attention et le résidu, rend les q, k, v et le résidu, que le PC passe tel quel au programme suivant. Une couche : 18 à 20 Ko d'instructions, 1,05 Mo de paramètres, toutes les opérations « Mapped », 1,5 s de compilation.

**Exact.** Sur la clé, onze résultats intermédiaires du programme sont identiques, au bit près, à une émulation numpy du graphe quantifié.

**Ce que ça coûte.** Le modèle entier sur la clé (les q, k, v de la couche 0 sur le PC), les 16 passages de validation en 16 lignes : 1,1116 contre 1,0522 pour le chemin à trois programmes par couche (perplexité +6 %), 86 % des mots les plus probables identiques. L'émulation, qui reproduit la clé (+0,053 contre +0,059), place le coût dans le flux résiduel : 8 bits pour des tenseurs dont les extrêmes valent vingt à cinquante fois leur moyenne. Leurs plages étaient le maximum de chaque tenseur sur 300 passages ; au 99,995ᵉ percentile des mêmes passages, le modèle étant évalué sur d'autres : 1,0421 contre 1,0244 pour le chemin à trois programmes, +0,018.

**Pas plus vite, et bloqué pour ce compilateur.** Un appel du programme dure 0,68 ms contre 1,31 ms pour les trois qu'il remplace, et un pas passerait de 18 à 6 appels. Mais des modèles compilés séparément posent tous leurs paramètres à l'adresse 0 de la mémoire des poids de la clé : chaque chargement efface le précédent (vérifié sur la clé). Déplacer cette adresse (les exécutables disent où elle est : un champ de 32 bits, le même dans le programme de chargement et dans celui d'exécution) ne suffit pas non plus à tenir six programmes : la mémoire des poids est 16 tuiles de 512 Kio, et le compilateur découpe un programme de 1 Mo en morceaux d'environ 250 Kio sur trois ou quatre tuiles, tous les programmes compilés seuls sur les mêmes tuiles ; il en faudrait vingt. La voie qui reste est le générateur de tinycoral lui-même, qui place les morceaux des dix-huit blocs d'aujourd'hui où il veut. Il a déjà toutes les opérations de la couche en forme de lot, sauf deux : les convolutions, le FFN et son activation (`LOGISTIC`, `MUL`), et, vérifiées sur la clé pour une ligne, l'`ADD` du résidu et la norme L2 (`tinycoral\docs\isa\codegen_eltops.md`) ; reste à les enchaîner sur les lignes d'un lot dans un seul programme, et à en planifier six. D'ici là, une mesure exacte renvoie les poids d'une couche avant chacun de ses appels : 38 ms le pas.

**Ce que ce compilateur ne fait pas** (version 14.1) : laisser une opération au PC entre deux couches (« More than one subgraph is not supported »), donc un modèle donne un programme ; d'un modèle à plusieurs sous-graphes, il ne compile que le premier ; une opération personnelle inconnue est refusée ; des tenseurs int16 rendent le modèle « not quantized ».

**La voie qui reste, faite le même soir : le générateur de tinycoral lui-même.** `coral/codegen/fused_layer.py` construit le même programme sans le compilateur : chaque instruction vient des encodeurs de tinycoral, et la place des poids est décidée par un plan à nous (six couches sur 13 tuiles ; les matrices dont le dernier groupe de 64 sorties est bourré restent sous 256 Kio dans leur tuile). Octet pour octet celui du compilateur, de 16 à 256 lignes (101 programmes au test d'acceptation, 96 de plus pendant l'ajustement). Sur la clé, Arnaud présent : les six programmes chargés une fois (6,04 Mo en 17 ms) rendent les octets du compilateur pour chaque couche, dans trois ordres d'exécution, avec deux calibrations des plages du résidu : 48 vérifications sur 48, pas de blocage. La part de la clé dans un pas passe de 8,1 ms (dix-huit appels) à 4,4 ms (six).

**Dans le chemin par lots** (`llm_reborn.FusedLayers`, `TinyLM(layers=True)`, `--layers` sur les serveurs ; hors service par défaut). Le flux résidu traverse le lien en 8 bits, donc le point de contrôle a besoin des plages de ses tenseurs résiduels : `train\residual_ranges.py` les mesure sur du texte du domaine du modèle, à un percentile de |valeur|. Ce percentile compte plus que prévu, et change entre deux ajustements d'une même base. En émulation, sur le modèle du matin : le maximum coûte +0,066 nats, le 99,995ᵉ percentile +0,018. Sur le modèle du soir : le maximum +0,61, le 99,995ᵉ +0,13, le 99,99ᵉ +0,038, le 99,992ᵉ +0,10 : un optimum étroit, car entre 0,005 % et 0,01 % des valeurs se trouvent les extrêmes qui portent du sens. Des plages lues séparément de chaque côté ne font pas mieux.

Mesuré sur la clé avec le modèle du soir, ses plages au 99,99ᵉ percentile :

| | Trois programmes par couche | Un programme par couche |
|---|---|---|
| 64 passages de validation, 16 lignes | 1,0383 nats | 1,0626 (+0,024, perplexité +2,5 %) |
| Un pas à la 150ᵉ position, 16 lignes | 12,47 ms (1 283 jetons/s) | 9,91 ms (**+26 %**) |
| Un pas à la 150ᵉ position, 4 lignes | 9,69 ms (413 jetons/s) | 7,23 ms (**+34 %**) |
| Avec un guide, 2 lignes de 90 jetons | 197 jetons/s | 267 (+35 %) |
| Chevauchement avec le texte du professeur au-dessus du hasard, 44 sujets tenus à l'écart : chapôs / sections / réponses | +5,5 / +2,3 / +9,5 | +3,2 / +3,2 / +9,5 |
| Répétitions rapprochées pour 100 mots | 1,50 | 2,78 |
| Textes coupés à 160 jetons | 21,6 % | 35,8 % |

La perte dit +0,024 ; ce qu'écrit la page en dit plus : environ la moitié du gain du jour en rétention est rendue, et les répétitions rapprochées doublent. Donc l'option reste une option. Pour avoir la vitesse et la pertinence, il faut ajuster le modèle sous ces quantifications (le flux résidu en 8 bits dans le jumeau flottant) : fait le soir même, paragraphe suivant.

**Ajusté sous ces quantifications (le soir même : 4 millions de jetons à 1e-5).** Le jumeau flottant a gagné ce chemin : chaque tenseur que le programme voit, sur sa grille de 8 bits. Sur la clé, les mêmes 64 passages à 16 lignes : 1,0488 contre 1,0626 avant l'ajustement, et 1,0383 pour le chemin à trois programmes : plus de la moitié de l'écart comblée, perplexité 2,85 contre 2,82. Ce qu'écrit la page a perdu les défauts du mode fusionné : répétitions rapprochées 1,50 pour 100 mots (2,78 ; le chemin à trois programmes 1,50), textes coupés à 160 jetons 18,8 % (35,8 % ; 21,6 %), le recouvrement avec le texte du professeur dans le bruit de la mesure (+3,9 / +2,9 / +10,1 contre +5,5 / +2,3 / +9,5). Même vitesse (+31 % sur 16 lignes, +49 % sur 4). Les mêmes poids sous le chemin à trois programmes : 1,1880 : un modèle ajusté pour un chemin ne vaut rien sous l'autre. Une leçon de mesure : la validation de l'ajustement, 32 fenêtres prises n'importe où dans le texte, disait la perte quantifiée baissée de 0,078 ; sur des lignes qui commencent là où un document commence, comme celles de la page, elle a baissé de 0,012 (jumeau) et 0,014 (clé). Les fenêtres qui commencent au milieu d'un texte portent un écart de quantification deux fois plus grand, et elles ne sont pas le régime de la page. `train\qat.py --depuis-debut` ajuste et valide là où un document commence.

**Deux tours de plus la même nuit, et ce qu'emporte un point de contrôle ajusté.** Depuis ce modèle, 8 millions de jetons de plus sur des lignes qui commencent là où un document commence : sur la clé 1,0443 en fusionné (v7b standard 1,0383), un pas de 10,14 ms (+28 %), le recouvrement avec le texte du professeur +4,4 / +2,2 / +9,0 : meilleur sur la perte, mais les textes ne s'arrêtent plus (36 à 39 % coupés à 160 jetons, 18,8 % après un tour) : pas candidat. Son modèle flottant était passé de 1,007 à 1,099 : les poids étaient allés sur les grilles. Un troisième tour depuis le départ, une série sur deux par le modèle lui-même (`--paths layers,float`), garde le flottant (1,004) et n'apprend rien aux grilles (1,063 en fusionné, comme sans ajustement). Le jumeau flottant sur les mêmes 64 lignes :

| Point de contrôle | Flottant | Prompt seul | Trois programmes par couche | Un programme par couche |
|---|---|---|---|---|
| Avant | 1,0072 | 1,0404 | 1,0399 | 1,0660 |
| 4 millions de jetons, un programme par couche | 1,0312 | 1,1101 | 1,0437 | 1,0536 |
| 12 millions | 1,0991 | 1,2173 | 1,0310 | 1,0398 |
| 8 millions, dont la moitié en flottant | 1,0044 | 1,0738 | 1,0406 | 1,0630 |

Un point de contrôle ajusté pour un chemin va avec ce chemin (sur la clé, le premier d'entre eux : 1,049 avec un programme par couche, 1,188 avec trois). Donc `qat.py --paths layers` laisse un fichier vide `<stem>.layers` à côté de son point de contrôle, et tout `TinyLM` (la page, l'api, les outils) prend ce chemin par défaut ; `--three-programs` sur les serveurs le refuse. Un programme par couche avec le premier ajustement : +31 % sur 16 lignes, textes coupés 18,8 % contre 21,6 % pour trois programmes, répétitions 1,50 pour 100 mots comme avant ; la page garde trois programmes jusqu'à la mesure de son endurance en durée.

**Mesuré depuis (1er décembre).** Endurance : 30 minutes de pages en continu par le serveur dans ce mode, 383 requêtes, 373 222 jetons, aucune erreur, la même vitesse à la fin qu'au début (-2 %). Rétention sur un plus grand échantillon, 150 sujets vus à l'entraînement, trois formes, deux variantes chacune (900 textes par modèle) : recouvrement avec le texte du professeur au-dessus du hasard, chapôs / sections / réponses ; puis mots répétés pour 100 et textes coupés à 160 jetons :

| | Trois programmes : le modèle du soir | Trois programmes : 80 millions de jetons de plus, dernier point | Trois programmes : 80 millions de plus, moyenne des huit derniers | Un programme par couche : le modèle du soir, ajusté | Un programme par couche : 80 millions de plus, ajusté |
|---|---|---|---|---|---|
| 150 sujets | +3,3 / +3,3 / +8,6 | +3,9 / +3,7 / +8,7 | +3,0 / +2,9 / +8,7 | (44 sujets : +3,9 / +2,9 / +10,1) | +3,4 / +2,0 / +8,6 |
| répétitions / coupés | 1,57 / 23,0 % | 1,61 / 25,9 % | 1,49 / 24,3 % | (1,50 / 18,8 %) | 1,48 / 23,2 % |

Quatre candidats à un point près les uns des autres, alors que le niveau de hasard bouge lui-même d'un point entre deux mesures : 80 millions de jetons de plus (54 000 pages distillées) n'ont rien apporté de mesurable sur la clé, et le chemin d'un programme par couche, une fois le modèle ajusté pour lui, ne coûte rien dans ce qu'écrit la page. Son coût est 0,010 nats sur les passages de validation (+1 % de perplexité) pour +16 à +31 % sur 16 lignes et +32 à +49 % sur 4. Donc le modèle privé remis depuis est celui du soir, ajusté pour ce chemin, avec son fichier `<stem>.layers` : la page, l'api et les outils prennent ce chemin par défaut, et le dialogue à une ligne garde le point de contrôle précédent, meilleur là (1,040 contre 1,110).

## 1er décembre 2026 : l'entraînement sur une carte louée

`train\train_model.py` et `train\qat.py` tournent sur une carte CUDA (`--device cuda`, le défaut quand il y en a une), la recette inchangée. Un modèle de 15M est une petite charge pour une carte ; sa projection sur le vocabulaire ne l'est pas (32 000 sorties à chaque position) : la vitesse de la carte compte. Le même entraînement, depuis TinyStories-15M sur un corpus privé de 65 M de jetons, sur le processeur de ce PC et sur une T4 louée à l'heure (Colab) :

| | Processeur de 16 cœurs, bfloat16 | T4, bfloat16 émulé | T4, float16 |
|---|---|---|---|
| jetons/s | 5 300 à 6 400 | 16 600 | 55 000 à 60 000 |
| 220 millions de jetons | 10 h | 3 h 40 | 1 h 08 |

**Comment le portage a été vérifié.** Sur le processeur, l'entraîneur porté redonne les chiffres d'avant chiffre pour chiffre (10,028, 8,484, 7,371, 6,270, 5,484 aux pas 10 à 50, validation 5,406). Une carte ne peut pas être vérifiée ainsi : les pertes entraînées bougent avec la seule arithmétique (0,04 sur la validation entre 8 et 30 fils d'un même processeur ; 0,14 entre deux passages en float16 dont le multiplicateur de gradient saute des premiers pas différents). Ce qui ne bouge pas : la perte de validation avant le premier pas, dont le journal et `val.tsv` commencent maintenant — 11,6454 sur le processeur, 11,6456 sur la T4 en bfloat16 émulé, 11,6473 en float16, 11,6453 sur une machine de deux cœurs. C'est sur ce point fixe qu'une répétition de 50 pas est jugée avant de confier un long entraînement à une machine louée. Puis l'entraînement lui-même : la validation de la carte est restée à 0,01 de celle du processeur sur tout le parcours (1,112 contre 1,115 au pas 4 100) et a fini à 1,014.

Un piège en route : `torch.cuda.is_bf16_supported()` répond oui sur une T4, où bfloat16 n'est qu'émulé, 3,5 fois plus lent que float16. L'entraîneur garde float16 sur ces cartes, avec un multiplicateur de gradient, et ses premiers pas sont plus lents (42 000 jetons/s au pas 10 sur un passage qui s'est stabilisé à 60 000) : une carte se juge sur son dernier débit affiché.

**Ce que coûte une session.** Tout ce qui n'est pas la mesure de la clé elle-même peut quitter ce PC : les jetons comprimés cinq pour un (34 Mo pour 194 millions), vérifiés par leur sha256 une fois montés ; les poids de TinyStories pris par la machine sur Hugging Face ; 35 s d'envoi à 2,5 Mo/s ; les points de contrôle revenus à 2 à 8 Mo/s. Sur la T4 : la répétition 2 min, le prétrain 68, l'ajustement sur 40 millions de jetons 12,7, l'ajustement fusionné (4 millions de jetons) 4,5 à 24 000 jetons/s ; 90 minutes en tout, 1,9 unité à 1,24 l'heure, là où le processeur aurait travaillé 12 h 30. Deux leçons, payées 1,5 unité : une connexion perdue n'est pas une machine morte (le premier passage a été fermé à 93 % de son prétrain par une chaîne qui a pris l'un pour l'autre), et le résultat d'une longue étape quitte la machine louée dès qu'il existe.

## 1er décembre 2026 : un corpus trié par les règles éditoriales

Les règles éditoriales d'une équipe de production (la fenêtre de longueur de chaque partie, les accords repérés par un lexique de 382 000 formes, un correcteur), appliquées en lecture seule aux 19 121 pages d'une base privée, pondèrent chaque page : aucune faute certaine, 5 ou 4 ; des fautes souples seulement, 3 ou 2 ; une faute dure ou la marque du correcteur, 0. Les pages qu'écrivait le modèle de 15M étaient 25 % publiables selon ces règles, et 4 à 6 % de ses textes portaient un accord certainement fautif. Deux candidats sont sortis du corpus trié (65 M de jetons, contre 86 M pour le corpus non trié plus ses pages distillées), chacun ajusté pour le chemin « une couche = un programme » et mesuré sur la clé :

| | Le modèle remis (corpus non trié) | 40 millions de jetons sur le corpus trié, depuis le modèle d'avant ajustement | Tout l'entraînement refait sur le corpus trié (220 M, puis 40 M) |
|---|---|---|---|
| Perte sur la clé, 64 passages jamais entraînés | 1,0488 | 1,0513 | 1,0935 |
| Recouvrement avec le texte du professeur au-dessus du hasard, 150 sujets (chapô / section / réponse) | +3,5 / +2,7 / +9,1 | +4,3 / +3,0 / +9,1 | +3,0 / +2,3 / +7,8 |
| Textes à accord certainement fautif, 900 textes | 4,0 % | 5,2 % | 2,7 % |
| Textes coupés à 160 jetons | 21,0 % | 23,0 % | 23,1 % |
| Pages publiables selon les règles | 25 % | 25 % | non mesuré |

Lecture : trier le corpus coûte plus qu'il ne rapporte. Retirer les pages fautives retire aussi de la diversité : le troisième candidat écrit moins d'accords fautifs (2,7 % contre 4,0 %) mais connaît moins bien la langue (+0,045 nats, et le contenu du professeur un peu moins retenu dans chaque forme), et le second ne change rien. Aucun des deux n'a été remis. Ce que cela suggère pour un corpus de cette taille (des dizaines de millions de jetons) : quand une faute est certaine et sa correction déterministe, corriger le texte plutôt que jeter la page ; quand elle ne l'est pas, le classement des propositions par les règles n'enlève rien à la vraisemblance.
**Le rédacteur, plutôt que le corpus.** Le rédacteur de pages du modèle privé (des propositions par lots sur la clé, classées par la vraisemblance que leur donne le modèle en flottant) écrivait des pages dont 25 % passaient les règles éditoriales d'une équipe de production. Ce qui ratait : des fautes de grammaire que seul un correcteur voit (6 pages sur 8), une section de 79 mots sous une fenêtre de 80 (4 sur 8), un titre générique (2), « souvent » quatre fois (1). Quatre changements, aucun dans le modèle. Chaque proposition passe par LanguageTool avant le classement, et une faute de grammaire la classe après les propres. Les fenêtres de longueur sont celles, exactes, des règles, et une page garde de 3 à 5 sections, toutes dans leur fenêtre quand il y en a assez. Les titres génériques des règles sont écartés du plan, remplacés par ceux des autres plans du modèle. La proposition retenue est corrigée par les suggestions de LanguageTool, et seulement quand le modèle en flottant trouve le texte corrigé aussi probable que l'original. Sur les mêmes 8 mots-clés, notés avec les seuils des règles, leurs expressions régulières et leurs réglages de LanguageTool (sans Grammalecte) : 8 pages sur 8 sans aucun motif contre 1, 8 publiables contre 3 ; environ 80 s par page au lieu de 32 (6 propositions par bloc au lieu de 4, et 48 passages dans LanguageTool). Un garde-fou appris en route : le lexique des règles lève 3 537 alertes « déterminant + nom » dans le corpus, fausses pour la plupart sur les emprunts du métier (« du peps », « le silicone », « un doudou ») ; un dictionnaire du genre que chaque nom porte dans le corpus lui-même (10 792 noms) tranche à sa place, et le rédacteur ne corrige jamais « le silicone ».

## 3 décembre 2026 : un modèle français entraîné depuis zéro

Même PC, même clé. Le but : un modèle qui tourne sur la clé et parle français, entraîné sur des données ouvertes seulement, pour pouvoir être donné — et une recette que chacun peut refaire sur une carte louée.

**Un vocabulaire français.** Celui de Llama-2 a été appris sur de l'anglais : sur du français, il dépense 1,851 jeton par mot. `train\train_tokenizer.py` apprend une BPE au niveau des octets sur votre texte, avec les conventions de Llama-2 (une espace en tête de pièce, les chiffres à part, les caractères rares repliés sur leurs octets), et l'écrit deux fois : `tokenizer.json` pour le tokenizer rapide, `tokenizer.bin` pour la clé. Appris sur 100 Mo du shard français d'`allenai/c4`, un vocabulaire de 16 384 pièces dépense 1,439 sur les mêmes 300 pages françaises tenues à l'écart d'un corpus privé : 22 % de jetons en moins, donc 28 % de texte en plus dans les 256 du contexte, et un classifieur deux fois plus petit à entraîner. Deux pièges en route : sans espace en tête des pièces ni plafond sur l'alphabet, un premier vocabulaire fusionnait à travers les espaces et ne gagnait que 2 % ; et l'entraîneur vérifie maintenant, sur une centaine de textes du corpus, que les deux fichiers donnent les mêmes jetons — `train\check_model.py` à chaque poussée.

**Sur une A100 louée.** Tout en une session, les fichiers revenus sur ce PC avec leur SHA-256 vérifié :

| Étape | Jetons | Durée |
|---|---|---|
| Un shard d'entraînement de FineWeb-2 (`fra_Latn`) en jetons, lu en flux, coupé en passages de 950 caractères | 300 millions | 2,4 min |
| **fr-base-16k**, depuis des poids aléatoires | 800 millions | 18,7 min à 870 000 jetons/s |
| `btecsec/tinystories-fr` en jetons (histoires de 250 jetons au plus) | 2,9 millions | 0,8 min |
| **TinyStories-FR-11M**, depuis fr-base-16k | 50 millions | 1,7 min |
| Sous les 8 bits du chemin « une couche = un programme » (`train\qat.py --paths layers`) | 4 millions | 1,6 min à 67 000 jetons/s |

25 minutes du shard aux deux points de contrôle. La vitesse vient du vocabulaire (16 384 sorties au classifieur au lieu de 32 000 : une T4 faisait 55 000 à 60 000 jetons/s avec celui de Llama-2, le 1er décembre) et de `--compile`, la passe avant enveloppée dans `torch.compile`. Validation : 3,674 nats par jeton pour le socle sur 2 millions de jetons du shard de test, 1,804 pour TinyStories-FR-11M sur 806 histoires tenues à l'écart (les derniers points de contrôle, avant leur moyenne).

**Sur la clé** (température 0,8, top-k 40, sans guide de décodage). Perte sur 64 histoires de la partition de validation de TinyStories-fr (11 690 jetons), en nats par jeton :

| Point de contrôle | Flottant, sur le processeur | Un prompt : le transformeur entier sur la puce | 16 prompts, trois programmes par couche | 16 prompts, une couche = un programme |
|---|---|---|---|---|
| fr-base-16k | 3,384 | 3,443 | — | — |
| TinyStories-FR-11M | 1,647 | 1,696 | 1,676 | — |
| TinyStories-FR-11M-layers | 1,656 | 1,698 | — | 1,689 |

Le jumeau flottant de l'arithmétique de la clé donne les mêmes pertes à 0,007 près (1,6894 contre 1,6962 sur un prompt ; 1,6756 contre 1,6756 et 1,6893 contre 1,6890 par lots). Les 8 bits coûtent 0,049 nat par jeton sur un prompt et 0,029 par lots, aucun point de contrôle n'ayant été ajusté pour ce chemin ; l'ajustement pour une couche = un programme coûte 0,013 par lots par rapport à l'autre chemin (1,676 à 1,689). fr-base-16k n'a jamais lu d'histoire de cet ensemble : les 50 millions de jetons d'histoires l'ont fait passer de 3,443 à 1,696.

Débits, sur des générations entières, la lecture du prompt comprise, quatre débuts d'histoires et 160 jetons nouveaux au plus (mots par seconde, jetons par seconde entre parenthèses) :

| | 1 prompt | 4 prompts | 8 prompts |
|---|---|---|---|
| TinyStories-FR-11M | 184 (245) | 269 (337) | 493 (638) |
| TinyStories-FR-11M-layers | 184 (256) | 429 (539) | **682** (864) |
| TinyStories-FR-11M-layers, avec sa `tokens.txt` de 7 955 jetons au classifieur | — | 462 (596) | **781** (996) |

Mesuré de nouveau le 5 décembre 2026, sur le `main` fusionné, un seul début (« Il était une fois ») et 200 jetons nouveaux au plus, médiane de deux passages (un prompt : le chemin puce, médiane d'une séance de passages alternés) :

| | 1 prompt | 4 prompts | 8 prompts |
|---|---|---|---|
| TinyStories-FR-11M | 306 (402) | 326 (413) | 607 (785) |
| TinyStories-FR-11M-layers | 306 (402) | 436 (555) | 797 (1 016) |
| TinyStories-FR-11M-layers, avec sa `tokens.txt` au classifieur | — | 556 (732) | **1 015** (1 311) |

Un pas à la 150ᵉ position : 13,66 ms pour 16 lignes à trois programmes par couche, 10,75 à un ; 9,25 ms pour 4 lignes, puis 6,72. Sur un prompt seul le transformeur entier est sur la puce : les deux points de contrôle vont à la même vitesse. Avec la liste de jetons, le classifieur ne perd rien de mesurable (1,685 contre 1,689 ; 4 cibles sur 11 690 étaient hors liste).

Lecture : le vocabulaire français fait les mots — 1,25 à 1,39 jeton par mot dans ces histoires, si bien que 245 jetons/s font 184 mots/s. Une couche = un programme, avec ses 4 millions de jetons d'ajustement, donne 38 % de mots en plus sur huit prompts pour 0,013 nat. Le modèle compte 10,7 millions de paramètres (4,7 millions d'entre eux dans la table d'embedding) et écrit ce qu'il est : un conteur de TinyStories en français, qui se répète et dont la logique divague — interrogé sur la photosynthèse, il finit par une morale. Il est sur Hugging Face ([Arnaud7513/TinyStories-FR-11M](https://huggingface.co/Arnaud7513/TinyStories-FR-11M), rapporté par `get_models.py --fr`) avec le socle dont il vient, pour que chacun lance un modèle français à lui.

## 4 décembre 2026 : toutes les sorties de l'opération Edge TPU contre le runtime de Google

`bench\official_reference.py` fait tourner deux fois les 14 modèles de pycoral ayant une opération Edge TPU, sur les mêmes octets d'entrée (son perroquet redimensionné à l'entrée de chaque modèle) : ici, et avec le runtime de Google (libedgetpu 2021 dans son propre Python 3.9, gardé sur le PC). Les sorties comparées sont celles de l'opération — chaque modèle est copié avec elles pour sorties de graphe — pour que ce que l'hôte fait ensuite (un post-traitement, un arg max) ne puisse pas masquer une différence. Chaque modèle tourne en premier programme après un reset des deux côtés ; les octets d'un tenseur signé diffèrent de 0x80, ceux de la puce étant non signés.

| Modèle | Sorties comparées | Octets | Identiques |
|---|---|---|---|
| MobileNet v2 224 (iNat plantes, iNat oiseaux, ImageNet), EfficientNet-EdgeTPU S et M, MobileNet v1 extracteur d'empreinte et L2-norm | 1 chacun | 7 118 | oui |
| SSD MobileNet v2 COCO 300, SSD MobileNet v2 visages 320 | encodages de boîtes, scores de classes | 194 319 | oui |
| MobileDet SSD 320 (int8) | encodages de boîtes, scores de classes | 193 230 | oui |
| DeepLab v3 MobileNet v2 (PASCAL, 1 de ses 2 cartes), DeepLab Cityscapes | 1 chacun | 299 475 | oui |
| EfficientDet-Lite0 320 (int8) | 4 de ses 6 | 1 721 250 | oui |
| Le modèle de circulation (une image, deux états LSTM) | encodages de boîtes, scores de classes, les deux nouveaux états | 256 000 | oui |
| Tous | | **2 672 392** | **chaque octet** |

Ce qu'a montré la première passe de la comparaison :

- Le modèle de circulation différait sur 24 % de ses encodages de boîtes, d'un cran. `Program.run_bytes()` ne donnait qu'un tampon à un programme dont les trois indications d'entrée sont toutes à l'offset 0 : la puce lisait les 20 480 premiers octets de l'image comme chaque état LSTM. Les autres entrées d'un modèle restent maintenant à leur point zéro (`others=` les donne).
- MobileDet répond d'une façon la première fois qu'il tourne après un reset, d'une autre ensuite — 1 234 de ses 8 136 octets de boîtes, de 4 au plus ; 5 453 de ses 185 094 octets de scores, de 8 — et d'une troisième après que d'autres programmes ont tourné : il lit de la mémoire de puce avant de l'écrire. Le runtime de Google fait pareil, exécution pour exécution ; ici, pareil à 250 comme à 500 MHz.

`bench\postprocess.py` donne au TFLite_Detection_PostProcess de host_graph la réponse du noyau officiel (litert exécute l'opérateur, réduit à un modèle à lui tout seul) sur les mêmes octets : modèle de circulation, SSD MobileNet v2 et MobileDet, une image et 40 tirages aléatoires chacun, entrées 8 bits comme flottantes. Avant, les boîtes étaient bornées à l'image avant la suppression, et à partir de la 17ᵉ détection quelques-unes différaient ; maintenant chaque nombre, classe, score et coin est celui du noyau — les coins que host_graph rapporte étant bornés, là où ceux du noyau sortent de l'image.

## 4 décembre 2026 : ce que coûte le cœur scalaire, et le softmax de l'attention jusqu'à 3,3 fois plus court

Le softmax de l'attention tourne sur le cœur scalaire de la puce, un score à la fois, dans la séquence qu'edgetpu_compiler émet pour lui (`softmax_words_seq`) : 51 paquets d'instruction par score, en trois passes sur chaque rangée. `bench\scalar_cost.py` mesure ce que coûte ce cœur, avec de petits programmes à nous (les 256 octets de l'hôte amenés en mémoire scalaire, puis des boucles scalaires), pour qu'une séquence plus courte s'écrive à partir de faits :

| Sur le cœur scalaire, à 500 MHz | Mesuré |
|---|---|
| Un paquet dans une boucle 0x23 | 4,0 ns, opération de l'ALU, lecture, écriture ou unité spéciale pareil ; 2,2 ns pour la boucle elle-même |
| Un mot hors boucle, NOP ou utile | environ 50 ns pendant que la clé est alimentée : 16 octets aux 300 Mo/s du bus, le débit du flux et non celui du cœur (`bench\scalar_cost.py straight` : 8 192 NOP à la suite à 52,6 ns chacun, autant d'additions à 53,8, autant de produits et de sommes à 41,8, l'écart étant la dérive d'un appel) ; rien de mesurable une fois sur la clé : 8 192 NOP envoyés avant l'entrée font le même appel qu'aucun |
| Un résultat de l'ALU | bon dès le paquet suivant |
| Un registre chargé | bon 2 paquets après sa lecture : 1 NOP |
| Un résultat de l'unité spéciale | bon 3 paquets après son instruction : 2 NOP |
| Un paquet portant une opération de l'ALU et une lecture, une écriture ou celle de l'unité | les deux s'exécutent, au prix d'une |
| Une barrière sans rien à vider | reset17 13 ns de plus qu'un NOP, un vidage 6 ns, un scsync 50 ns, une barrière de signal 484 ns |
| exp2, 4 096 valeurs | 51 identiques au bit près au float32 de numpy, les autres à 57 ulp au plus : une erreur relative de 4,8e-6 au plus (18 bits gardés), 1,35e-6 en moyenne |
| recip, 4 096 valeurs | 20 identiques, à 186 ulp au plus : 1,6e-5 au plus (16 bits), 5,2e-6 en moyenne |
| i2f, fmul, fmax | exacts, 4 096 sur 4 096 |
| f2i | arrondit au plus proche, les milieux au pair |

`softmax_words` (`coral\codegen\attention.py`) garde les opérations float32 du compilateur et leur ordre — `eltops.softmax_ref` reste son modèle bit à bit — et fait le même travail en 15 paquets par score : deux scores à la fois, une lecture montée avec une opération arithmétique, une écriture avec la somme qui la suit. Le plus grand est pris sur les octets bruts (i2f est exact et garde leur ordre) et déquantifié une fois : 3 paquets. Chaque exponentielle est écrite sur son score et sommée dans l'ordre : 8. La probabilité est faite à partir de l'exponentielle écrite, au lieu d'une seconde exponentielle : 4.

| 6 rangées | 16 positions | 64 positions | 256 positions |
|---|---|---|---|
| Un softmax, la séquence du compilateur | 26,5 µs | 86,2 µs | 323,5 µs |
| Un softmax, `softmax_words` | 11,2 µs | 29,7 µs | 98,5 µs |
| Le programme d'attention entier, o vers l'hôte, la séquence du compilateur | 344 µs | 472 µs | 1286 µs |
| Le programme d'attention entier, `softmax_words` | 299 µs | 440 µs | 1065 µs |

Les mots de p sont ceux de la séquence du compilateur à tout nombre de positions de 1 à 256 (`bench\scalar_cost3.py words` : 24 tailles, des octets gaussiens et d'autres uniformes), et o est le même. `coral.isa.scalar_core.run`, l'interpréteur, prend les latences mesurées ; les tests y font passer les deux séquences aux latences de la clé et trouvent les mêmes p à 71 tailles.

Ce que les mesures ont corrigé :

- p était en quatre copies de son octet, pour que la multiplication p·V le trouve sur chaque voie de son mot ; avec p dans l'octet de poids faible seul, le produit est le même (o identique à 16, 64 et 256 positions).
- L'unité spéciale lit `s[unk_3]` et écrit `s[vs_reg_w]` : 4 096 valeurs passées par chaque disposition donnent la réponse de `unk_3`. Le compilateur écrit le même registre dans les deux champs.
- Les 4 NOP après chaque lecture et le NOP après chaque exponentielle sont plus qu'il n'en faut au cœur : 1 et 2.

Sur le modèle entier (TinyStories-15M, le chemin de la clé avec la mémoire de la conversation gardée ; `bench\scalar_cost3.py model`), les sorties sont les mêmes position par position sur 256 positions (x_out et chaque k'|v : pas un octet ne diffère) et une histoire de 172 jetons est le même texte.

| | La séquence du compilateur | `softmax_words` |
|---|---|---|
| Un appel, sans bloc envoyé en avance : moyenne sur 256 positions | 4,29 ms | 3,67 ms |
| le même, sur les 8 premières positions | 2,08 ms | 2,01 ms |
| le même, sur les 32 dernières positions | 5,58 ms | 4,36 ms |
| L'appel tel que le fait le chemin d'une histoire (son premier bloc d'instructions envoyé en avance) : moyenne sur une histoire de 172 jetons | 2,64 ms | 2,35 ms |
| le même, sur les 32 derniers jetons | 3,09 ms | 2,59 ms |
| L'histoire | 273 jetons/s | 284 jetons/s |
| | 198 mots/s | 206 mots/s |

Les vitesses de l'histoire sont les médianes de 5 passages chacun, en alternance, un processus par passage (de 265 à 286 contre de 275 à 304 jetons/s). D'une séance à l'autre la machine entière dérive de 7 % : seuls les passages d'une même séance se comparent. Un appel de cette histoire, avec `softmax_words`, prend 1,74 ms sur la clé (1,0 sur ses premières positions, 2,1 sur ses 32 dernières) et l'hôte 1,54 ms entre deux appels, mesurés appel par appel ; le compte du pas lui-même, 2,35 et de 0,85 à 0,9, attribuait à la clé les 0,2 à 0,5 ms où démarre le fil qui envoie le bloc du programme suivant. Le ramasse-miettes n'y prend rien (4 collections dans une histoire, la même vitesse avec lui gelé ou coupé). Le modèle de la page, TinyStories-FR-11M, sur une histoire de 122 jetons à partir d'une invite en français : 310 -> 334 jetons/s et 236 -> 249 mots/s (médianes de 2 passages chacun). Un appel gagne moins que le softmax seul (1,15 de 1,35 ms à la 256ᵉ position sans bloc envoyé en avance, 0,5 de 0,9 vers la 172ᵉ avec un) : où va le reste est la prochaine mesure. Un appel garde 1,7 ms qui ne dépendent pas de la longueur, et ses scores et p.V grandissent avec la longueur comme le softmax avant (0,14 et 0,13 ms par couche à 256 positions).

Où va le reste, mesuré en chemin. Un mot d'instruction déjà sur la clé ne coûte rien : un programme de 8 192 NOP hors boucle répond en 0,20 ms quand ils sont arrivés 0,2 ms avant l'entrée (0,17 sans eux) et en 0,58 ms quand ils arrivent pendant l'exécution ; après 20 ms de repos les mêmes appels prennent 0,34 et 0,37 : la clé se réveille. Le programme entier à 16 positions prend 2,05 ms sans son premier bloc envoyé en avance, 2,15 ms quand il est envoyé juste avant l'appel, 1,52 ms quand il est arrivé 5 ms avant (à 8 positions 1,97, 2,23 et 1,42 ms ; à 64, 3,18, 3,40 et 2,80). Sur le chemin d'une histoire, appel par appel : le fil qui envoie le bloc suivant démarre 0,3 ms après un appel, son écriture dure 0,87 ms (302 Mo/s) et finit 0,2 ms avant l'appel suivant, qui l'attend 0,05 ms. Un appel fait donc 1,74 ms et l'hôte 1,54, dont 0,2 à 0,5 à démarrer ce fil, 0,3 à 0,55 dans le classifieur (37 Mo par OpenBLAS) et 0,14 dans les formules de l'embedding et du rope. Envoyer le bloc depuis l'appel, derrière ses mots, a été essayé : la clé l'accepte derrière un petit programme (15 appels, la même sortie), mais derrière le programme du modèle entier l'appel n'a jamais répondu, et la clé a dû être débranchée (13 h 36). La dernière couche avec `softmax_words`, étape par étape : à 16 positions 0,10 ms pour q, 0,12 pour les projections, 0,15 pour p.V, 0,25 pour la fin ; à 256, 0,15 pour les scores, 0,14 pour le softmax, 0,19 pour p.V, 0,11 pour le rassemblement.

Le temps de l'hôte, 5 décembre 2026. Trois changements sur l'hôte, la clé voyant les mêmes mots dans le même ordre : un fil par clé écrit les blocs envoyés en avance (un fil démarré à chaque envoi coûtait 0,2 à 0,5 ms entre deux appels) ; l'embedding quantifié d'un jeton et le rope d'une position sortent de tables faites une fois au lieu de leurs formules à chaque pas (0,14 ms) ; OpenBLAS reçoit 8 fils pour le produit matrice-vecteur du classifieur (37 Mo : avec tous les cœurs il perd plus à les réveiller qu'ils n'apportent, 0,67 contre 0,49 ms un appel tous les 3 ms sur 32 cœurs logiques). Mesuré sur la clé, les mêmes histoires avec l'ancien et le nouveau code en alternance dans une même séance, un processus par passage, les textes identiques (même SHA-1) : TinyStories-15M, 172 jetons et 124 mots, 3 passages chacun — 362, 347, 350 puis 387, 388, 387 jetons/s (médianes 350 -> 387, +10,6 %) et 262, 251, 253 puis 280, 281, 281 mots/s (253 -> 281, +11,1 %) ; TinyStories-FR-11M, 122 jetons et 92 mots à partir d'une invite en français, 2 passages chacun — 379, 363 puis 398, 406 jetons/s (371 -> 402, +8,4 %) et 288, 276 puis 302, 309 mots/s (282 -> 306, +8,3 %). Chronométré appel par appel sur le 15M : l'hôte entre deux appels 1,08 -> 0,74 ms (médianes 1,05 -> 0,73) ; l'appel sur la clé 1,64 -> 1,73 ms, peut-être parce que l'écriture du bloc suivant commence plus tôt et rencontre davantage de l'appel. Une histoire courte de 64 jetons sur le 15M : 431 jetons/s et 314 mots/s (ses positions sont petites). Un jeton du 15M fait donc maintenant 1,73 ms sur la clé et 0,74 sur l'hôte. L'ancien code avait mesuré 284 jetons/s le 4 décembre pour cette histoire et 334 pour la française : entre les deux séances la machine entière a bougé de 23 % et 11 %, plus que les 7 % vus avant. Pourquoi n'a pas été cherché (un autre travail tournait sur le processeur le 5).

En parallèle, 5 décembre 2026, sur le `main` fusionné : des passages entiers, 200 jetons au plus, la lecture de l'invite comprise, un processus par modèle. Jetons/s, et mots/s sur le même temps. TinyStories-15M à partir de « Once upon a time » : 8 prompts de 781 à 840 et de 591 à 636 (trois passages), 32 prompts 1 503 et 1 151 (un passage), 128 prompts de 1 910 à 1 980 et de 1 427 à 1 479 (six passages en deux séances ; de 2 061 à 2 168 jetons/s pas à pas, de 59 à 62 ms un pas). TinyStories-42M : un prompt 10 et 8 (100 ms un pas : ses 25 Mo de poids traversent USB à chaque pas), 32 prompts de 114 à 125 et de 85 à 93 (cinq passages, de 239 à 270 ms un pas). TinyStories-FR-11M à partir de « Il était une fois », médiane de deux passages : avec trois programmes par couche, 4 prompts 413 et 326, 8 prompts 785 et 607 ; avec un programme par couche, 555 et 436, 1 016 et 797 ; avec un programme par couche et la liste des jetons du point de contrôle, 732 et 556, 1 311 et 1 015 (5,7 ms un pas). Contre le 3 décembre, en mots/s : les 8 prompts du modèle français 493 -> 607 avec trois programmes par couche, 781 -> 1 015 avec un et ses jetons. Contre le 28 novembre, avec le benchmark de ce jour-là (`bench\llm_check.py`) rejoué tel quel le 5, en jetons/s : le 15M 303 -> 443 sur un prompt seul de 80 jetons et 831 -> 2 351 sur 128 prompts (154 -> 54 ms un pas) ; le 42M 8,5 -> 10,2 sur un prompt seul et 135 -> 152 sur 32 (237 -> 211 ms un pas). Un pas du 42M à 32 prompts grandit avec la position : 182 ms sur ses 35 premiers (103 sur la clé en 187 programmes, 79 sur l'hôte dans les noyaux de tinygrad ; 2 Mo envoyés : ses poids restent sur la puce), de 260 à 310 en moyenne sur un passage entier. OpenBLAS à 32 fils au lieu de 8 a été essayé en alternance : les 32 prompts du 42M à 118 ou 125 jetons/s dans les deux cas, les 128 prompts du 15M 2 % plus vite avec 32, ses 8 prompts pareil.

La séance qui devait mesurer cela a laissé la clé sans réponse (3 h 33) : une histoire se termine avec le premier bloc d'instructions du programme suivant déjà sur la clé, et le benchmark qui a suivi, dans le même processus, a mis ses propres mots derrière lui. `coral.runtime.flush` termine maintenant un programme commencé avant tout autre mot sur la clé. Le même script, inchangé, a alors tourné d'un bout à l'autre, et après chaque histoire de ces séances la clé avait un programme commencé.

Un cache sur le chemin. La page garde ses programmes dans un fichier sous une clé qui ne dépendait pas du code : la clé prend maintenant les sources du générateur et le softmax qu'on lui donne (deux softmax comparés à travers un seul cache ont tourné les mêmes programmes).

Ce que coûte un appel, 5 décembre 2026, le soir. Le programme du modèle entier appelé hors de toute histoire, les mêmes entrées à chaque appel, 27 positions de 1 à 256 et six façons (le bloc envoyé en avance comme dans une histoire, envoyé en avance et appelé aussitôt, rien en avance, et après 1, 5 ou 20 ms de repos), 10 appels chacune, deux fois (les médianes des deux passages s'accordent à 0,05 ms ; un script à moi, pas dans le dépôt). Comme le chemin d'une histoire fait l'appel, son premier bloc envoyé en avance et l'hôte ayant passé ailleurs ses 0,74 ms : 0,76 ms à 1 position, 0,84 à 8, 1,12 à 32, 1,51 à 64, 1,65 à 128, 1,86 à 172, 2,05 à 256. Dans l'appel, le bloc au repos depuis 1 ms : les trois entrées sont acceptées 0,21 à 0,26 ms après le début de l'appel, le deuxième bloc (49 à 103 Ko) 0,22 à 0,25 ms plus tard à 1 position et 1,13 à 1,15 à 256 ; la première sortie arrive 0,03 à 0,04 ms après lui à 1 position (la puce avait exécuté tout ce qu'elle avait et attendait ses instructions), 0,09 à 0,10 à 32, 0,16 à 64, et tout est fini 0,30 ms après lui à 1 position et 0,67 à 256 : la puce suit le flot d'instructions aux petites positions, elle est la limite au-delà. Dans une histoire l'appel n'a jamais attendu le bloc envoyé en avance (son écriture dure de 0,72 à 0,79 ms depuis son départ, et commence 0,74 ms avant l'appel). Le même appel sans son bloc en avance prend 1,35 ms à 1 position et 2,68 à 256 ; après 20 ms de repos 0,90 et 2,22 (la clé s'endort, comme le 4). Le contrôle de cette séance, la puce contre le modèle bit sur 64 appels : 61 identiques ; les trois autres diffèrent comme le dit la table des contrôles de `docs\llm.md`, d'un arrondi du softmax (à 5 positions les k' | v de la cinquième couche d'abord, 47 octets, puis 371 dans la sixième ; à 14, x_out seul, 77 octets).

Le prix d'un transfert, 5 décembre 2026. Des programmes minimaux faits des blocs mêmes du modèle, une entrée en disposition 1-D et des sorties de la tuile 0, chronométrés appel après appel : une entrée et une sortie de 288 octets 0,097 ms ; un deuxième transfert de sortie 0,147, un quatrième 0,225, les sept du modèle (x_out de 288 octets, puis 6 de 576) 0,411 ; une seule sortie de 5 504 octets, les mêmes octets que ces sept, 0,183 ; une deuxième et une troisième entrée 0,243 au lieu de 0,109. Un transfert vaut de 40 à 50 µs quelle que soit sa taille, et ses octets presque rien.

La sortie d'un bloc, 5 décembre 2026. Le programme répond maintenant par un seul transfert : les q' | k' | v de toutes les couches (Q, 5 184 octets pour six couches) se trouvent juste avant x_out, la sortie DMA lit de là jusqu'à la fin de x_out (q' est mort après son attention, il part pour rien) et l'hôte coupe le bloc ; le programme a perdu 270 mots. Sur la clé : une couche à 1 à 16 positions identique au modèle bit, x_out et k' | v ; le modèle entier sur 96 positions, les programmes du `main` puis les neufs, identiques à l'octet à chaque position. L'appel hors histoire : 0,53 ms à 1 position contre 0,76 (une autre séance), 0,63 contre 0,84 à 8, 1,30 contre 1,51 à 64, 1,84 contre 2,05 à 256 : de 0,21 à 0,23 ms de moins à chaque position, la sortie arrivant avec la fin. Les histoires, les deux codes en alternance dans une même séance, un processus par passage, les mêmes textes. TinyStories-15M à partir de « Once upon a time » (172 jetons, 124 mots), quatre passages chacun en deux séances : 387, 389, 373 et 372 jetons/s contre 403, 416, 399 et 410, 280, 282, 270 et 269 mots/s contre 292, 301, 289 et 297, médianes 380 -> 407 jetons/s et 275 -> 295 mots/s ; l'appel 1,72 à 1,75 ms -> 1,55 à 1,58, son premier 0,89 à 1,17 -> 0,71 à 0,79, ses 32 derniers jetons 2,01 à 2,06 -> 1,86 à 1,90 ; l'hôte inchangé (0,71 à 0,84 ms entre deux appels en ces séances). TinyStories-FR-11M (122 jetons, 92 mots), trois passages chacun dans une même séance, l'ordre changé une paire sur deux : 383, 397 et 399 jetons/s contre 426, 437 et 441, 291, 301 et 303 mots/s contre 324, 332 et 335, médianes 397 -> 437 jetons/s et 301 -> 332 mots/s (une histoire plus courte : ses positions sont plus petites, et les 0,19 ms retirées à l'appel pèsent davantage) ; l'appel 1,75 à 1,80 ms -> 1,58 à 1,60. Une première comparaison qui alternait l'ancien et le nouveau programme appel par appel était fausse : les tampons de travail d'un programme écrasaient les lignes K et V de l'autre, qui ne sont pas aux mêmes adresses ; deux passes se comparent.


Les entrées en un seul paquet, 5 décembre 2026, dans la nuit. Chaque entrée d'un programme partait dans son propre paquet, avec son en-tête de 8 octets. Le pilote de Google (`libedgetpu`, `driver\usb\usb_driver.cc`, `GetCredits`) demande à la puce ses crédits avant chaque transfert, trois compteurs de 21 bits en unités de 8 octets : instructions, entrées, paramètres. Le chemin des entrées est un anneau d'octets, non un paquet par instruction. `coral.runtime._async_plan` envoie maintenant en un seul paquet les entrées dont les indices se suivent à décalages contigus ; un trou dans le tampon de l'hôte, une instruction, une sortie ou deux tenseurs d'entrée les séparent (les modèles compilés de Google n'ont qu'une entrée chacun : leurs plans ne changent pas). Sur la clé, du plus petit programme au plus large : deux, puis trois entrées de 288 octets relues de la tuile 0, identiques avec un paquet ou un par entrée (trois entrées et une sortie de 576 octets : 0,221 -> 0,128 ms) ; le modèle entier sur 96 positions, les mêmes octets en sortie, les entrées acceptées 0,04 à 0,10 ms plus tôt et l'appel 0,07 à 0,11 ms plus court à chaque position essayée (ce passage-là avait ouvert la clé à son horloge par défaut `high` au lieu de `max` : ses appels sont plus lents que les autres du jour, les deux codes pareil) ; puis les programmes aux entrées les plus larges, une couche, le bloc d'attention et l'attention composée à 64 positions (37 Ko en un paquet), et le modèle entier sans sa mémoire gardée sur la puce à 8, 64 et 256 positions (28 Ko, 222 Ko et 885 Ko sur treize entrées) : identiques à leurs modèles bit, 100 % des octets. Les histoires, les deux codes en alternance dans une même séance, les mêmes textes : TinyStories-15M 408 et 407 jetons/s contre 427 et 439, 295 et 295 mots/s contre 309 et 318, l'appel 1,58 ms -> 1,50 et 1,51, son premier 0,73 et 0,76 -> 0,65 ; TinyStories-FR-11M 436, 446 et 444 jetons/s contre 459, 452 et 454, 331, 339 et 338 mots/s contre 350, 343 et 345, l'appel 1,60 à 1,63 ms -> 1,55. Cette séance a tourné sur une machine au repos (l'hôte de 0,50 à 0,56 ms entre deux appels pour le modèle français, de 0,66 à 0,77 pour le 15M) : ses vitesses absolues sont les plus hautes vues, et ne se comparent qu'en elle. Avec la méthode de la carte du modèle sur le même code (des générations entières, température 0,8, quatre débuts, 160 jetons nouveaux au plus, médiane de trois passages) : TinyStories-FR-11M un prompt 445 jetons/s et 360 mots/s, 4 prompts 432 et 341, 8 prompts 820 et 643 avec trois programmes par couche, 1 100 et 854 avec un programme par couche, 1 376 et 1 080 avec un et sa liste de jetons. Ce qui reste de ce côté : le travail propre de la puce aux grandes positions, et les 0,15 ms d'avant l'acceptation des entrées.

Le bloc envoyé en avance sans fil d'exécution, 6 décembre 2026. D'abord où allait le temps d'un jeton, jeton par jeton, chaque étape datée (des scripts à moi, pas dans le dépôt). L'appel finit ; 0,19 ms plus tard le fil qui écrit le premier bloc du programme suivant commence (0,11 pour le réveiller, 0,08 avant son premier mot), son écriture dure 0,69 ms, et l'appel suivant attend 0,21 ms par jeton sa fin (170 des 172 jetons du 15M). La requête est maintenant soumise par l'appelant et va toute seule (`coral.usbwin.AsyncBatch` scindé en `begin()` et `end()` : `run()` est les deux), l'appel qui suit l'attend. Daté de nouveau : la soumission part de 0,10 à 0,12 ms après l'appel, et 0,08 de ces ms sont deux caches ratés à chaque jeton (un programme par position, chacun servi une fois par histoire : son plan 0,01 ms, ses 311 Ko d'instructions emballés de nouveau 0,07) ; `coral.runtime.prepare` les fait une fois au chargement, avec le rope de chaque position. Les histoires, les deux codes en alternance dans une même séance, un processus par passage, les mêmes textes. Sans le fil : TinyStories-15M 424 et 432 jetons/s contre 446 et 447 (307 et 313 mots/s contre 323 et 324), TinyStories-FR-11M 439, 446 et 458 contre 478, 481 et 483 (333, 339 et 348 mots/s contre 364, 365 et 367). Puis `prepare` contre lui : le 15M 442, 447 et 456 contre 471, 475 et 441 (320, 324 et 330 mots/s contre 341, 344 et 319), le modèle français 480, 483 et 481 contre 500, 502 et 505 (365, 367 et 366 mots/s contre 380, 381 et 384). Le tout contre `main`, trois passages chacun, l'ordre changé une paire sur deux : le 15M 426, 392 et 427 jetons/s contre 476, 482 et 478 (308, 284 et 309 mots/s contre 345, 349 et 346), médianes 426 -> 478 et 308 -> 346 ; le modèle français 446, 436 et 454 contre 499, 504 et 507 (339, 331 et 345 mots/s contre 379, 383 et 385), médianes 446 -> 504 et 339 -> 383. L'hôte daté ligne par ligne sur le code neuf : 0,62 ms entre deux appels pour le 15M (son classifieur 0,41, la soumission du bloc 0,08, tout le reste 0,13), 0,29 pour le modèle français (0,13, 0,07, 0,09). Deux idées essayées et laissées. Un premier bloc plus petit : les programmes régénérés avec au plus 15 872, 14 336, 12 288 et 8 192 mots au lieu de 16 384 (trois blocs à 8 192), les mêmes octets en sortie et les mêmes histoires ; l'appel attend moins le bloc (le modèle français 0,35 -> 0,05 ms par jeton) mais dure autant, la puce allant plus vite que le lien et attendant tout ce qui n'est pas déjà sur elle : 478 -> 487, 482, 475 et 481 jetons/s pour le modèle français, 455 -> 423, 419, 419 et 394 pour le 15M. Le ramasse-miettes de Python, arrêté : 0,002 ms par jeton sur une histoire (quatre passages de sa première génération en 172 jetons, 0,4 ms en tout) ; les 0,13 ms qu'il semblait coûter venaient du datage lui-même. Ce qui reste : le travail propre de la puce aux grandes positions (un appel de 1,45 ms en moyenne avec son attente, 1,8 sur les 32 derniers jetons), les 0,69 ms de l'écriture du premier bloc sur le lien, que l'hôte attend maintenant 0,17 ms par jeton sur le 15M et 0,42 sur le modèle français, et le flot d'instructions lui-même : 19 424 mots à 64 positions, 311 Ko, 0,81 ms sur le lien.

Les transferts de l'appel derrière le bloc envoyé en avance, 6 décembre 2026, l'après-midi. Jusque-là un appel attendait le bloc envoyé en avance avant de soumettre quoi que ce soit ; puis l'hôte devait se réveiller, construire l'appel et soumettre ses transferts, et les entrées étaient acceptées 0,12 ms après la fin du bloc. Sur un tuyau, premier entré premier sorti : l'appel soumet maintenant ses propres transferts derrière le bloc sans l'attendre, puis attend le bloc, puis son propre lot (`coral.runtime._take` et `_executer` ; un lot que plus personne n'attend est abandonné, ses requêtes annulées, `coral.usbwin.AsyncBatch.abandon`). Du plus petit programme au plus large, dans une même séance : le bloc d'attention en un seul bloc d'instructions (16, 18 et 28 Ko à 1, 64 et 256 positions), envoyé en avance et appelé aussitôt, cinq appels chacun : la sortie de l'appel sans rien en avance chaque fois, le bloc encore en route à chaque appel (attendu 0,05 à 0,09 ms avant, 0,02 à 0,04 maintenant), l'appel de 0,158 -> 0,110 ms à 1 position, de 0,327 -> 0,302 à 64, de 0,742 -> 0,672 à 256 ; un autre programme commencé, puis l'appel demandé : celui-là achevé sur des zéros, la sortie demandée la même. Le modèle entier sur 96 positions, `main` puis le code neuf : les mêmes octets à chaque position, pour les deux modèles. Les histoires, les deux codes en alternance dans une même séance, un processus par passage, les mêmes textes : TinyStories-15M 478, 476 et 478 jetons/s contre 489, 490 et 492 (346, 345 et 346 mots/s contre 354, 355 et 356), médianes 478 -> 490 et 346 -> 355 ; TinyStories-FR-11M 509, 498 et 504 contre 524, 527 et 525 (387, 378 et 383 mots/s contre 398, 400 et 399), médianes 504 -> 525 et 383 -> 399. L'appel de 1,43 à 1,44 -> 1,35 à 1,39 ms pour le 15M, de 1,60 à 1,61 -> 1,50 à 1,54 pour le modèle français. Daté sur le code neuf : l'attente du bloc, comptée depuis la soumission du lot de l'appel, 0,06 à 0,09 ms par jeton pour le 15M (0,14 à 0,15 avant) et 0,33 à 0,38 pour le modèle français (0,42 à 0,43) ; au 10e jeton d'une histoire du 15M le bloc finit 0,20 ms après le début de l'appel, les entrées sont acceptées 0,03 ms plus tard, le second bloc 0,35 ms après elles, les sorties lues à 0,72. Avec la méthode de la carte du modèle sur le même code (des générations entières, température 0,8, quatre débuts, 160 jetons nouveaux au plus, les médianes de trois passages ; `main` mesuré de la même façon le matin) :

| TinyStories-FR-11M, jetons/s et mots/s | `main` le matin | le code neuf |
|---|---|---|
| Un prompt | 460 et 372 | 466 et 377 |
| Un prompt, un programme par couche (`-layers`) | 458 et 351 | 468 et 347 |
| 4 prompts, trois programmes par couche | 406 et 320 | 416 et 328 |
| 8 prompts, trois programmes par couche | 800 et 627 | 802 et 629 |
| 4 prompts, un programme par couche | 567 et 457 | 573 et 461 |
| 8 prompts, un programme par couche | 1 075 et 834 | 1 080 et 842 |
| 4 prompts, un programme par couche et sa liste de jetons | 678 et 538 | 709 et 562 |
| 8 prompts, un programme par couche et sa liste de jetons | 1 306 et 1 053 | 1 354 et 1 066 |

Un prompt gagne ici 1 à 2 % là où les histoires gagnent 2,5 et 4 % : les générations de la carte sont plus courtes et échantillonnées, et l'hôte, ayant plus à faire entre deux appels, trouve plus souvent le bloc déjà écrit (non mesuré). Un contrôle en chemin : dans un même processus, une histoire A de 172 jetons, une autre B de 160, puis A et B de nouveau, puis A une fois encore : le même texte chaque fois, pour les deux modèles et les deux codes ; les lignes qu'une histoire laisse dans les K et V gardés n'atteignent pas la suivante. Un piège, rencontré d'abord : le bloc d'attention généré dans un processus où un modèle a été chargé sur la puce vient dans la disposition des K et V gardés (`coral.codegen.attention.keep_kv`, réglé pour tout le processus au chargement), et sous 256 positions cette composition n'avait jamais tourné sur la puce dans cette disposition : sa sortie n'y est pas celle de son modèle bit et change selon ce qui a tourné avant (les scores et les probabilités exacts, l'étape p.V lisant une mémoire que le programme n'écrit pas). À 256 positions les deux dispositions donnent le même programme. Ce qui reste : le travail propre de la puce aux grandes positions, et le flot d'instructions, 311 Ko que le lien porte 0,81 ms à chaque appel, et que l'hôte n'attend plus que 0,06 à 0,38 ms par jeton.
Les barrières écrites deux fois, 6 et 7 décembre 2026. Sur les 1,394 barrières d'un appel, 404 répètent celle d'avant, de la même sorte, et 137 sont la même barrière avec les mêmes arguments, rien entre les deux : la seconde n'attend rien de plus. La composition du modèle les omet (`Emitter.dedup_fences`, posé par `layer.gen_model` seul : la règle est fausse pour les pièces de Google, qui écrivent deux fois de suite la même barrière dans des séquences reproduites mot pour mot) : 19,424 mots deviennent 19,287 à 64 positions, 22,484 deviennent 22,353 à 256. Sur la clé, les sorties du modèle entier sont les mêmes sur 96 positions (les deux modèles) et les histoires ont les mêmes textes. Trois paires d'histoires par modèle, en alternance, un processus par passe :

| 172 et 122 jetons | `main` | les 137 barrières en moins |
|---|---|---|
| TinyStories-15M, jetons/s | 489, 488, 486 | 484, 486, 490 |
| les mêmes, mots/s | 354, 353, 352 | 350, 353, 355 |
| TinyStories-FR-11M, jetons/s | 526, 531, 529 | 535, 531, 529 |
| les mêmes, mots/s | 399, 404, 402 | 407, 403, 402 |

Pas de gain : les médianes sont à 0,4 % l'une de l'autre, et une barrière qui n'a rien à vider coûte 13 ns de plus qu'un NOP (le tableau ci-dessus), donc 137 valent 2 µs. La branche a été abandonnée. La variante qui devait les prix dans l'autre sens, chaque barrière écrite deux fois, a laissé la clé sans réponse à son premier appel : elle changeait un programme sans passer par le plus petit programme, ce qu'aucune variante ne saute.

La règle du lien, 7 décembre 2026. Un jeton ne peut pas recevoir son programme pendant que la puce travaille au jeton d'avant, et la raison est écrite dans le pilote de Google (`libedgetpu`, `driver\usb\usb_driver.cc`, `ProcessIo`) : en mode mono-point, « Prevent any queuing of bulk-out after bulk-in », car « the bulk-out could hog the internal data path and prevent bulk-in from completion », et « Due to hardware limitation, bulk-out could delay completion of bulk-in till deadlock occurs ». C'est ce qu'était le blocage du 4 décembre (le morceau suivant envoyé depuis l'appel, derrière les mots de l'appel). L'autre firmware de Google pour la clé (`apex_latest_multi_ep.bin`, `usb_operating_mode` 0 : un point par flux, instructions, entrées et paramètres) n'a pas cette règle (« In multiple ep mode, the internal data path cannot be occupied for long time, and hence it's safe to queue any request ») et il a été mené de bout en bout (une branche gardée comme trace, la demande d'ajout n° 21) : le mode ne peut pas être déduit, les deux firmwares déclarant les mêmes descripteurs, c'est l'appelant qui le dit ; le programme entier de l'appel suivant était mis en file derrière le lot de l'appel en cours. C'est exact : 12 plus petits programmes sans différence, les sorties du modèle entier sur 96 positions identiques à `main` pour les deux modèles, les histoires aux mêmes textes. Cela ne gagne rien :

| Un prompt, jetons/s et mots/s | `main` | multi-points, rien en file | le programme suivant en file derrière le lot de l'appel |
|---|---|---|---|
| TinyStories-FR-11M | 529 et 402 | 458 à 464 et 348 à 352 | 514 et 391 |
| TinyStories-15M | 492 et 356 | 414 à 435 et 300 à 315 | 457 à 478 et 331 à 346 |

Trois histoires par colonne et par modèle quand une fourchette est donnée. `main`, avant et après la partie multi-points des séances, donne 524 à 529 et 398 à 402 sur FR-11M, 483 à 494 et 350 à 357 sur le 15M. En file après l'attente des mots de l'appel lui-même : 509 à 511 et 387 à 388 sur FR-11M, 474 à 479 et 343 à 347 sur le 15M. En file par morceaux de 32 Ko : 457 à 467 et 347 à 354, 420 à 437 et 304 à 316.

Ce qu'est un jeton, requête par requête, 7 décembre 2026. Chaque requête USB d'une histoire datée à sa soumission et à sa fin (un fil endormi sur l'événement de la requête ; des scripts de moi, hors dépôt), 141 et 195 jetons, du quatrième à l'avant-dernier :

| Sur `main`, le firmware mono-point | TinyStories-FR-11M | TinyStories-15M |
|---|---|---|
| L'hôte, d'un appel à l'autre (moyenne) | 0,34 ms | 0,61 ms |
| L'appel (moyenne) | 1,49 ms | 1,39 ms |
| L'appel attend la fin de l'écriture de son premier morceau (médiane ; il part quand l'appel d'avant finit) | 0,59 ms | 0,17 ms |
| De la fin de cette écriture aux sorties lues (médiane) | 1,05 ms | 1,38 ms |
| De la fin de l'écriture du second morceau aux sorties (médiane) | 0,10 ms | 0,01 ms |

Un jeton : 1,83 et 2,00 ms. Le premier morceau fait 16,384 mots au plus (259,976 à 262,152 octets : il grandit avec la position), le second 38 à 99 Ko, et le lien les porte à 300 à 350 Mo/s. L'écriture du second morceau dure aussi longtemps que le cœur met à consommer le programme : la clé ne prend ses mots qu'à mesure que sa file d'instructions se vide. Les entrées sont acceptées quand l'écriture du premier morceau finit. Le travail de la puce après ses entrées grandit d'environ 10 µs par position : 0,22 ms au 10e rang d'une histoire, 0,84 au 60e, 1,13 au 120e sur FR-11M. Sur le firmware multi-points le lien est plus lent (environ 240 Mo/s), les entrées attendent le transfert d'instructions en cours, et le premier morceau du programme suivant, parti 1,8 ms avant l'appel qui le demande, n'est pris qu'une fois le programme en cours consommé : l'appel l'attend encore 0,8 ms. Le premier morceau ne peut pas entrer dans la puce pendant qu'elle travaille, sur aucun des deux firmwares ; ce qui reste sur le chemin d'une histoire est le travail propre de la puce aux grandes positions.
