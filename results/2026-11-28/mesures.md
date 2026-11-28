# Mesures du 28 novembre 2026

Clé Coral USB Accelerator, PC Ryzen AI, Windows 11 (build 26300), Python 3.12.10, tinygrad 0.14.0 (commit d2892164e), tinycoral 6079494 + portage Windows, clang 22.1.8.
« libusb » : DLL libusb 1.0.26 d'août, chemin habituel de tinycoral. « WinUSB » : `coral/usbwin.py`, sans libusb. Les sorties sont identiques d'un chemin à l'autre.

## Hors clé

| Test | Résultat |
|---|---|
| `test/test_isa.py` | PASS |
| `test/test_eltwise.py` | 0 cas (l'oracle, le compilateur de Google sous Docker, est absent) |
| `MOCKCORAL=1 test/test_select.py` | 14 tests sur 14 ; 159 exécutions CPU contre Coral identiques ; 136 programmes TPU, 43 noyaux clang ; 30,6 s |
| `setup.cmd` depuis rien | deux installations complètes dans un dossier vide ; tests de sélection 2/2 sur la seconde |

## Sur la clé

| Test | Résultat |
|---|---|
| `test/test_hw_fc.py` | 25 formes, écart nul ; 25 appels, 24 743 936 octets de poids, 5 réempaquacements, 0,4 s |
| `test/test_hw_programs.py` | 33 programmes, écart nul |
| `test/test_hw_select.py` | 10 formes, CPU == Coral |
| `test/test_hw_conv2d.py` | 32 appels, écart nul, 0,65 Mo de poids, 1,0 s |
| `test/test_hw_eltops.py` | softmax, L2, somme, moyenne exacts ; arrondi au pair confirmé sur cette puce |
| `test/test_hw_fused.py` | calibration 98,5 s sur le PC. Mp=1 : qkv 0,49 ms, wo 0,19, FFN 0,33 (écart 0). Mp=16 : 0,64 / 0,32 / 0,45, classifieur 43,3 ms (maximum d'accord avec le flottant sur 93,8 % des lignes). Mp=128 : 3,03 / 1,25 / 1,61, 53,5 ms (99,2 %). Mp=256 : 6,18 / 2,33 / 3,04, 62,7 ms (98,4 %). FFN : écart moyen 0,06 sur 255 |
| `test/test_mobilenet.py` | première inference 15,5 ms (4,4 Mo de poids), puis 3,54 ms ; top 5 identique à la référence CPU, écart maximal 0 |

## MobileNet v1 224 compilé par Google, 300 inférences, même entrée (`x_sha` b17db608d2f8), même sortie (`out_sha` c328d340d7d4)

| Pile | Fréquence | Minimum | Médiane |
|---|---|---|---|
| Google (Python 3.9, pycoral, pilote 2021), `bench/native_py39.py` | 250 MHz | 3,545 ms | 3,661 ms |
| tinycoral, libusb, `bench/ours.py high` | 250 MHz | 3,527 ms | 3,664 ms |
| tinycoral, libusb, `bench/ours.py max` | 500 MHz | 2,092 ms | 2,171 ms |
| tinycoral, WinUSB, `high` | 250 MHz | 3,489 ms | 3,615 ms |
| tinycoral, WinUSB, `max` | 500 MHz | 2,051 ms | 2,137 ms |

## TinyStories-15M

Décodage par lots, programmes fusionnés (`bench/llm_batch.py fused`), mots par seconde :

| Séquences | PC flottant, un cœur | Clé, libusb | Clé, WinUSB |
|---|---|---|---|
| 1 | 61,8 | 51,2 | 51,7 |
| 8 | 252,1 | 266,9 | 275,0 |
| 32 | 470,6 | 528,4 | 564,1 |
| 128 | 554,4 | 1 123,2 | 1 069,5 |
| 256 | 620,4 | 1 472,6 | 1 470,8 |

Chemin « une matrice par programme » (`examples/stories.py`, 128 mots, libusb) : 49,6 mots/s, 3 072 appels à la puce. Même modèle en flottant sur le PC : 70,5 mots/s.

Transformeur entier sur la puce (`examples/stories_chip.py`, 200 mots) : calibration 35,5 s ; 205 programmes générés en 5,3 s ; 407 Ko d'instructions par appel en moyenne ; 6,42 Mo de poids sur la puce.

| | libusb | WinUSB |
|---|---|---|
| Mots par seconde | 176,6 | 186,1 |
| Appel à la puce par mot (médiane) | 4,50 ms | 4,33 ms |
| Travail sur le PC par mot | 0,91 ms | 0,82 ms |

## Modèles compilés de août, sur la nouvelle pile

Clé redémarrée en fin d'après-midi (firmware envoyé par `boot_coral.py`, relu, port redémarré par `pnputil /restart-device` après acceptation de l'invite administrateur : mode application en 0,78 s). Au premier accès, le marqueur de blocage a déclenché la réinitialisation de la puce et le programme témoin : exact.

Les 16 modèles qui tiennent en un programme ont tourné, sans blocage, à 250 MHz (`catalog_250MHz.txt`) puis 500 MHz (`catalog_500MHz.txt`), 100 inférences chacun après 10 d'échauffement. L'ancienne pile a tourné sur les mêmes fichiers (`catalog_google_py39.txt`). La table des trois journaux est dans `comparaison_modeles.md`, les opérations de chaque modèle dans `operations_par_modele.txt`, la classification dans `classification_vos_modeles.txt`.

Sur les 8 modèles qui ne sont que leur programme de puce, les sorties sont identiques à l'octet près entre les deux piles (`bench/samesign.py` : par exemple MobileNet v2 224, 1 001 octets identiques, suivis de 7 octets de bourrage nuls côté nouveau runtime).

`bench/endurance.py`, MoveNet Thunder, médiane par tranche de 2 s : 250 MHz, 20 s, de 18,0 à 20,4 ms sans tendance ; 500 MHz, 30 s, de 13,9 à 16,5 ms sans tendance ; sorties identiques du premier au dernier appel aux deux fréquences. L'écart entre deux passes du banc vient donc de fluctuations à court terme, pas d'un échauffement.

Premier passage de l'après-midi, interrompu par le blocage (`catalog_250MHz.txt` a été réécrit) : `custom_compiled` 4,04 ms en médiane à 250 MHz ; `deeplab_cityscapes` : lecture jamais arrivée ; `deeplabv3_mnv2_pascal` : échec sur la clé déjà bloquée.

## Détection et classification (`coral_reborn.py`)

Le programme de puce rend ses sorties brutes ; `coral_reborn.py` les remet en ordre (rangement par tuiles, vérifié contre le modèle int8 sur processeur : encodages des boîtes à un pas de quantification près, scores à 8 × 10⁻⁵ en moyenne) puis décode en numpy. Arbitre : `TFLite_Detection_PostProcess` du runtime TFLite actuel (`ai-edge-litert`), sur le processeur, avec le modèle sans sa partie puce.

| Modèle | Images | Accord, détections de score ≥ 0,2 |
|---|---|---|
| SSD visages (Google) | face.jpg, grace_hopper.bmp, pets.jpg | même liste et même ordre sur les trois ; scores égaux ; boîtes à 0,002 au plus |
| SSD COCO (Google) | pets.jpg, cat_720p.jpg, bird.bmp, parrot.jpg, owl.jpg, grace_hopper.bmp | identiques sur quatre ; sur les deux autres, une détection tombe d'un côté du seuil de 0,2 ; scores égaux, boîtes à 0,018 au plus sur les détections communes |
| SSD COCO (copie d'août) | les cinq premières | identiques sur quatre, effet de seuil sur cat_720p.jpg ; 0,004 et 0,018 au plus |
| MobileDet (copie d'août, int8) | — | pas de modèle jumeau : non vérifié |

Temps à 500 MHz, inference et décodage : SSD COCO de 12,1 à 15,6 ms ; SSD visages de 6,9 à 8,5 ms ; MobileNet v2 en classification de 2,4 à 2,7 ms. Avec le chargement d'une photo : 16 à 21 ms.

L'ancienne pile (py39, pycoral, pilote 2021) sur `pets.jpg` avec le SSD COCO : première boîte 0,0748 / 0,2113 / 0,5789 / 0,4977. L'opération officielle du runtime actuel : 0,0399 / 0,2058 / 0,6934 / 0,5001. Ce projet, sur la clé : 0,040 / 0,206 / 0,693 / 0,500.

Images annotées dans `images\` (`bench\ssd_check.py modèle image... --max --draw`).

## Démarrage

Firmware `apex_latest_single_ep.bin` envoyé par `boot_coral.py` au chargeur : 10 783 octets en 44 blocs de 256, 0,03 s, relecture identique (trois fois dans la journée).
Sur un chargeur fraîchement rebranché, la première tentative s'est vue refuser un bloc (bloc refusé par le chargeur, état `dfuERROR`, code 15) ; la seconde, après remise au repos, a passé. `boot_coral.py` réessaie désormais trois fois.
`IOCTL_USB_HUB_CYCLE_PORT` (0x220444) sur le port 2 du hub `USB\ROOT_HUB30\5&234BEA25&0&0` : refusé, « périphérique ne fonctionne pas », en ouverture lecture+écriture, lecture seule, écriture seule, sans aucun accès.
`pnputil /restart-device` par l'invite administrateur (`boot_coral.py --cycle --elevated`, invite acceptée) : mode application 0,78 s plus tard.
