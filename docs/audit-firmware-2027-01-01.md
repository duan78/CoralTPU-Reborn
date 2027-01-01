# Audit firmware / logiciel — 2027-01-01

Sujets firmware et driver testables pour gagner en rapidité, vérifiés sur la
clé branchée (USB-C) et contre l'upstream Google. Complète
`docs/audit-perf-complet-2027-01-01.md` et `docs/LIMITES.md`.

## Résultats

### Firmware : à jour, rien de plus récent
- `coral/firmware/apex_latest_single_ep.bin` (SHA-256
  `3b07311b…`) est **identique octet pour octet** au fichier de
  `google-coral/libedgetpu` (branche master), inchangé depuis le commit
  « Release Frogfish » du 5 novembre 2020.
- `apex_latest_multi_ep.bin` existe upstream (11 818 octets) : firmware
  multi-points bulk-out. L'utiliser exigerait de réécrire le driver pour
  émettre sur plusieurs endpoints (`multi_bo_ep=1`, autre jeu de
  descripteurs) — le travail de la branche `multi-ep`, supprimée comme
  dépassée. Verdict : non prioritaire. Les transferts solo sont petits
  (entrée classify 150 Ko, LLM 864 octets/étape) ; le multi-EP ne sert que
  pour les gros OUT parallèles, pas pour la latence unitaire.

### USB : au plafond du port
- Clé sur Bus 009, **5 000 M** (USB 3.1 Gen 1), driver `edgetpu` rapporte
  `usb speed 4` (superspeed) : `outfeed_chunk_length` est déjà à 1 Ko
  (256 octets en USB 2.0). Un port Gen 2 (10 Gb/s) ne changerait rien si la
  puce plafonne à 5 Gb/s — non vérifiable sans hub Gen 2, et libedgetpu
  fixe la même valeur pour tout `spd >= 4`.

### DFU / boot : correct
- `ensure_firmware()` : no-op en 0,01 s quand le firmware est déjà chargé
  (mode applicatif 18d1:9302). `dfu_load()` direct échoue proprement
  (« device 1a6e:089a not found ») quand la clé n'est pas en mode DFU —
  comportement attendu, pas un bug.
- La règle udev + `coral-boot.service` sont dans le repo ; sur la machine de
  dev, `sudo` est indisponible, donc la règle 0666 n'est pas appliquée
  localement (limite machine, pas repo).

### Chunking des gros transferts : non testable ici
- `OUT_CHUNK = 1 Mo` et `ASYNC_OUT_MAX = 12 Mo` (`coral/runtime.py`) ne
  mordent que sur les entrées > 1 Mo (640×640×3) ou les segments OUT
  > 12 Mo. Les 4 modèles vision connus/récupérables font au maximum
  270 Ko d'entrée (SSD 300×300) et des sorties < 1 Ko. Inception v3/v4
  n'est pas dans le manifeste `coral/model_files.py` : impossible de
  valider un réglage sans source de modèle fiable. Ne pas toucher à ces
  constantes à l'aveugle (l'historique montre des ENOMEM réels).

### Thermique
- Aucun registre de température exposé dans `coral/regs.py` ; l'interrupt
  thermal shutdown est activé au démarrage (`device.py`). Pas de mesure
  thermique possible depuis le driver actuel — point aveugle documenté.
  À 500 MHz en continu, surveiller par le comportement (pas de throttling
  observé sur les benchs de 120 s, cf. README).

### 4e modèle vision testé
- Détecteur de visages SSD 320×320 : **4,70 ms** (médiane, 20 itérations,
  clock max), 0 détection sur `bird.jpg` (attendu). Le README annonçait
  5,3 ms : chiffre à jour par ce benchmark.

## Verdict

Aucun levier firmware/logiciel testable ne promet un gain mesurable sur les
chemins actuels : firmware au plus récent, USB au plafond du port, DFU
correct, clock au plafond du diviseur, chunking sans modèle pour le
valider. Les seuls travaux restants sont structurels : multi-EP (réécriture
driver, gain incertain sur le solo) et un registre thermique (observabilité,
pas de perf). Le prochain gain réel reste côté modèles/chemins
(`FusedLayers`, cf. audit P1), pas côté firmware.
