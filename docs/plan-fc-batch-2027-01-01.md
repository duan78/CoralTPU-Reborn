# Plan : forme FC batchée (B=2–8) — chantier codegen restant

Écrit le 2027-01-01. Le seul gros levier hors fine-tune qui reste, après
l'audit `docs/sans-finetune-2027-01-01.md` et les mesures B=64/B=128.

## Pourquoi

- Forme conv : `ConvGeom.hp = H // 4`, `wp = W // 4` sur le réseau de
  16 tuiles → Mp<16 impossible (`GRIDS` commence à 16). Batch B=2 mesuré
  pire que B=1 (203 contre 341 tok/s agrégés) car tout M>1 est paddé à 16.
- Forme FC (`coral/codegen/fc.py:gen_fc`, `FCProgram`) : strictement
  mono-position. Elle distribue les groupes de 64 sorties sur `T` tuiles
  (`FCGeom.T`), `x` est broadcast à toutes les tuiles.

## Headroom théorique (mesuré le 2027-01-01, FCGeom pur)

| Couche | N | K | Tuiles | Batch théorique |
|---|---|---|---|---|
| embed/ln out, attn out | 288 | 288 / 2304 | 5/16 | ×3 |
| ffn up | 768 | 288 | 12/16 | ×1 |
| ffn down | 2304 | 768 | 12/16 | ×1 |
| classifier | 32000 | 288 | 16/16 | ×1 |

Seules les couches étroites sous-utilisent les tuiles. Gain de bout en
bout réaliste pour B=2–3 : **10–20 %**, pas un changement d'échelle
(l'argmax/final projection et les couches larges dominent). À peser
contre le risque de régression.

## Ce qu'il faut construire

1. `gen_fc` batchée : `Place`/`ops_block` paramétrés par tuile — chaque
   tuile reçoit sa propre rangée `x_b` (pas de broadcast unique) et écrit
   sa sortie à un offset distinct. Première version : B positions sur des
   tuiles disjointes, chaque tuile = (position, groupes N) comme aujourd'hui.
2. `FCProgram` batché : `input_bytes` accepte `[B, K]`, `output_array`
   retourne `[B, N]` ; `ntiles` = T × B ≤ 16.
3. Câblage `fused.plan()` : pour M ∈ {2, 4, 8}, utiliser la forme FC
   batchée quand T × M ≤ 16, sinon retomber sur le conv paddé à 16.
   `run_block` : `bucket` ne force plus `max(M, 16)` pour ces M.

## Validation obligatoire avant le chip (non négociable)

Les tests d'acceptance codegen ont disparu du dépôt (plus de `test/`,
plus de simulateur hôte). Sans eux, ne rien envoyer sur la clé :

1. Restaurer un validateur hôte : soit réintégrer `tinycoral/test/test_codegen.py`
   (vérification octet-pour-octet contre `edgetpu_compiler`, ou simulateur),
   soit un test numpy minimal : générer le plus petit programme batché
   (ex. N=128, K=32, B=2) et le faire tourner sur le chip **seul**, comparer
   à la référence numpy, avant tout modèle complet.
2. `bench/paths_agree.py` : sortie du chemin batché bit-à-bit égale au
   chemin B=1 pour les mêmes prompts.
3. Mesure : B=2/4/8 avant/après dans le même script, processus frais.
4. Règle historique : programmes anciens et nouveaux jamais entrelacés
   appel par appel ; mesurer les stories avant de lancer le variant.

## Hors périmètre

- Grilles conv Mp<16 : impossible par construction (voir ci-dessus).
- Programmes multi-positions pour le prefill : même classe de chantier,
  headroom ~1,9 ms/position sur prompts longs uniquement.
- Overclock > 500 MHz, firmware plus récent : fermés (cf. audits).
