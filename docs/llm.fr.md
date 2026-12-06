[English](llm.md) | **Français**

# Un modèle de langage sur la clé Coral

La clé fait tourner de très petits modèles de langage, en Python 3.12 sous Windows, sans rien de la pile Google. Le plus utile est **TinyStories-15M** : il écrit des histoires d'enfants en anglais, à 300 mots par seconde quand ses 6 Mo de poids tiennent sur la puce. Il y a un chat dans le terminal, une bibliothèque, et un serveur d'API au format OpenAI.

| Ce que ce n'est pas | Pourquoi |
|---|---|
| Un assistant qui répond aux questions | ces modèles (llama2.c, TinyStories) *prolongent* un texte, ils n'ont jamais été entraînés à converser |
| Un modèle en français, ou dans une autre langue | leurs données sont des histoires d'enfants en anglais — jusqu'à ce qu'on en entraîne un sur son propre corpus (voir plus bas) |
| Une longue mémoire | 256 mots de contexte pour le 15M, 512 pour le 260K, 1 024 pour le 42M |
| Un modèle plus gros que 42M | ce qui tient sur la puce va vite ; au-delà, les poids passent par le câble à chaque pas |

## Ce que la clé fait, en chiffres

Mesuré le 28 novembre 2026 sur cette clé et ce PC, à 500 MHz. Jetons par seconde (les journaux de ce jour-là le disent : cette table a dit des mots par seconde jusqu'au 5 décembre 2026) : seul, puis plusieurs histoires générées en parallèle.

| Modèle | Poids des couches | Comment il tourne | Seul | En parallèle | Contexte |
|---|---|---|---|---|---|
| TinyStories-260K | 0,23 Mo | une matrice par programme | 76 | 3 850 (128) | 512 |
| **TinyStories-15M** | 5,97 Mo | **tout le transformeur sur la puce** ; blocs fusionnés pour les lots | **300** (80 jetons), 186 (200 jetons) | de 770 à 885 (128), 1 470 (256) | 256 |
| TinyStories-42M | 25,3 Mo | une matrice par programme, ses poids gardés sur la puce depuis le 2 décembre (ils traversaient USB à chaque pas le 28) | 8,5 | 135 (32) | 1 024 |

- **Qualité du 15M sur la puce** : sur 2 890 mots de 16 histoires, perplexité 2,22, contre 1,94 pour le modèle en flottant ; il choisit le même mot que le flottant dans 85 % des cas.
- **Contre le processeur** : le 15M en flottant sur un cœur de ce PC fait 62 jetons/s seul et 620 pour 256 textes. La clé ne le bat qu'à partir de 8 textes en parallèle, sauf avec le transformeur entier sur la puce (300 jetons/s seul, soit 5 fois le processeur).
- **La chaleur ne ralentit rien** : 150 s d'histoires en continu à 500 MHz, de 192 à 196 jetons/s par tranche de 20 s, du premier au dernier mot.

Depuis cette table, les 5 et 6 décembre 2026 sur la même clé et le même PC, dans les deux unités : le 15M avec le transformeur entier sur la puce, un prompt seul, 490 jetons/s et 355 mots/s sur une histoire de 172 jetons (7,9 fois le processeur seul, le 6) ; ses 128 prompts en parallèle de 1 910 à 1 980 jetons/s et de 1 427 à 1 479 mots/s (le processeur : 554 jetons/s pour 128 textes, 620 pour 256) ; le 42M 10 jetons/s et 8 mots/s seul, de 114 à 125 et de 85 à 93 pour 32 prompts. Le modèle français, TinyStories-FR-11M : 525 jetons/s et 399 mots/s sur la puce (sur 122 jetons, le 6) ; 8 prompts en parallèle 1 311 et 1 015 avec un programme par couche et la liste de ses jetons, 1 354 et 1 066 par la méthode de la carte du modèle le 6 ([docs\results.fr.md](results.fr.md)). Les 300 jetons/s seuls de la table ci-dessus, c'était sur une histoire de 80 jetons, dont les positions sont petites ; les mêmes 80 jetons donnent 443 le 5, et le benchmark de ce jour-là (`bench\llm_check.py`) 2 351 jetons/s contre 831 sur 128 prompts.

## Mise en route

```
setup.cmd                                      installe tout et récupère TinyStories-15M avec son vocabulaire
.venv\Scripts\python boot_coral.py --elevated   démarre la clé (voir le README)
```

La première utilisation prépare des choses sur le processeur, une fois, gardées dans `tinycoral\models`. La première histoire demande une minute et demie (89 à 91 s : la calibration de la puce, 34 s, et ses 256 programmes, de 48 à 49 s) ; le premier lot d'histoires, 86 à 87 s de plus (la calibration des blocs fusionnés). Ensuite le modèle est prêt en 7 s. Chronométré deux fois, fichiers de calibration mis de côté à chaque fois (`results\2026-11-28\llm\premier_usage.txt`).

Les deux autres modèles, facultatifs : `.venv\Scripts\python get_models.py --all` (1 Mo et 167 Mo à télécharger). Depuis le 5 décembre 2026, un modèle que le paquet connaît se rapporte aussi à la première demande, par son nom (`TinyLM("tinystories42m")`), sa taille et son SHA-256 contrôlés — de même après `pip install .` seul, sans `setup.cmd` (README, « Démarrage rapide »).

Après un rebranchement, la clé revient dans son chargeur de démarrage et redemande `boot_coral.py --elevated`, avec son invite administrateur. `tools\install_boot_task.cmd` installe deux tâches planifiées qui le font toutes seules, sans invite : à chaque ouverture de session, et une fois par minute (l'installation demande une fois l'accord de l'administrateur ; ce qui a été lancé est dans `boot_task.log`). Pourquoi une fois par minute : brancher la clé n'écrit rien dans les journaux de Windows (celui de Configuration de Kernel-PnP ne retient que l'installation d'un appareil, celui de Device Management que son retrait), donc aucun événement ne peut rien déclencher ; une première version sur déclencheur d'événement, installée le 29 novembre 2026, n'a jamais tourné sur deux rebranchements. La tâche par minute demande d'abord à `tools\coral_waiting.py` si une clé Coral attend dans son chargeur (un cinquième de seconde, en silence, rien écrit quand il n'y en a pas) et ne lance l'outil de démarrage que dans ce cas. Vu le 29 novembre 2026 : le Planificateur de tâches lance l'outil avec les privilèges les plus élevés et sans invite (la clé est revenue en mode application en 0,73 s quand la tâche a été lancée à la main) ; le déclenchement par minute après un vrai rebranchement reste à voir.

## S'en servir

**Dans le terminal.** On tape le début d'une histoire, le modèle écrit la suite mot par mot :

```
.venv\Scripts\python examples\chat.py "Once upon a time, there was a dragon"
.venv\Scripts\python examples\chat.py
```

```
> Once upon a time, there was a tiny boat.
 The boat was very small, but it wanted to go on an adventure. So, it sailed to a faraway land. The boat was very big and had lots of people on it. The boat sailed for a long time and then it stopped. It was very quiet in
  [30 tokens in 0.20 s: 299 tok/s, auto path, cut by the token limit]
> +                      va plus loin dans la même histoire
> /t 0.8                 température : 0 donne toujours la même histoire, 0.8 varie
> /s 120                 le nombre de jetons maximum
```

Un `\n` dans la ligne fait un saut de ligne : un début qui tient sur plusieurs lignes.

**Derrière une API.** Le serveur parle le format d'OpenAI : tout ce qui sait s'adresser à un serveur OpenAI peut utiliser la clé, en lui donnant l'adresse `http://127.0.0.1:8462/v1`.

```
.venv\Scripts\python examples\llm_server.py --warm 4,16,64
curl http://127.0.0.1:8462/v1/completions -H "Content-Type: application/json" -d "{\"prompt\": \"Once upon a time\", \"max_tokens\": 60}"
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8462/v1", api_key="none")
r = client.completions.create(model="tinystories-15m-edge-tpu", prompt="Once upon a time", max_tokens=60)
print(r.choices[0].text)
```

- Les routes : `/v1/completions`, `/v1/chat/completions` (le contenu des messages devient le texte à prolonger), `/v1/models`, `/health`.
- `"stream": true` répond au fil de l'eau, comme OpenAI. Plusieurs prompts dans une requête sont générés ensemble.
- `"seed"` fixe le tirage. `"temperature": 0` donne toujours la même histoire.
- Une génération à la fois : les autres requêtes attendent. La première requête d'une taille de lot jamais vue compile ses noyaux (une quinzaine de secondes) : `--warm` le fait au démarrage.

**Dans un navigateur.** Une page pour taper un début et voir le texte arriver, avec les réglages et jusqu'à 64 variantes du même début générées ensemble :

```
.venv\Scripts\python examples\web.py --model mon-modele\model.bin --presets sujets.json
```

Puis ouvrir http://127.0.0.1:8463. `--presets` prend une liste JSON de `{"name", "prompt"}` : chacun devient un bouton qui remplit la zone de texte, un `|` dans le texte marquant l'endroit du curseur.

Sous Windows, la page suit la clé. À chaque `/health` le serveur demande à Windows si une clé Coral est là (aucun périphérique n'est ouvert) : débranchée, la page le dit et `/generate` répond 503 ; rebranchée, la clé attend dans son chargeur que les tâches de démarrage la lancent (une minute au plus, `tools\install_boot_task.cmd`), puis le serveur repart sur elle : ses descripteurs sont morts avec le débranchement et un nouveau modèle heurterait le verrou de l'ancien, donc tout le programme recommence, comme il a été lancé, et la page revient d'elle-même. Le serveur OpenAI (`examples\llm_server.py`) suit la clé de la même façon (`examples\stick_follow.py`) : `/health` dit `away` ou `bootloader`, une génération reçoit un 503, et la clé revenue, le serveur repart sur elle. Vu le 30 novembre 2026 sur de vrais rebranchements : la page a dit `bootloader` le temps que la clé attende, la tâche par minute l'a lancée, et à la première requête le serveur est reparti (`back`), prêt dix secondes plus tard, écrivant les mêmes textes qu'avant ; le serveur OpenAI a répondu `away` et 503, `bootloader` et 503, puis seize secondes après le débranchement est reparti (`back`), prêt en 8,7 s, et a répondu 200.

**La page et l'api dans un seul processus.** La clé n'est qu'un périphérique : un serveur de page et un serveur d'api lancés à part se la disputent, et le second meurt sur le verrou du premier. Avec `--api-port`, le processus de la page sert aussi l'api, sur un autre port, avec le même modèle :

```
.venv\Scripts\python examples\web.py --model mon-modele\model.bin --api-port 8462 --id mon-modele
```

http://127.0.0.1:8463 est la page, http://127.0.0.1:8462/v1 l'api (les routes d'`examples\llm_server.py`) ; le `/health` de la page dit `api_port`. Une génération demandée d'un côté attend que celle de l'autre soit finie ; au retour de la clé après un débranchement, tout le programme recommence, les deux serveurs avec. `bench\web_check.py` les interroge tous deux comme des clients (aussi sous `MOCKCORAL=1`, pour la forme des réponses seulement).

**Écrire une page.** Un mot-clé entre, une page entière sort : `--writer` donne à la page un second onglet, « Écrire une page », à côté du playground. Le rédacteur est un fichier Python dont `ecrire(lm, keyword, guide, dire, **options)` rend un dict avec au moins `markdown` ; `dire(texte)` dit à la page ce qu'il fait, en direct, et les autres clés reviennent avec la page. `examples\writer_basic.py` est le plus simple (un plan, puis chaque partie en un lot, la première proposition complète retenue) : un point de départ. Un rédacteur à toi est l'endroit des règles d'une production (la fenêtre de longueur de chaque partie, un correcteur grammatical sur chaque proposition, la vraisemblance d'un modèle flottant pour les classer, l'avis du modèle lui-même sur une correction) : sur un modèle français privé, cela a mené les pages de 25 % à 8 sur 8 qui passent de telles règles (docs\results.fr.md, 1er décembre). Le rédacteur emprunte le modèle de la page : il prend le verrou de la clé à chaque appel (`lm.generate_batch` le fait seul), donc une requête du playground ou de l'api passe entre deux de ses appels ; une page à la fois.

**Discuter.** Un troisième onglet, « Chat », parle au modèle : un sujet (facultatif), un message, la réponse en direct comme dans le playground. Un petit modèle n'est pas un modèle de dialogue, mais il répond quelques tours dans ses 256 jetons de contexte quand la conversation est écrite dans la forme que son corpus lui a apprise : `--chat` prend un fichier Python dont `prompt(messages, **options)` transforme la conversation en le texte que le modèle continue (`STOP` liste les chaînes qui finissent une réponse, `DEFAULTS` les premiers réglages de l'onglet) ; sans fichier, les contenus des messages sont rejoints par des lignes vides, comme l'api. L'onglet envoie les derniers messages et ses réglages ; le serveur garde la clé à une génération à la fois, comme pour le reste.

**Depuis Python.**

```python
from llm_reborn import TinyLM
lm = TinyLM()                                    # TinyStories-15M, 500 MHz ; un seul par programme
print(lm.generate("Once upon a time"))           # une histoire
print(lm.generate("Once upon a time", 60, temperature=0.8, seed=3))
for piece in lm.stream("Once upon a time", 100): ...        # morceau par morceau
stories = lm.generate_batch(["Once upon a time"] * 128)     # 128 histoires en parallèle
lm = TinyLM("tinystories42m")                    # un autre point de contrôle
```

**Seulement les jetons du corpus.** Le vocabulaire de Llama-2 a 32 000 jetons ; un corpus d'un seul domaine en utilise un tiers (9 615 pour le français privé). Garde la liste à côté du point de contrôle sous le nom `<nom>.tokens.txt` (`train\used_tokens.py` l'écrit depuis le fichier de jetons du corpus, `train\build_tokens.py` écrit `used_tokens.txt`), et le classifieur ne calcule les logits que de ceux-là : trois fois moins de poids à lire à chaque pas, et un jeton d'une autre langue ne peut plus sortir. `TinyLM(…, tokens=False)` ignore la liste.

`TinyLM(…, clock="high")` reste à 250 MHz. Sans la clé, `MOCKCORAL=1` exécute sur le processeur le modèle théorique de la puce : 36 mots/s le 28 novembre ; 38,8 jetons/s et 27,8 mots/s le 5 décembre (médiane de trois histoires de 172 jetons, 1,40 jeton par mot, un autre travail sur le processeur à ce moment-là). De quoi essayer avant de brancher.

**Un modèle français, prêt à tourner.** `get_models.py --fr` rapporte **TinyStories-FR-11M** depuis Hugging Face avec son vocabulaire, sa forme ajustée pour une couche = un programme (`tinystories-fr-11m-layers`) et le socle sur lequel il a été ajusté (`fr-base-16k`) ; ensuite `TinyLM("tinystories-fr-11m")`, `examples\chat.py --model tinystories-fr-11m` et `examples\web.py --model tinystories-fr-11m --presets examples\presets-fr.json` marchent comme avec TinyStories-15M. Les six couches de TinyStories-15M autour d'un vocabulaire français de 16 384 pièces, entraîné depuis des poids aléatoires sur des données ouvertes en 25 minutes sur une A100 louée : sur la clé 184 mots/s (245 jetons/s) sur un prompt seul (le transformeur entier sur la puce) et 493 mots/s (638 jetons/s) sur huit histoires, sans guide de décodage (docs\results.md, 3 décembre). Son vocabulaire se pose à côté de chaque point de contrôle sous `<nom>.tokenizer.bin` : chaque outil lit là le vocabulaire propre d'un point de contrôle avant de revenir à celui de Llama-2. Le point de contrôle `-layers` prend par défaut le chemin « une couche = un programme », par le fichier vide qu'écrit `get_models.py`, et donne 682 mots/s (864 jetons/s) sur huit histoires (781 mots/s, 996 jetons/s, avec sa `tokens.txt`).

**Le décodage guidé.** Un petit modèle écrit des mots qui n'existent pas, un mot deux fois de suite, des tournures que le corpus n'aurait pas permises. Un guide regarde les candidats de chaque pas avant le tirage, et dit ce que chacun a contre lui :

```python
guide = lr.load_guide("examples/guide_basic.py", lm)          # un fichier Python dont guide(lm) renvoie la fonction
print(lm.generate("Once upon a time", 100, temperature=0.8, guide=guide))
stories = lm.generate_batch(["Once upon a time"] * 32, 100, 0.8, guide=guide)
```

La fonction reçoit les identifiants des jetons candidats (les 256 meilleurs du pas) et le texte écrit jusqu'ici, et rend une pénalité par candidat, ajoutée à son logit avant le top-k et le tirage : `-inf` interdit. `examples\guide_basic.py` interdit un mot après lui-même et une phrase déjà écrite. Un guide à vous peut tenir un vocabulaire (un mot qui se forme doit commencer comme un mot qui existe), des tournures interdites, des faits à ne pas contredire : tout ce qu'une fonction du texte peut voir. `chat.py --guide`, `llm_server.py --guide` et `web.py --guide` en chargent un (`"guide": false` dans une requête, ou la case de la page, s'en passe). Mesuré sur un modèle privé en français, avec un guide qui tient un dictionnaire de 130 000 mots : sans lui 92,7 à 95,4 % de 368 textes n'avaient aucun mot inconnu et 0,3 à 1,6 % répétaient un mot ; avec lui 99,2 à 100 % et 0 % — les pages de référence du corpus sont à 99,1 % — à la même probableté sous le modèle (0,870 nats par jeton), et sans ralentissement (docs\results.fr.md).

## Les trois chemins

| Chemin | Ce qui se passe | Pour quels modèles |
|---|---|---|
| `chip` | les six couches en un seul programme de puce par mot. Le processeur garde l'encodage du mot, la mémoire de la conversation (renvoyée à chaque mot, ce qui ralentit quand l'histoire s'allonge) et le classifieur | TinyStories-15M, et tout modèle de sa forme (288 dimensions, 768 cachées, 6 têtes) |
| `fused` | trois programmes par couche, les poids des 18 blocs logés dans les 16 tuiles | même forme, couches de moins de 7,4 Mo |
| `matmuls` | une matrice par programme ; si les poids ne tiennent pas, ils repartent par USB à chaque pas | n'importe quel point de contrôle llama2.c, têtes de mémoire groupées comprises |

`TinyLM` choisit : `chip` seul, `fused` en lot, `matmuls` pour les autres formes. Les deux premiers chemins et le générateur du modèle entier n'ont été écrits que pour la forme du 15M.

## Quels modèles tiennent

Un point de contrôle au format llama2.c, c'est-à-dire sorti de `export_meta_llama_bin.py` de llama2.c, avec son vocabulaire.

| Poids des couches | Résultat |
|---|---|
| jusqu'à 7,4 Mo | les poids restent sur la puce : pleine vitesse |
| au-delà | 25 Mo pour le 42M : 8,5 mots/s seul, 135 pour 32 en parallèle. Le passage par le câble est payé une fois par pas, pour toutes les lignes |
| les suivants de karpathy (110M) | non essayés |

**Le pas du chemin par lots, profilé le 29 novembre 2026 (63 lignes).** 89 ms à la 20ᵉ position et 177 à la 200ᵉ, dont 19 pour la clé (18 programmes, 126 Ko d'instructions, 330 Ko en entrée, 550 Ko en sortie). Le reste était le processeur : 53 ms pour le seul classifieur, une multiplication matricielle 288 × 32 000 en flottant dans les noyaux de tinygrad, et la part de l'attention, qui grandit avec la position, de 17 à 110 ms, dans des noyaux écrits pour la généralité. `FusedNumpy` garde les 18 programmes de la clé et fait le reste en numpy : la même perte sur la clé (1,054 contre 1,055 sur 64 passages, 88,4 % des mots les plus probables comme le flottant), et un pas de 27 ms pour 63 lignes à la 20ᵉ position et 35 à la 200ᵉ, là où ceux de tinygrad prenaient 89 et 177 : 2 320 puis 1 815 jetons/s cumulés sur les lignes (709 et 357), la part de la clé dans le pas passant d'un cinquième à deux tiers. `TinyLM(…, lean=False)` garde les pas de tinygrad (`bench\llm_vs_upstream.py` compare le chemin par lots à tinycoral par eux). Les deux donnent les mêmes logits jusqu'à un arrondi indécis, une valeur à mi-chemin de deux niveaux à 8 bits (la 34ᵉ position d'un passage ici), puis s'écartent comme le feraient deux appels à la clé.

Le vocabulaire de 32 000 mots et son classifieur restent sur le processeur ; ils ne comptent pas dans la limite.

## Entraîner votre propre modèle

Un modèle de la forme du 15M (288 dimensions, 768 cachées, 6 couches, 6 têtes, 256 de contexte) a les trois chemins de la clé. Le dossier `train\` en produit un depuis un corpus de texte, sans GPU : il a servi à en entraîner un sur un corpus privé, dans une autre langue que l'anglais.

1. **Le vocabulaire.** `get_models.py` rapporte `llama2-tokenizer.json` en plus de `tokenizer.bin` : même vocabulaire, sous la forme qu'un tokeniseur rapide lit. Les deux donnent les mêmes jetons, vérifié sur 154 textes — et à chaque poussée sur huit d'entre eux, par `train\check_model.py`.

   **Un vocabulaire à vous.** Celui de Llama-2 a été appris sur de l'anglais : sur du français, il dépense 1,85 jeton par mot. `train\train_tokenizer.py` apprend un BPE par octets sur votre texte et l'écrit deux fois, en `tokenizer.json` (ce que lit le tokeniseur rapide de cette page) et en `tokenizer.bin` (celui de llama2.c, ce que lit la clé) : les mêmes jetons dans les deux, vérifiés par l'outil lui-même sur une centaine de textes du corpus et à chaque poussée par `train\check_model.py`. Appris sur 100 Mo de web français (`allenai/c4`, son lot `fr`), un vocabulaire de 16 384 jetons donne 1,44 jeton par mot sur 300 pages françaises tenues à l'écart d'un corpus privé : 22 % de jetons en moins pour le même texte, donc 28 % de texte en plus dans les 256 du contexte, et un classifieur deux fois plus petit à entraîner. Ses conventions sont celles de Llama-2 (une espace en tête d'une pièce, les chiffres à part, les caractères rares repliant sur leurs octets), et un outil écrit pour l'un lit l'autre. Les fichiers de jetons sont en `uint16` : tout vocabulaire jusqu'à 65 535 pièces.

   ```
   .venv\Scripts\python train\train_tokenizer.py --input corpus.txt --out mon-vocabulaire --vocab 16384
   ```

   Donnez `--tokenizer mon-vocabulaire\tokenizer.json` aux étapes qui suivent. `train\train_model.py` et `train\qat.py` recopient alors le `.bin` à côté de leur point de contrôle sous `model.tokenizer.bin` : c'est là que tout outil de la clé cherche le vocabulaire d'un point de contrôle avant de revenir à celui de Llama-2.
2. **Le corpus.** Chaque document devient une unité qui commence par son marqueur de début, et que le modèle apprend à terminer de la même façon : sur la clé, il s'arrête alors de lui-même. Des documents de 250 jetons au plus, plus courts que le contexte.

   ```
   .venv\Scripts\python train\build_tokens.py --tokenizer tinycoral\models\llama2-tokenizer.json --train corpus.txt --val validation.txt --out donnees
   ```

   Un fichier texte met un document par paragraphe, à blanc entre eux ; un fichier `.jsonl`, un document par ligne dans son champ `text`. Un corpus de Hugging Face arrive en flux avec `train\prepare_hf_corpus.py` (`--hf-dataset HuggingFaceFW/fineweb-2 --hf-file data/fra_Latn/train/000_00000.parquet --min-lang-score 0.9 --chunk-chars 950 --target-tokens 3e8`) : un shard parquet se lit groupe de lignes par groupe de lignes, les longs articles sont coupés en passages d'environ 950 caractères, les documents se gardent à partir d'un score de langue, et l'outil s'arrête au compte de jetons. Un fichier `.txt`, `.jsonl` ou `.json.gz` passe par le même outil (`--local-file`).
3. **Partir de TinyStories-15M.** Il sait déjà lire. L'adapter à une langue ou à un domaine demande beaucoup moins de jetons que des poids au hasard. Pour le français, `fr-base-16k` (`get_models.py --fr`) est un tel départ : 800 millions de jetons de web français depuis des poids au hasard, avec un vocabulaire de 16 384 jetons. TinyStories-FR-11M, ce sont 50 millions de jetons d'histoires françaises par-dessus.
4. **Entraîner.**

   ```
   .venv\Scripts\python train\train_model.py --data donnees --out mon-modele --init tinycoral\models\stories15M.bin --tokens 100e6 --prompts sujets.txt --tokenizer tinycoral\models\llama2-tokenizer.json
   ```

   Environ 6 000 jetons par seconde sur un processeur de 16 cœurs, en précision mixte : 100 millions de jetons font quatre heures et demie. Le dossier de l'entraînement reçoit `model.bin` (au format llama2.c), `ckpt.pt` (pour reprendre avec `--resume`), la perte (`log.txt`, `val.tsv`) et, pour chaque ligne de `sujets.txt`, ce que le modèle écrit après (`samples.txt`). Il reçoit d'abord `model.calib.txt` : six passages du corpus d'entraînement, tirés au sort, qui règlent la quantification sur la clé (voir l'étape 5). Ce sont des extraits du corpus : le dossier reste aussi privé que lui. Avec `--garde-derniers N`, les N derniers points de contrôle restent sous `dernier_<pas>.bin` : `train\average_models.py sortie.bin entrée.bin ...` en fait la moyenne, et la moyenne des derniers pas est souvent un peu meilleure que le dernier — mesurez-la sur votre validation.

   Sur une carte CUDA, la même recette tourne telle quelle : `--device cuda`, le défaut quand il y en a une. Mesuré le 1er décembre 2026 sur des cartes louées, sur un corpus privé de la forme du 15M : 60 000 jetons/s sur une T4 en float16, 220 millions de jetons en une heure, contre 6 000 sur un processeur de 16 cœurs. Le modèle est petit ; sa projection sur le vocabulaire ne l'est pas (32 000 sorties à chaque position) : la vitesse de la carte compte. Un piège : `torch.cuda.is_bf16_supported()` répond oui sur une T4, où bfloat16 n'est qu'émulé (16 600 jetons/s là), donc `train_model.py` garde float16 sur ces cartes, avec un multiplicateur de gradient. Deux ajouts qui servent à répéter un entraînement sur une nouvelle machine. Le journal et `val.tsv` commencent par la perte de validation avant le premier pas : un point fixe d'un entraînement (ses poids de départ sur ses séquences de validation), qui ne dépend pas de l'arithmétique ; les pertes entraînées, si (0,04 sur la validation entre deux nombres de fils d'un même processeur). Et `--max-steps N` s'arrête après N pas d'optimisation, le taux d'apprentissage suivant toujours `--tokens`.

   **Sur une A100 louée (3 décembre 2026).** Avec un vocabulaire français de 16 384 jetons et `--compile` (la passe avant enveloppée dans `torch.compile`, pour les cartes d'Ampere et de Hopper), le même entraîneur a tourné à 870 000 jetons par seconde : 800 millions depuis des poids au hasard en 19 minutes. Sur cette carte, la recette de TinyStories-FR-11M a pris 25 minutes, du shard à ses deux points de contrôle : un shard de FineWeb-2 ramené en jetons en flux, le socle, l'ajustement sur des histoires françaises, l'ajustement sous les 8 bits (docs\results.md).
5. **Sur la clé.** Le chat et le serveur lisent `model.bin`, et trouvent seuls `model.calib.txt` à côté :

   ```
   .venv\Scripts\python examples\chat.py --model mon-modele\model.bin
   .venv\Scripts\python examples\llm_server.py --model mon-modele\model.bin --id mon-modele
   ```

   Et `model.tokens.txt` à côté aussi : `python train\used_tokens.py donnees\train.bin > mon-modele\model.tokens.txt` (les identifiants des jetons que le corpus utilise : avec eux la clé lit trois fois moins de poids par pas, docs\results.fr.md).

   Sur ces passages, le processeur fait tourner le modèle flottant pour savoir entre quelles bornes ranger chaque résultat en 8 bits : ils doivent donc être écrits dans la langue et le domaine du modèle. Un autre fichier se donne avec `--calib passages.txt` (des passages séparés par des lignes vides). Seul le chemin par lots en a besoin : pour un prompt seul, la quantification ne dépend que des poids.

`train\check_model.py` vérifie que le modèle de l'entraîneur et son export sont justes : mêmes logits que tinygrad sur les poids de TinyStories-15M, et mêmes logits depuis le `.pt` de llama2.c quand il en trouve un. Il vérifie aussi, sans la clé, que le fichier de calibration est lu comme il faut et que l'entraîneur l'écrit comme il faut. GitHub Actions le lance à chaque poussée, sous Linux et sous Windows.

**Un corpus plus grand par distillation.** Quand un grand modèle du même domaine est à portée (une API, ou un modèle servi au format OpenAI), il peut écrire les pages qui manquent au corpus : relever les sujets que le corpus couvre peu, lui demander une forme à la fois aux longueurs du corpus, ne garder que les textes qui passent les règles éditoriales et un contrôle de la langue (mots inconnus contre un dictionnaire, mot répété), et faire passer les unités obtenues par les étapes 2 et 4 comme les autres. Ce sont les règles qui décident, pas le nom du maître : sur une base privée de 33 000 sujets, 27 000 n'avaient aucune page jugée assez bonne pour être gardée, c'est la place d'un tel passage. Lancé le 29 novembre 2026 en pilote, sur 500 sujets d'une base française privée (docs\results.fr.md) : le modèle de 15M a pris la tournure du professeur (15,5 % de perte en moins sur ses textes pour des sujets tenus à l'écart de l'entraînement, pour +0,4 % sur les pages or) mais pas le contenu de chaque sujet ; sur la clé, le candidat vaut le modèle remis sur le corpus d'origine. Un pilote de la taille d'une soirée dit si un long passage vaut la peine. Quatre choses apprises en route. Un modèle qui réfléchit avant de répondre (Qwen3.8) ne répondait rien à une requête de dialogue, quoi qu'on lui demande : il raisonnait sur tout le budget de jetons ; ce qui a marché est un prompt formaté à la main, avec une réflexion vide en tête de la réponse. Demandées dans les fourchettes éditoriales du corpus, les longueurs du professeur étaient grandes (des sections de 170 à 205 mots) ; demandées selon les longueurs habituelles des pages or, elles y restaient, et 12 textes sur 12 ont passé les filtres. Il a laissé « Titre : » ou des marques de markdown dans 6 % de ses titres de section et perdu l'accent d'un mot fréquent dans 1 % des textes : deux choses remises droite avant les jetons. Et l'ajustement sous les 8 bits d'un tel candidat doit recevoir le taux qui a été mesuré (1e-5) : l'étape de la clé du pilote a d'abord tourné avec l'ancien défaut du script, 1e-4, qui abîme le modèle.

**Distiller par les logits.** La passe ci-dessus garde les textes du professeur. `train\distill_kl.py` prend ses probabilités : à chaque position, l'élève perd la moitié de l'entropie croisée sur le texte et la moitié de la divergence de Kullback et Leibler entre la distribution du professeur et la sienne (température 2, sur tout le vocabulaire, pour qu'aucune masse n'échappe à la comparaison). Le professeur doit partager le vocabulaire de l'élève : un modèle de la famille Llama-2 pour un point de contrôle Llama-2 (`--teacher`, chargé en bfloat16 sur la carte), ou un autre point de contrôle llama2.c (`--teacher-bin`, qui fait vérifier la perte sans `transformers`). Sur une A100 de 40 Go, un professeur de 13B en bfloat16 prend 29 Go, et l'entraînement va à 7 400 jetons par seconde : la passe avant du professeur est le prix.

Deux limites à connaître. Le modèle de 15M paramètres reste petit : il produit la tournure du corpus, avec des répétitions et des fautes. Et la quantification en 8 bits de la clé écarte son texte de celui du modèle flottant quand le modèle hésite entre plusieurs mots, ce qui arrive souvent au début de l'entraînement.

**Ce que coûtent les 8 bits, et s'entraîner dessous.** `train\quant_twin.py` est l'arithmétique de la clé sous la forme d'un modèle PyTorch en flottant, suivant les modèles qu'écrit tinycoral de ses propres programmes : chaque poids sur la grille que la clé lui donne, chaque résultat intermédiaire sur la sienne, les poids des normes repliés dans les multiplications comme le fait le programme du modèle entier. Avec les quantifications de la clé, sa perte est celle de la clé : sur 64 passages jamais entraînés, 1,0428 contre 1,0424 pour le modèle bit à bit de la puce, le modèle flottant étant à 0,9869. Il dit donc où partent les 0,056, une opération à la fois :

| Sur des grilles de 8 bits (chemin du modèle entier) | Perte | Écart au flottant | Mot le plus probable comme le flottant |
|---|---|---|---|
| les poids | 0,9983 | +0,011 | 95,6 % |
| le flux résiduel entre les couches | 1,0042 | +0,017 | 94,2 % |
| ce qui passe entre les multiplications | 1,0153 | +0,028 | 91,9 % |
| tout, comme sur la clé | 1,0428 | +0,056 | 89,5 % |
| dont : les produits p·v | 0,9949 | +0,008 | 96,2 % |
| dont : les sorties de `wo` et `w2` | 0,9935 | +0,007 | 95,4 % |
| dont : le feed-forward | 0,9935 | +0,007 | 95,3 % |
| dont : les probabilités de l'attention | 0,9875 | +0,001 | 99,3 % |

```
.venv\Scripts\python train\quant_twin.py --model mon-modele\model.bin --val donnees\val.bin
.venv\Scripts\python train\qat.py --init mon-modele\model.bin --data donnees --out mon-modele-qat --tokens 8e6
```

`train\qat.py` ajuste un point de contrôle sous ce jumeau, le gradient passant tout droit à travers les arrondis, pour les deux chemins un pas sur deux : les poids apprennent à perdre moins une fois sur la clé, et le résultat est un point de contrôle comme un autre. Mesuré sur le modèle français privé : 4 millions de jetons à un taux de 1e-5 descendant à 1e-6 (un premier essai à 1e-4, le taux d'une reprise d'entraînement, a abîmé le modèle en cent pas et a été arrêté). Le modèle flottant perd 0,010 (0,916 à 0,926 sur les fenêtres de validation) ; la clé gagne deux fois plus. Prompt seul : 1,048 à 1,029 contre le flottant, l'écart passant de +0,061 à +0,033, le mot le plus probable comme celui du flottant de 89,4 à 90,4 %. Par lots : 1,054 à 1,032, l'écart de +0,068 à +0,035, 88,4 à 90,1 %. Le jumeau dit ce qui a bougé : les poids de +0,011 à +0,002, le flux résiduel de +0,017 à +0,006, ce qui passe entre les multiplications de +0,028 à +0,017. Deux choses à savoir. L'entraînement écrit les plages sous lesquelles il a travaillé à côté de son point de contrôle (`model.ranges.json`), et la clé les lit pour le chemin par lots : sous des plages recalculées sur les nouveaux poids, ce chemin perd 1,119, une valeur extrême d'une calibration sur six passages élargissant une grille. Et le modèle flottant vaut 0,010 de moins, ce que voit le classement des propositions par probabilité. `--device cuda` envoie l'ajustement sur une carte (une T4 : 20 000 jetons/s) ; `--ranges` et `--layer-quants` prennent les deux fichiers qu'un ajustement laisse à côté de son point de contrôle (`model.ranges.json`, `model.layer-quants.json`) : avec eux, et `--res`, rien ici n'a besoin de tinygrad ni de clang, et l'ajustement tourne sur toute machine où il y a PyTorch. `train\export_ranges.py model.bin --corpus passages.txt` écrit ces trois fichiers (`model.res.json` compris) sur la machine qui a tinygrad et clang, pour une carte louée qui n'a ni l'un ni l'autre. `--paths` dit pour quel chemin on ajuste (`chip,fused` par défaut ; `layers` pour celui d'un programme par couche, qui demande alors les plages du flux résidu à côté du point de contrôle). `--depuis-debut` ajuste et valide sur des séries qui commencent là où un document commence, comme la page sur la clé : les fenêtres prises n'importe où, par défaut, ont fait paraître un ajustement cinq fois meilleur qu'il n'était sur les lignes de la page (docs\results.fr.md, 30 novembre). Un point de contrôle ajusté pour un chemin ne vaut rien sous un autre (1,049 contre 1,188 nats sur la clé), donc `qat.py --paths layers` laisse un fichier vide `<stem>.layers` à côté de son point de contrôle : tout `TinyLM` (la page, l'api, les outils) prend alors le chemin d'un programme par couche par défaut ; `--three-programs` sur les serveurs le refuse. `--paths ...,float` envoie une série sur deux par le modèle lui-même, ce qui garde sa perte flottante et, mesuré, n'apprend rien aux grilles.

## Vérifications faites

| Ce qui est vérifié | Comment | Résultat |
|---|---|---|
| Le texte du chemin puce est celui du script d'origine de tinycoral | `bench\llm_check.py` | identique, et deux fois de suite, et encore après un passage par lots qui écrase les poids sur la puce |
| Le chemin par lots est celui de tinycoral | `bench\llm_vs_upstream.py` | 16 histoires sur 16 identiques, avec les plages de calibration de tinycoral |
| Chaque appel à la puce rend ce que dit le modèle théorique | `python examples\stories_chip.py --check` | 159 appels sur 168 identiques ; les 9 autres partent d'un arrondi de softmax et s'amplifient ensuite |
| La qualité | `python examples\stories_chip.py --eval 16` | perplexité 2,22 (flottant 1,94), même mot dans 85 % des cas |
| Le 260K et le 42M, que tinycoral ne connaît pas | `bench\llm_check.py tinystories260k` | l'histoire commence comme celle du modèle en flottant : 179 caractères identiques (260K), 56 (42M), puis un mot diffère |
| Le serveur | `bench\server_check.py` | 21 vérifications : routes, flux, graines, quatre requêtes à la fois, erreurs 400 et 404, et le client Python officiel d'OpenAI |
| La durée | `bench\llm_endurance.py` | 167 histoires en 150 s, sans erreur ni ralentissement |
| Sans la clé, sur toute machine | `train\check_model.py` | 60 vérifications (53 à 54 sur la CI, qui n'a ni les modèles de test compilés de Google ni le `.pt` de llama2.c) : le modèle, son export, le `.pt` de llama2.c, le vocabulaire contre celui de Hugging Face, le fichier de calibration, le jumeau flottant de la clé, un guide de décodage, la liste des jetons d'un point de contrôle, un vocabulaire à vous (les deux fichiers donnent les mêmes jetons, bit pour bit) et celui lu à côté d'un point de contrôle, des fichiers de jetons depuis un jeu de données de Hugging Face, la perte exacte d'une distillation par les logits, un court entraînement et son `--resume`, les plages du flux résiduel, la sonde des tâches de démarrage (Windows seulement), que le chemin par lots en numpy et les pas de tinygrad donnent les mêmes logits sous MOCKCORAL ; depuis les 3 et 4 décembre, les chemins par lots, ce qui part en avance d'un appel et la fin d'un programme laissé commencé ; depuis le 5 décembre, le paquet seul (il s'importe sans tinygrad, son firmware USB voyage avec lui, il sait où sont ses fichiers, et il rapporte un modèle à la première demande) |

Deux calibrations du même modèle, en flottant, diffèrent au sixième chiffre : quelques poids s'arrondissent autrement, et le décodage glouton bifurque au premier mot qui change. Avec sa propre calibration, 13 histoires sur 16 commencent comme celles de tinycoral ; c'est pour cela que la comparaison stricte se fait avec les plages de tinycoral.

## Pièges trouvés en route

- **tinycoral garde sa calibration sous une clé qui dépend du texte, pas du modèle.** Un second modèle lisait les plages du premier et s'arrêtait à la couche 7. Ici la clé contient le point de contrôle.
- **tinycoral assemble les poids de l'attention pour une tête de requête par tête de mémoire.** Le 260K en a deux ; l'assemblage général est dans `llm_reborn.py`.
- **Les blocs fusionnés refusent toute autre forme que 288 et 768.** D'où le chemin `matmuls`.
- **Sous Windows, les programmes de la puce se construisaient dans une pile de processus**, qui ne marche que depuis un script gardé par `__main__`. Ils se construisent désormais dans le processus courant et se gardent dans un fichier.
- **tinygrad lit son périphérique par défaut une seule fois, à son import.** Chargé avant que la clé soit désignée, il prenait OpenCL sur ce PC. `llm_reborn` le redésigne.
- **Le script de tinycoral pour le 42M, en mode pas à pas, fait un quart de mot par seconde.** La même exécution, compilée en un bloc pour ce qui reste sur le processeur, en fait 8,5.

## Pistes

- **La mémoire de la conversation sur la puce.** FAIT le 3 décembre 2026 (`attention.keep_kv`, `stories_chip.Chip(keep=True)`, `TinyLM(keep=True)` par défaut, `bench\kv_keep.py`) : un bloc K/V par couche en mémoire étroite (six : 37 Ko par tuile) à des adresses qui ne bougent pas avec le nombre de positions (64 positions par colonne de tuiles), les lignes qu'un appel écrit lues par le suivant ; sorties identiques à l'octet sur 256 positions ; un appel 5,20 -> 4,26 ms en moyenne et 8,34 -> 5,71 ms à la dernière. **Envoyé en avance (4 décembre 2026, `coral.runtime.prefetch`) :** le premier bloc d'instructions d'un appel (262 Ko sur 315 : 19 622 mots à environ 53 ns chacun) ne dépend pas du jeton, il part donc pendant le temps libre de la clé, où le processeur classe et tire ; un programme commencé est toujours terminé (`Chip._flush`). Sur une histoire de 172 jetons, les deux ensemble : 206 -> 290 jetons/s et 149 -> 210 mots/s. Ce qui la renvoyait jusqu'alors : jusqu'à 886 Ko au 256ᵉ : c'est ce qui fait passer de 300 à 186 mots/s sur une longue histoire. Le projet tinycoral l'a en tête. Mesuré le 29 novembre 2026, un appel du chemin du modèle entier : il envoie 306 Ko d'instructions à la première position (388 Ko à partir de la 200ᵉ), plus la mémoire, 3,4 Ko par position ; 3,2 ms à la première position, 5,2 ms à la 100ᵉ, 7,4 ms à la 200ᵉ. Deux choses en découlent : sans sa mémoire, un appel prendrait encore environ 3 ms, donc un prompt seul resterait vers 300 mots/s ; et c'est la mémoire qui grandit avec le nombre de lignes d'un lot, c'est donc là qu'une mémoire gardée sur la puce compterait le plus. Elle ne tient pas dans la disposition des programmes. Compté avec le plan de placement de tinycoral lui-même, par tuile : les lignes de la mémoire occupent 24,6 Ko de la mémoire large d'une tuile à la 256ᵉ position (12,3 Ko à la 128ᵉ, 6,1 Ko à la 64ᵉ), alors que 7,7 Ko y sont libres sous tout ce qu'un programme écrit et au-dessus des poids (36,4 Ko à la 128ᵉ position, 51 Ko à la 64ᵉ). Pour garder les 256 positions, la limite des paramètres devrait descendre à 7116 unités : 20 des 42 multiplications matricielles seraient alors diffusées à chaque appel, 2 637 Ko au lieu des 885 Ko de mémoire qu'on économiserait — une perte à toute position. Ne garder que les 150 premières positions tiendrait, et épargnerait l'envoi pour les textes de cette longueur (environ un cinquième des octets d'un appel sur un texte de 150 jetons) ; il faut pour cela une région fixe qu'aucun programme n'écrit, des lignes écrites dedans par le programme lui-même, et plus de mémoire dans l'entrée : le générateur de tinycoral à réécrire, chaque essai validé sur la clé, où une erreur la bloque jusqu'au rebranchement. Laissé en piste le 29 novembre 2026. La mémoire étroite y a 57 Ko libres par tuile : il faudrait donc un autre placement dans le générateur de tinycoral, et la certitude que l'exécutable laisse cette mémoire tranquille entre deux appels.
- **Moins d'instructions par appel.** Le flot fait 314 Ko à la première position et 398 Ko à partir de la 64ᵉ, en deux transferts USB. Un appel est borné par le lien à partir de la 60ᵉ position environ (243 Mo/s sur 610 Ko), après 0,6 à 0,7 ms de latence fixe ; l'hôte ajoute 0,6 à 1,0 ms, dont le classifieur (37 Mo de poids lus pour un vecteur de 288 : 0,34 ms, borné par la mémoire ; le produit matrice-vecteur de torch est 3 à 4 fois plus lent, un tampon préalloué pour la mémoire de la conversation ne change rien). De quoi les 398 Ko sont faits, comptés par étape avec le générateur lancé hors clé : les gathers entre les deux dispositions 1-D 101 Ko (un quart), les multiplications élément par élément 51 Ko, les multiplications matricielles diffusées 43 Ko, les additions du résidu 41 Ko, les multiplications de l'attention 30 Ko à une position et 53 Ko à partir de la 64ᵉ, les multiplications matricielles résidentes 13 Ko, les copies de slots 13 Ko, les normes 12 Ko, les diffusions 10 Ko, les rechargements de la ligne identité 9 Ko (ils sont nécessaires : sans eux la MUL suivante lit n'importe quoi, tinycoral l'a mesuré). La compaction du générateur (`local=True`) est active. Réduire cela demande de réécrire ses étapes et de valider chaque essai sur la clé, où une erreur la bloque jusqu'au rebranchement : pas fait sans personne devant la clé. Une disposition des vecteurs 1-D qui n'ait pas besoin de gather serait la première chose à essayer.
- **Le travail du processeur entre deux appels.** Un pas du chemin par lots rapide vaut 8 ms d'appels à la clé quel que soit le nombre de lignes, et 1,6 à 3,5 ms du processeur (4 à 16 lignes) : le lot gagne par ses lignes jusqu'à ce que les deux se rejoignent. Sur le chemin entier, le tirage sans guide coûtait 0,57 ms par pas (un tri du vocabulaire entier et un bruit par jeton) ; `TinyLM.pick` tire parmi les k meilleurs seulement : 14 à 21 % de jetons en plus sur TinyStories-15M. Un guide se paie une fois par ligne : écrit en opérations sur tous ses candidats à la fois, il est passé de 40 % d'un pas de 16 lignes à 20. Sous Windows, le fil dormait entre les 18 appels ; attendre la clé en interrogeant pendant 200 µs (`CORAL_SPIN`) a donné 16 % sur 4 lignes avec guide. Mesures dans docs\results.md, 30 novembre 2026.
- **Un programme par couche** (30 novembre 2026 ; `TinyLM(layers=True)`, `--layers` sur les serveurs ; hors service par défaut). Le générateur de tinycoral construit la couche entière en un seul programme (`coral/codegen/fused_layer.py`, les octets du compilateur de Google) et en place six ensemble sur la clé : un pas du chemin par lots fait 6 appels au lieu de 18. Ce qu'il faut : les plages du flux résidu, qui traverse alors le lien en 8 bits : `train\residual_ranges.py model.bin --corpus passages.txt --percentile 99.99` écrit `<nom>.res.json` à côté du point de contrôle (le percentile compte : lire les tableaux de [results.fr.md](results.fr.md) avant de choisir). Sur le modèle privé du soir : +26 % sur 16 lignes, +34 % sur 4 ; sans ajustement, la moitié du gain du jour en rétention est rendue et les répétitions rapprochées doublent. Ajusté sous ces quantifications (`train\qat.py --paths layers`, 4 millions de jetons), le modèle garde sa rétention et sa langue dans la page (900 textes sur 150 sujets : comme avec trois programmes) pour +0,010 nats sur les passages de validation ; 30 minutes de pages en continu sans erreur. Un tel point de contrôle porte un fichier vide `<nom>.layers`, et tout `TinyLM` prend ce chemin par défaut (`--three-programs` pour le refuser) ; pour tout autre point de contrôle, le chemin reste hors service.
- **Les répétitions.** Un modèle de cette taille revient à ses propres mots : sur un corpus français privé, 2,5 mots revus pour 100 contre 0,9 dans les pages or du corpus. Un guide peut porter une règle de répétition (un mot dont la racine de cinq lettres est déjà dans le texte coûte un point, plus quand il est proche), étalonnée comme le reste : compter le défaut sur les pages or du corpus, puis essayer des forces à tirages égaux (docs\results.fr.md, 29 novembre). Elle enlève environ un tiers des répétitions rapprochées ; au-delà, le modèle fabrique des mots, et le reste se règle mieux en choisissant entre plusieurs propositions.
- **Un modèle dans une autre langue, ou sur un autre sujet** : la recette ci-dessus. Sur un corpus privé, elle a donné un modèle qui écrit dans la tournure du corpus ; ses poids et ses textes restent privés.
- **De la conversation** : un modèle de cette taille ajusté sur des dialogues.
