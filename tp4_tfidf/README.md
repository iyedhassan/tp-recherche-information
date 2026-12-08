# TP4 (bis) - Moteur vectoriel TF-IDF et évaluation

Moteur de recherche TF-IDF + cosinus (uniquement ce modèle) et module d'évaluation écrit à la main.
Python 3.10+, bibliothèque standard seulement (matplotlib facultatif, juste pour le PNG de la courbe).

Ce dossier est séparé de `tp4/` (BM25) pour ne pas toucher à ce TP.

## Commandes

```
cd tp4_tfidf
python -m unittest -v test_evaluation          # tests des mesures (exemples du cours)
python main.py                                 # mode interactif
python main.py --requetes requetes.tsv --qrels qrels.txt --interactif   # interactif + :eval
python main.py --docs documents.tsv --requetes requetes.tsv --qrels qrels.txt --k 10   # mode évaluation
```

Mode interactif : taper une requête (ou l'identifiant d'une requête du fichier, ex. `q6`). Commandes :
`:k 3`, `:k 5`, `:k 10` (taille du top-k), `:eval` (mesures de la dernière requête si elle est dans les qrels), `:quit`.

Mode évaluation : tableau par requête (P@5, P@10, R@10, F1@10, AP, RR, nDCG@5, nDCG@10), moyennes (MAP, MRR, nDCG@10, P@10), courbe précision–rappel interpolée moyenne en texte, export dans `resultats.csv` et `courbe_pr.png` (si matplotlib est installé).

## Fichiers

| Fichier | Rôle |
|---|---|
| `donnees.py` | `charger_documents`, `charger_requetes`, `charger_qrels` |
| `moteur.py` | classe `MoteurTFIDF` (réutilise `preprocess`, `construire_index_enrichi`, `poids_tf`, `calculer_idf` de `../tp3/tp3.py`) |
| `evaluation.py` | une fonction par mesure + `evaluer_moteur` |
| `test_evaluation.py` | tests `unittest` sur les exemples corrigés du cours |
| `main.py` | interface (interactif / évaluation) |
| `documents.tsv` | les 25 documents du TP3 |
| `requetes.tsv` | 10 requêtes |
| `qrels.txt` | jugements (grades 0 à 3) écrits en lisant les documents |

## Format des fichiers

**Documents et requêtes** : deux colonnes, identifiant puis texte. Le séparateur dépend de l'extension : `.tsv` → tabulation, `.csv` → virgule. L'en-tête est facultatif ; s'il existe, il est détecté (`id`/`doc_id`/`query_id` et `text`/`texte`, dans n'importe quel ordre). Les textes contenant des virgules doivent être entre guillemets dans un CSV (`D1,"hello, world"`) ; sans guillemets et sans en-tête, tout ce qui suit la première colonne est recollé comme texte.

```
query_id	texte
q1	inverted index
```

**Qrels** : deux formats acceptés.

- TREC (espaces ou tabulations) : `q1 0 D11 3` → requête, 0 (ignoré), document, grade.
- CSV/TSV : `query_id,doc_id,grade` (en-tête facultatif).

Grade : 0 = non pertinent, 1 = peu pertinent, 2 = pertinent, 3 = très pertinent. Un document absent des qrels compte comme grade 0. Grade ≥ 1 = pertinent pour les mesures binaires (P, R, AP, RR) ; nDCG utilise les grades.

## Moteur

- même pipeline pour documents et requêtes (tokenisation, stopwords, stemming simple du TP3) ;
- index inversé construit une seule fois, vecteurs documents creux `{terme: poids}` et normes pré-calculés ;
- poids = (1 + log10 tf) × log10(N / df), pour les documents et pour la requête ;
- score = cosinus ; termes hors vocabulaire ignorés ; cosinus = 0 si un vecteur est nul ; documents de score 0 exclus ;
- seuls les documents qui partagent au moins un terme avec la requête sont comparés.

## Mesures et quand les utiliser

|R| = nombre total de documents pertinents dans les qrels de la requête.

| Mesure | Formule | Quand l'utiliser |
|---|---|---|
| Précision P | pertinents renvoyés / renvoyés | quand chaque mauvais résultat coûte (l'utilisateur lit tout) |
| Rappel R | pertinents renvoyés / \|R\| | quand il ne faut rien rater : **juridique** (jurisprudence), **médical** (revue systématique), brevets |
| F_β | (1+β²)PR / (β²P+R) | compromis : F1 équilibré, **F2** favorise le rappel (juridique, médical), F0.5 favorise la précision |
| P@k, R@k | P et R sur les k premiers | l'utilisateur ne regarde que la première page |
| R-précision | P@\|R\| | comparer des requêtes qui ont des \|R\| différents |
| AP / **MAP** | Σ P@k aux rangs pertinents / \|R\|, puis moyenne | **évaluation globale** d'un système : prend en compte tout le classement et tous les pertinents |
| RR / **MRR** | 1 / rang du premier pertinent | **question-réponse**, recherche d'un élément connu (navigation) : une seule bonne réponse suffit |
| DCG@k / **nDCG@k** | Σ rel_i / log2(i+1), divisé par le DCG idéal | **web** : pertinence graduée et position importante ; nDCG@10 = la première page |
| Courbe P–R interpolée | P_interp(r) = max P(r') pour r' ≥ r, sur 11 niveaux | voir le compromis précision/rappel d'un système sur tout le classement |

Choix d'implémentation : AP, RR et la courbe sont calculés sur le classement complet renvoyé par le moteur (tous les documents de score > 0) ; un pertinent jamais renvoyé compte pour 0 dans l'AP. P@k divise toujours par k, même si le moteur renvoie moins de k documents. Une requête dont les qrels n'ont aucun pertinent (|R| = 0) est ignorée dans les moyennes ; toutes les divisions par zéro renvoient 0.

## Tests

Les tests reprennent les exemples corrigés du cours (P@5/R@5 pour q1, AP 0,750 et 0,486, F1/F2/F0.5, exemple de l'hôpital, S1/S2, interpolation 11 points = 0,764, MAP = 0,560), plus des cas limites et le chargement des fichiers. Les 18 tests passent.

## Résultats sur les 10 requêtes (k = 10)

```
Requete        P@5     P@10     R@10    F1@10       AP       RR   nDCG@5  nDCG@10
q1           0.800    0.400    1.000    0.571    1.000    1.000    0.912    0.912
q2           0.800    0.400    1.000    0.571    1.000    1.000    1.000    1.000
q3           0.400    0.200    1.000    0.333    1.000    1.000    1.000    1.000
q4           0.800    0.400    1.000    0.571    1.000    1.000    0.948    0.948
q5           0.600    0.300    1.000    0.462    1.000    1.000    0.973    0.973
q6           0.200    0.100    0.500    0.167    0.125    0.250    0.356    0.356
q7           0.400    0.200    0.500    0.286    0.375    1.000    0.661    0.661
q8           0.200    0.200    1.000    0.333    0.643    1.000    0.613    0.818
q9           0.400    0.200    0.500    0.286    0.500    1.000    0.699    0.699
q10          0.400    0.200    1.000    0.333    1.000    1.000    1.000    1.000

MAP 0.764   MRR 0.925   nDCG@10 moyen 0.837   P@10 moyen 0.260
```

P@10 est faible partout (0,26) simplement parce que les requêtes n'ont que 2 à 4 documents pertinents : même un classement parfait ne peut pas dépasser |R|/10. C'est pour ça que MAP et nDCG sont plus parlants ici.

## Interprétation

**Où TF-IDF réussit (q1 à q5, q10).** Les mots de la requête sont les mots des documents pertinents : `dense`, `embeddings`, `boolean`, `operators`, `cosine`, `feedback` ont un IDF élevé (df = 1 à 3) et n'apparaissent que dans les bons documents. AP = 1 : tous les pertinents sont avant tous les non pertinents. Les petites pertes de nDCG viennent de l'ordre entre pertinents :

- q1 *inverted index* : D10 et D1 (grade 2) passent devant D11 (grade 3). Les trois contiennent `inverted` et `index` avec tf = 1, donc ils ont le même produit scalaire ; D11 a plus de termes, une norme plus grande, et le cosinus le pénalise.
- q4 *how terms are weighted with tf idf* : D23 (grade 1) est 2e devant D16 (grade 3). Les deux contiennent seulement `term` et `weight` ; D16 écrit « inverse document frequency » en toutes lettres et ne contient pas `idf`, et ses autres mots rares (`inverse`, `rare`, `collection`) augmentent sa norme, donc son cosinus baisse.

**Où TF-IDF échoue, et pourquoi.**

- q6 *measuring the quality of a search engine* (AP 0,125, RR 0,25) : `measuring` et `quality` sont hors vocabulaire (D4 et D25 disent `measures` et `evaluation` ; en plus notre stemmer simple donne `measur` ≠ `measure`). Il ne reste que `search engine`, présent dans 5 documents, et les documents courts sur les moteurs de recherche (D5, D10, D20) passent devant D25, le seul qui parle d'évaluation. D24 (relevance feedback) n'est jamais trouvé. C'est le problème du **décalage de vocabulaire** : TF-IDF ne compte que les mots identiques.
- q7 *neural networks for ranking* : D7 (neural) est 1er, mais D22 (Transformer, BERT) et D8 (dense retrieval) ne contiennent aucun mot de la requête : **synonymes / concepts proches** invisibles pour un modèle lexical. `ranking` ramène au contraire D13 qui dit justement « *without* any ranking » : le modèle ne comprend pas la négation.
- q8 *text normalization before indexing* : `normalization` est inconnu. D22 (non pertinent) est 2e grâce au mot `text`, et D18 (stemming, grade 3) n'arrive qu'au rang 7 derrière 4 documents qui contiennent `index` mais parlent d'index inversés. D'où nDCG@5 = 0,61 mais nDCG@10 = 0,82.
- q9 *probability of relevance* : D12 est 1er (`probability`), mais `relevance` ≠ `relevant` pour notre stemmer, donc D17 n'est pas trouvé, et D6 (BM25, modèle probabiliste) ne contient aucun des deux mots.

**Bilan.** MRR = 0,925 : le premier résultat est presque toujours bon, TF-IDF suffit pour une recherche d'élément connu quand l'utilisateur emploie les mots du document. MAP = 0,764 et le rappel tombent dès que la requête est formulée avec d'autres mots que les documents (q6–q9) : la courbe interpolée reste à 0,875 jusqu'à r = 0,5 puis chute à 0,629. Pour un usage où le rappel compte (juridique, médical), il faudrait ajouter un meilleur stemming/lemmatisation, de l'expansion de requête (synonymes, relevance feedback) ou un modèle dense.
