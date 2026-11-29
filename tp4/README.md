# TP4 - BM25 et évaluation

```
python tp4.py      # exercices 1 a 11 + figures dans figures/
python moteur.py   # exercice 12, moteur V3
```

Fichiers :

- `documents.tsv` : 40 documents. D1-D25 viennent du TP3, D26-D28 servent à l'exercice 5 (même longueur, blockchain 1, 3 et 10 fois), D29-D30 à l'exercice 6 (6 et 60 termes, blockchain 3 fois), D31-D40 sont des documents plus longs ajoutés pour que l'évaluation soit moins triviale (D37 est un spam, D38 un document hors sujet).
- `queries.tsv` : 8 requêtes (Q1-Q5 du TP3 + Q6-Q8).
- `qrels.tsv` : jugements écrits en lisant les documents, avant de lancer les modèles.
- `ir.py` : fonctions reprises du TP3 (prétraitement, index enrichi, TF-IDF, cosinus, booléen).
- `bm25.py` : BM25 et métriques, faits à la main.

Commandes du moteur : `:model 1|2|3`, `:k 3|5|10`, `:params 1.2 0.75`, `:eval`, `:quit`.

## Réponses

**Ex1.** |D| est calculé après prétraitement, sur les termes indexés. Le score ne voit que les termes de l'index, donc la longueur doit être mesurée dans la même unité. Sinon un document plein de mots vides serait considéré comme long alors qu'il a peu de termes utiles.

**Ex2.** La forme RSJ ln((N-df+0.5)/(df+0.5)) est négative quand df > N/2 (ici df > 20 avec N=40). Un terme très fréquent ferait alors baisser le score d'un document qui le contient : avoir le mot de la requête serait pénalisé. La version Lucene ajoute 1 dans le log et reste toujours positive.

**Ex3.** J'ai choisi de compter chaque terme de la requête une seule fois (`dict.fromkeys`). Répéter un mot dans la requête ne change rien (`dense dense retrieval` donne les mêmes scores que `dense retrieval`). C'est le choix le plus simple pour des requêtes courtes ; on pourrait aussi multiplier par un facteur de saturation de la requête comme dans BM25 complet (k3).

Documents visités : BM25 ne regarde que les postings des termes de la requête (10 à 16 documents), le cosinus du TP3 compare la requête aux 40 vecteurs.

**Ex4.** Le test passe : D3 1.1150, D4 0.9919, D1 0.7576, D2 0.6740. `rank_bm25` (BM25Okapi) donne d'autres valeurs parce qu'il utilise l'IDF RSJ sans le +1. Avec N=4 et df=2, ln(2.5/2.5)=0, et les IDF négatifs sont remplacés par epsilon x idf moyen. `model` et `vector` ont IDF 0, `information` et `retrieval` ont 0.053. Le classement est complètement différent.

**Ex5.** Avec k1=0, TF_sat = tf/tf = 1 : le score ne dépend plus de tf, c'est l'IDF seul (modèle booléen pondéré). Quand k1 devient grand, tf(k1+1)/(tf+K) ≈ tf : on retrouve le TF brut. Voir `figures/ex5_saturation.png`.

**Ex6.** b=0 rend BM25 insensible à la longueur (K = k1 pour tous les documents, ratio = 1). Le ratio court/long monte à 2.39 pour b=1. Voir `figures/ex6_ratio_b.png`. Un long document mérite un bon score quand il couvre plusieurs aspects du sujet (D31 qui parle de plusieurs modèles). Il ne le mérite pas quand il est long parce qu'il parle de plein d'autres sujets (D30 qui cite blockchain 3 fois au milieu d'une liste d'applications).

**Ex7.** On ne peut pas comparer 0.51 et 3.44 : le cosinus est borné entre 0 et 1, BM25 n'a pas de borne fixe et dépend de l'IDF et du nombre de termes. Ce qui est comparable, c'est l'ordre (rangs, documents communs, Spearman). Les Top-5 ont 4 ou 5 documents communs, Spearman entre 0.987 et 1. Le plus grand changement est D32 pour *boolean retrieval operators* : rang 13 en cosinus, 6 en BM25. D32 est long (26 termes) et contient `retrieval` 3 fois. Le cosinus le pénalise à cause de la norme de son vecteur (beaucoup de termes), BM25 garde le bénéfice des 3 occurrences (saturé, mais quand même plus que tf=1).

**Ex8.** Si on juge à partir du Top-5 d'un modèle, les documents que ce modèle ne trouve pas ne sont jamais jugés pertinents. Le modèle aurait donc un rappel parfait sur des jugements faits pour lui.

## Ex9 - évaluation

| Modèle | P@5 | R@5 | MAP | nDCG@5 |
|---|---|---|---|---|
| Booléen AND | 0.3250 | 0.3378 | 0.3318 | 0.5089 |
| TF-IDF + cosinus | 0.7750 | 0.7640 | 0.8457 | 0.8719 |
| BM25 (1.2 ; 0.75) | 0.7750 | 0.7640 | 0.8339 | 0.8796 |

Pour le booléen les résultats sont dans l'ordre des DocID. Sur Q1 il ne renvoie rien (aucun document n'a les 3 termes).

1. P@5 ne regarde pas l'ordre dans le Top-5. Exemple : grades [1,1,0,0,0] et [0,0,0,1,1] ont tous les deux P@5 = 0.4, mais AP = (1+1)/|Rel| contre (1/4+2/5)/|Rel|.
2. nDCG prend en compte les grades (2 vaut plus que 1) et pénalise un très pertinent placé bas. AP ne voit que pertinent / non pertinent.
3. Q8 *ranking documents by relevance* : TF-IDF 0.697, BM25 0.621. BM25 remonte D35 (évaluation, non pertinent) et D39 parce qu'ils sont longs et contiennent plusieurs termes de la requête, alors que D6 (court, pertinent, juste `ranking`) descend au rang 8.

## Ex10 - k1 et b

Carte de chaleur : `figures/ex10_heatmap.png`. Le MAP augmente avec b (0.78 pour b=0, 0.83-0.84 pour b=0.75 ou 1). k1 change peu de choses car la plupart des documents ont tf=1.

| Configuration | MAP apprentissage (Q1-Q5) | MAP test (Q6-Q8) |
|---|---|---|
| Défaut (1.2 ; 0.75) | 0.9125 | 0.7028 |
| Meilleur trouvé (1.6 ; 1) | 0.9143 | 0.7045 |

Le meilleur couple en apprentissage n'est pas le meilleur en test (sur le test seul ce serait k1=0.8, b=1). Régler et évaluer sur les mêmes requêtes donne un résultat trop optimiste : on choisit les paramètres qui collent à ces requêtes précises. Un gain de 0.002 de MAP sur 8 requêtes ne veut rien dire, une seule requête qui change d'un rang suffit à le faire.

## Ex11 - pseudo-relevance feedback

MAP sans expansion 0.8339, avec expansion 0.8509. L'expansion aide sur Q6 *search engine evaluation* (0.69 -> 0.83) : les termes ajoutés `precision`, `recall`, `judgments` ramènent D25 et D35. Elle dégrade Q8 (0.62 -> 0.59) et Q1 : les 3 premiers documents contiennent `bm25`, `function`, `according`, `judgments` qui tirent la requête vers d'autres sujets (query drift). C'est la même idée que voiture / automobile : l'expansion ajoute des mots que l'utilisateur n'a pas écrits mais qui apparaissent dans les bons documents ; si les premiers documents sont mauvais, on ajoute de mauvais mots.

## Limites observées

- corpus petit et phrases courtes : tf=1 presque partout, k1 a peu d'effet ;
- pas de stemming : `engine` / `engines`, `index` / `indexes` ne se rencontrent pas ;
- 8 requêtes et des jugements faits par une seule personne, les écarts entre TF-IDF et BM25 ne sont pas significatifs.
