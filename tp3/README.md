# TP3 - Moteur vectoriel TF-IDF

```
python tp3.py      # exercices 2 a 11
python moteur.py   # exercice 12, moteur interactif
```

Dans le moteur : `:k 3`, `:k 5`, `:k 10` pour changer le nombre de résultats, `:quit` pour sortir. L'index et les vecteurs sont construits une seule fois au lancement.

## Choix de structures

- `index_inverse[terme] = {"df": ..., "postings": {doc: {"tf": ...}}}` : un dictionnaire de postings permet de mettre à jour tf en O(1) pendant la construction.
- vocabulaire = clés de l'index triées, ça fixe l'ordre des composantes des vecteurs.
- les vecteurs documents sont calculés une seule fois (`construire_vecteurs`) puis réutilisés pour chaque requête.

## Réponses aux questions

**Ex1 - corpus proche thématiquement.** Si les documents parlent de sujets très différents, un seul mot suffit à trouver le bon document et tous les modèles donnent le même résultat. Avec des documents qui partagent beaucoup de mots (retrieval, documents, search...), les poids et le score font vraiment la différence dans le classement.

**Ex2 - même pipeline pour documents et requêtes.** Sinon les termes ne correspondent pas : si l'index contient `model` (après stemming) et que la requête garde `models`, le terme de la requête n'existe pas dans le vocabulaire.

**Ex3 - TF vs DF.** TF(t,d) = nombre de fois où t apparaît dans d (local au document). DF(t) = nombre de documents qui contiennent t (global à la collection).

**Ex4 - IDF.** Avec N=25 : `retrieval` et `documents` ont le DF max (9), IDF = 0.4437. Beaucoup de termes ont DF=1 et l'IDF max log10(25) = 1.3979. Un terme rare discrimine mieux : s'il apparaît dans peu de documents, le trouver dans un document dit beaucoup sur ce document. Un terme présent partout n'aide pas à choisir.

**Ex5 - TF vs TF-IDF.** Non. Dans D21, `retrieval` a le plus grand TF (2) mais le plus petit TF-IDF (0.577) parce que son IDF est faible. `sparse`, `exact`... ont TF=1 mais un IDF de 1.398.

**Ex6 - vecteurs creux.** Le vocabulaire fait 108 termes et un document en contient 5 à 10. D1 a 100 composantes nulles sur 108 (D2 : 101, D3 : 104).

**Ex7 - terme hors vocabulaire.** On l'ignore (poids 0), il n'a aucune dimension dans l'espace. Exemple : `quantum retrieval` -> seul `retrieval` compte.

**Ex8 - cosinus.** Proche de 1 : même direction, le document et la requête utilisent les mêmes termes avec des poids proches. Proche de 0 : aucun terme en commun. Si un vecteur est nul on renvoie 0 pour éviter la division par zéro.

## Ex9 - les 5 requêtes

- *information retrieval model* : D23 en premier (seul document avec `retrieval` ET `model`), puis D2 (`model`, IDF élevé) et D6. Les scores sont très proches (0.22-0.26) car beaucoup de documents ont 2 termes sur 3.
- *dense retrieval embeddings* : D8 et D21 contiennent les 3 termes, ils sont bien devant. D21 est plus bas car il est plus long (plus de termes donc plus grande norme).
- *inverted index search* : D11 en premier. D1 et D10 contiennent `inverted` et `search` mais écrivent `indexes`, pas `index` : sans stemming ils perdent un terme.
- *boolean retrieval operators* : D3 contient les 3 termes, score 0.93. Ensuite D13 (`boolean`).
- *term frequency weighting* : D15 en premier. `weighting` n'existe pas dans le corpus du TP3, donc seuls `term` et `frequency` comptent.

## Ex10 - model / models

| Mesure | Sans normalisation | Avec normalisation |
|---|---|---|
| Score du document contenant model (D23) | 0.2626 | 0.2135 |
| Score du document contenant models (D12) | 0.0518 | 0.1897 |
| Rang de D23 | 1 | 5 |
| Rang de D12 | 11 | 6 |

Oui, le prétraitement change le classement. Avec le stemming D12 gagne le terme `model` et passe de 11 à 6. Mais `model` devient aussi plus fréquent (DF plus grand), donc son IDF baisse, et D23 descend du rang 1 au rang 5. D7 (`models`) monte à la première place.

Le stemmer est fait à la main (règles simples sur s, ies, ing, ed), il n'est pas parfait (`used` -> `us`).

## Ex11 - Booléen AND vs vectoriel

| Critère | Booléen AND | Vectoriel TF-IDF |
|---|---|---|
| Document retrouvé / non retrouvé | oui seulement si tous les termes sont présents | oui dès qu'un terme est présent |
| Correspondance partielle | non | oui |
| Score de pertinence | non (0 ou 1) | oui, cosinus entre 0 et 1 |
| Classement des résultats | non, ordre des DocID | oui, par score décroissant |

Avec *information retrieval models*, le AND ne renvoie que D7. D12, D6, D17, D1 contiennent 2 termes sur 3 : le modèle booléen les rejette, le modèle vectoriel les classe juste derrière D7. Donc non, un document avec seulement 2 termes sur 3 n'est pas traité pareil.

## Synthèse - limites de TF-IDF

- le TF augmente sans limite (même avec le log), un document qui répète un mot est favorisé ;
- la normalisation par la longueur passe par le cosinus, ce qui pénalise parfois trop les documents longs ;
- aucun paramètre pour régler ces deux effets.

BM25 corrige ça avec une saturation du TF (k1) et une normalisation de longueur réglable (b).
