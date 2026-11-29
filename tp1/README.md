# TP1 - Index inversé

Lancer :

```
python tp1.py
```

Le script affiche tous les exercices puis passe en mode interactif (un terme, puis deux termes pour le AND). Entrée vide pour quitter.

## Exercice 2 - recherche naïve

1. Pour une requête on parcourt les N documents, à chaque fois.
2. Avec 10 000 000 de documents on relit tout le texte pour chaque requête : O(N x L) avec L la longueur moyenne d'un document. Ça devient très lent.
3. Oui, 1000 requêtes = 1000 parcours complets de la collection.
4. Un index inversé : on fait le travail une seule fois (construction), ensuite chaque requête va directement à la liste du terme.

Autre problème de la recherche naïve : elle cherche une sous-chaîne, donc `index` trouve aussi `indexe` et `indexation` (voir exercice 6, la naïve renvoie D2, D5, D9 en plus).

## Complexités

| Fonction | Complexité |
|---|---|
| recherche_naive | O(N x L) pour chaque requête |
| construire_index | O(T) avec T le nombre total de tokens, plus le tri des postings O(P log P) |
| rechercher | O(1) en moyenne (accès dictionnaire) |
| intersection | O(n1 + n2), linéaire car les listes sont triées |
| intersection avec skips | O(n1 + n2) au pire, mais beaucoup moins quand une liste est courte |

Remarque : les DocID sont des chaînes ("D1", "D10", "D2"...). Si on trie comme des chaînes, "D10" passe avant "D2" et l'intersection devient fausse. Les postings sont donc triées sur la partie numérique (fonction `num`).

## Exercice 8 - temps mesurés (8 requêtes)

| Nombre de documents | Recherche naïve | Recherche indexée | Construction de l'index |
|---|---|---|---|
| 100 | 0.000165 s | 0.000002 s | 0.0007 s |
| 1 000 | 0.0022 s | 0.000003 s | 0.0056 s |
| 10 000 | 0.0146 s | 0.000005 s | 0.042 s |

La naïve grandit avec N, la recherche indexée reste presque constante. La construction de l'index coûte plus cher qu'une seule recherche naïve, mais elle est faite une seule fois.

(les temps changent un peu à chaque exécution)

## Exercice 9 - skip pointers

Un saut tous les √n éléments. Résultats sur 10 000 documents générés :

| Requête | sans skips | avec skips |
|---|---|---|
| recherche (3930) AND documents (4003) | 6341 | 6423 |
| moteur (4027) AND transactions (55) | 3986 | 2381 |

Les sauts servent quand une liste est beaucoup plus courte que l'autre. Quand les deux listes ont presque la même taille, on ne saute presque jamais et on ajoute juste des comparaisons pour tester les sauts.
