# TP2 - Index inversé (suite)

Lancer sur le jeu de base :

```
python tp2.py
```

Sur un autre jeu de données :

```
python tp2.py jeux/informatique.txt
python tp2.py jeux/sante.txt
python tp2.py jeux/football.txt
python generer.py 5000
python tp2.py jeux/grand.txt
```

Le fichier peut être au format `doc1: texte` ou `doc1<TAB>texte`. Les identifiants sont convertis en entiers (doc4 -> 4).

Pour chaque jeu le script affiche l'index, lance 4 tests automatiques (termes fréquents, terme rare, terme inexistant) puis demande deux termes à l'utilisateur.

Exemple : `maison` et `belle` donne `Intersection : [2, 4]`.

## Jeux de données

- `documents.txt` : maisons / jardins (12 documents)
- `jeux/informatique.txt` : programmation, réseau, bases de données (15 documents)
- `jeux/sante.txt` : santé, sport, alimentation (14 documents)
- `jeux/football.txt` : football tunisien (16 documents)
- `jeux/grand.txt` : généré par `generer.py`, 5000 documents avec des termes très fréquents et deux termes rares (`chateau`, `phare`)

## Complexité

- Construction de l'index : O(T) avec T le nombre total de mots. Les documents sont parcourus dans l'ordre des id, donc les listes sont déjà triées, pas besoin de les trier.
- Intersection : on avance i ou j à chaque tour, au plus n1 + n2 tours, donc O(n1 + n2).
- Avec les sauts (√n) : toujours O(n1 + n2) au pire, mais quand on saute on évite √n comparaisons d'un coup.

## Résultat sur le grand jeu

| Requête | sans sauts | avec sauts |
|---|---|---|
| chat (1329) AND arbre (1318) | 2408 | 2470 |
| chat (1329) AND phare (22) | 1319 | 674 |
| maison (1291) AND phare (22) | 1269 | 641 |

Sur les petits jeux les sauts ne servent à rien (listes de 2 à 6 éléments, √n vaut 1 ou 2). Sur le grand jeu, avec un terme rare, on divise le nombre de comparaisons par 2. Avec deux termes fréquents c'est même un peu pire, à cause des tests de saut en plus.
