# TP5 - Saturation de TF dans BM25

```
python partie_a.py   # A2 a A5, figure a3_saturation.png
python partie_b.py   # B2 a B5
```

## Vidéo

- Quand un mot est répété, le score augmente de moins en moins et finit par plafonner (k1 + 1).
- Le paramètre qui contrôle ça est k1.
- Le défaut de TF-IDF corrigé : le TF qui grandit sans limite, donc le bourrage de mots-clés qui marche.

## Partie A

**A2** (k1 = 1.2, borne = 2.2)

| tf | TF saturé | gain | % de la borne |
|---|---|---|---|
| 1 | 1.0000 | +1.0000 | 45.5 |
| 2 | 1.3750 | +0.3750 | 62.5 |
| 3 | 1.5714 | +0.1964 | 71.4 |
| 5 | 1.7742 | +0.2028 | 80.6 |
| 10 | 1.9643 | +0.1901 | 89.3 |
| 20 | 2.0755 | +0.1112 | 94.3 |
| 50 | 2.1484 | +0.0730 | 97.7 |

Le gain entre 3 et 5 ou 5 et 10 paraît plus grand parce qu'on saute plusieurs valeurs de tf d'un coup ; par occurrence il diminue toujours.

**A3** La courbe k1 = 0.5 ressemble le plus au booléen (elle plafonne presque tout de suite à 1.5). k1 = 10 ressemble le plus au TF brut. Quand k1 -> 0, TF_sat = tf/tf = 1 pour tout tf ≥ 1 : on vérifie avec k1 = 0.01, les valeurs restent entre 1.000 et 1.0097.

**A4** On cherche tf tel que tf(k1+1)/(tf+K) = p(k1+1), donc tf = p(tf+K), tf(1-p) = pK, tf = K·p/(1-p). Pour p = 0.5 on obtient tf = K. Vérification avec k1 = 1.2 : p = 0.5 -> tf = 1.2 -> TF_sat = 1.1 = 0.5 x 2.2 ; p = 0.9 -> tf = 10.8 -> TF_sat = 1.98 = 0.9 x 2.2.

**A5** Avec tf = 3 : document court (|D| = 50) K = 0.75, TF_sat = 1.76 (80 % de la borne) ; document long (|D| = 200) K = 2.1, TF_sat = 1.29 (58.8 %). La saturation arrive plus vite dans le document court. C'est logique : 3 occurrences dans 50 mots, c'est une plus grande proportion du document que 3 dans 200 mots.

## Partie B

**B2** avgdl = 17.8, les deux termes ont df = 2, IDF classique 0.3979, IDF BM25 0.8755.

| Doc | TF-IDF | BM25 |
|---|---|---|
| D1 (spam) | 7.9588 | 1.8075 |
| D2 | 1.5918 | 2.2247 |
| D3 | 0.3979 | 0.9132 |
| D4, D5 | 0 | 0 |

TF-IDF (tf brut x log10(N/df)) met le spam D1 en tête, 5 fois devant D2. BM25 met D2 en tête, ce qui correspond au jugement humain : D2 parle des deux termes de la requête.

**B3** Avec b = 0.75, le spam repasse devant D2 à partir de k1 ≈ 2 (le seuil exact trouvé par dichotomie est 1.999 ; à k1 = 2 on a 2.3677 contre 2.3671). Plus k1 est grand, plus la courbe de la partie A ressemble au TF brut, et les 20 répétitions recommencent à compter.

**B4**

| n | avgdl | score D1 | borne IDF x 2.2 | score D2 |
|---|---|---|---|---|
| 1 | 14.0 | 1.4118 | 1.9260 | 2.0389 |
| 5 | 14.8 | 1.7184 | 1.9260 | 2.0830 |
| 20 | 17.8 | 1.8075 | 1.9260 | 2.2247 |
| 100 | 33.8 | 1.8706 | 1.9260 | 2.6453 |
| 1000 | 213.8 | 1.9174 | 1.9260 | 3.2143 |

Le score de D1 ne dépasse jamais la borne 1.926, même avec 1000 répétitions. Le score de D2 augmente alors que D2 n'a pas changé : le spam fait monter avgdl, donc D2 paraît plus court par rapport à la moyenne, son K_D baisse et sa composante TF augmente.

**B5** Seuil de k1 pour que D1 passe devant D2 : 2.5 avec b = 0, 2.0 avec b = 0.75, 1.87 avec b = 1. L'effet de b est plus faible que celui de k1 sur ce corpus : les longueurs sont proches (15 à 23 mots), donc |D|/avgdl reste proche de 1 et b change peu K_D. k1 agit directement sur la saturation, et c'est la saturation qui décide ici (tf = 20 contre tf = 2).
