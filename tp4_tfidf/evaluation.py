"""Mesures d'evaluation (chapitre 3).

Conventions :
  - classement : liste de doc_id dans l'ordre renvoye par le moteur (rang 1 en premier)
  - qrels_q    : {doc_id: grade} pour UNE requete ; grade >= 1 = pertinent
  - |R|        : nombre total de documents pertinents dans les qrels de la requete
Toutes les divisions par zero renvoient 0.
"""
import math


def pertinents(qrels_q):
    """Ensemble des documents pertinents (grade >= 1)."""
    return {d for d, g in qrels_q.items() if g >= 1}


def diviser(a, b):
    return a / b if b != 0 else 0.0


# ---------- mesures ensemblistes ----------

def precision(renvoyes, pertinents_set):
    """P = |renvoyes inter pertinents| / |renvoyes|"""
    renvoyes = set(renvoyes)
    return diviser(len(renvoyes & set(pertinents_set)), len(renvoyes))


def rappel(renvoyes, pertinents_set):
    """R = |renvoyes inter pertinents| / |pertinents|"""
    renvoyes = set(renvoyes)
    return diviser(len(renvoyes & set(pertinents_set)), len(pertinents_set))


def f_mesure(p, r, beta=1.0):
    """F_beta = (1 + beta^2) P R / (beta^2 P + R)
    beta = 1 : F1 ; beta = 2 : F2 (favorise le rappel) ; beta = 0.5 : F0.5 (favorise la precision)"""
    b2 = beta * beta
    return diviser((1 + b2) * p * r, b2 * p + r)


# ---------- mesures sur un classement ----------

def precision_at_k(classement, qrels_q, k):
    """P@k = nombre de pertinents dans le top k / k"""
    rel = pertinents(qrels_q)
    return diviser(sum(1 for d in classement[:k] if d in rel), k)


def rappel_at_k(classement, qrels_q, k):
    """R@k = nombre de pertinents dans le top k / |R|"""
    rel = pertinents(qrels_q)
    return diviser(sum(1 for d in classement[:k] if d in rel), len(rel))


def r_precision(classement, qrels_q):
    """R-precision = P@|R|"""
    return precision_at_k(classement, qrels_q, len(pertinents(qrels_q)))


def average_precision(classement, qrels_q):
    """AP = (somme des P@k aux rangs k ou le document est pertinent) / |R|
    Un pertinent jamais renvoye compte pour 0."""
    rel = pertinents(qrels_q)
    trouves = 0
    somme = 0.0
    for k, d in enumerate(classement, 1):
        if d in rel:
            trouves += 1
            somme += trouves / k
    return diviser(somme, len(rel))


def reciprocal_rank(classement, qrels_q, k=None):
    """RR = 1 / rang du premier pertinent ; 0 si aucun pertinent (dans le top k si k est donne)."""
    rel = pertinents(qrels_q)
    liste = classement if k is None else classement[:k]
    for rang, d in enumerate(liste, 1):
        if d in rel:
            return 1.0 / rang
    return 0.0


def dcg_at_k(classement, qrels_q, k):
    """DCG@k = somme_{i=1..k} rel_i / log2(i + 1), rel_i = grade du document au rang i."""
    dcg = 0.0
    for i, d in enumerate(classement[:k], 1):
        dcg += qrels_q.get(d, 0) / math.log2(i + 1)
    return dcg


def ndcg_at_k(classement, qrels_q, k):
    """nDCG@k = DCG@k / IDCG@k ; IDCG = DCG du classement ideal (tous les grades des qrels tries)."""
    grades_ideaux = sorted((g for g in qrels_q.values() if g > 0), reverse=True)
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(grades_ideaux[:k], 1))
    return diviser(dcg_at_k(classement, qrels_q, k), idcg)


NIVEAUX_RAPPEL = [i / 10 for i in range(11)]  # 0.0, 0.1, ..., 1.0


def courbe_interpolee(classement, qrels_q):
    """Precision interpolee sur 11 niveaux de rappel :
    P_interp(r) = max des P(r') pour r' >= r (0 s'il n'y en a pas)."""
    rel = pertinents(qrels_q)
    if not rel:
        return [0.0] * 11
    points = []  # (rappel, precision) a chaque rang ou on trouve un pertinent
    trouves = 0
    for k, d in enumerate(classement, 1):
        if d in rel:
            trouves += 1
            points.append((trouves / len(rel), trouves / k))
    courbe = []
    for niveau in NIVEAUX_RAPPEL:
        candidats = [p for r, p in points if r >= niveau - 1e-9]
        courbe.append(max(candidats) if candidats else 0.0)
    return courbe


def moyenne_courbe(courbe):
    """Precision moyenne interpolee sur 11 points."""
    return diviser(sum(courbe), len(courbe))


# ---------- moyennes sur plusieurs requetes ----------

def moyenne(valeurs):
    valeurs = list(valeurs)
    return diviser(sum(valeurs), len(valeurs))


def mean_average_precision(liste_ap):
    """MAP = moyenne des AP de chaque requete."""
    return moyenne(liste_ap)


def mean_reciprocal_rank(liste_rr):
    """MRR = moyenne des RR de chaque requete."""
    return moyenne(liste_rr)


def courbe_moyenne(courbes):
    """Moyenne point par point des courbes interpolees."""
    if not courbes:
        return [0.0] * 11
    return [moyenne(c[i] for c in courbes) for i in range(11)]


def evaluer_requete(classement, qrels_q, k=10):
    """Toutes les mesures d'une requete dans un dictionnaire."""
    p_k = precision_at_k(classement, qrels_q, k)
    r_k = rappel_at_k(classement, qrels_q, k)
    return {
        "P@5": precision_at_k(classement, qrels_q, 5),
        f"P@{k}": p_k,
        f"R@{k}": r_k,
        f"F1@{k}": f_mesure(p_k, r_k, 1),
        "R-prec": r_precision(classement, qrels_q),
        "AP": average_precision(classement, qrels_q),
        "RR": reciprocal_rank(classement, qrels_q),
        "nDCG@5": ndcg_at_k(classement, qrels_q, 5),
        f"nDCG@{k}": ndcg_at_k(classement, qrels_q, k),
    }


def evaluer_moteur(moteur, requetes, qrels, k=10):
    """Evalue le moteur sur toutes les requetes presentes dans les qrels.
    Renvoie (resultats par requete, moyennes, courbe interpolee moyenne).
    AP, RR et la courbe sont calcules sur le classement complet (tous les scores > 0)."""
    par_requete = {}
    courbes = []
    for q_id, texte in requetes.items():
        if q_id not in qrels or not pertinents(qrels[q_id]):
            continue  # |R| = 0 : la requete ne peut pas etre evaluee
        classement = [d for d, _ in moteur.search(texte, None)]
        par_requete[q_id] = evaluer_requete(classement, qrels[q_id], k)
        courbes.append(courbe_interpolee(classement, qrels[q_id]))

    mesures = par_requete.values()
    moyennes = {
        "MAP": mean_average_precision(m["AP"] for m in mesures),
        "MRR": mean_reciprocal_rank(m["RR"] for m in mesures),
        f"nDCG@{k} moyen": moyenne(m[f"nDCG@{k}"] for m in mesures),
        f"P@{k} moyen": moyenne(m[f"P@{k}"] for m in mesures),
    }
    return par_requete, moyennes, courbe_moyenne(courbes)
