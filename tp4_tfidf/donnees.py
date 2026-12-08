"""Chargement des fichiers : documents, requetes et jugements de pertinence (qrels)."""
import csv
import os

NOMS_ID = ("id", "doc_id", "docid", "query_id", "queryid", "qid")
NOMS_TEXTE = ("text", "texte")


def separateur(chemin):
    """.tsv -> tabulation, .csv (ou autre) -> virgule."""
    if os.path.splitext(chemin)[1].lower() == ".tsv":
        return "\t"
    return ","


def lire_lignes(chemin):
    """Lit un fichier CSV/TSV avec le module csv (gere les guillemets)."""
    with open(chemin, encoding="utf-8", newline="") as f:
        lecteur = csv.reader(f, delimiter=separateur(chemin))
        return [ligne for ligne in lecteur if ligne and any(c.strip() for c in ligne)]


def charger_id_texte(chemin):
    """Fichier a deux colonnes (identifiant, texte), avec ou sans en-tete.

    Si la premiere ligne est un en-tete (id/doc_id/query_id... et text/texte),
    on l'utilise pour trouver les colonnes. Sinon : colonne 0 = id, le reste = texte
    (si le texte contient des virgules sans guillemets, on recolle les morceaux).
    """
    lignes = lire_lignes(chemin)
    resultat = {}
    if not lignes:
        return resultat

    entete = [c.strip().lower() for c in lignes[0]]
    col_id, col_texte = 0, None
    if entete[0] in NOMS_ID or any(c in NOMS_TEXTE for c in entete):
        for i, c in enumerate(entete):
            if c in NOMS_ID:
                col_id = i
            if c in NOMS_TEXTE:
                col_texte = i
        lignes = lignes[1:]

    sep = separateur(chemin)
    for ligne in lignes:
        identifiant = ligne[col_id].strip()
        if col_texte is not None:
            texte = ligne[col_texte]
        else:
            texte = sep.join(ligne[1:])
        resultat[identifiant] = texte.strip()
    return resultat


def charger_documents(chemin):
    """{doc_id: texte}"""
    return charger_id_texte(chemin)


def charger_requetes(chemin):
    """{query_id: texte}"""
    return charger_id_texte(chemin)


def charger_qrels(chemin):
    """{query_id: {doc_id: grade}}

    Formats acceptes :
      - TREC : "q1 0 D4 3" (espaces ou tabulations)
      - CSV/TSV : query_id, doc_id, grade (avec ou sans en-tete)
    Grade >= 1 = pertinent, 0 = non pertinent.
    """
    if os.path.splitext(chemin)[1].lower() == ".csv":
        lignes = lire_lignes(chemin)
    else:
        with open(chemin, encoding="utf-8") as f:
            lignes = [l.split() for l in f if l.strip()]

    qrels = {}
    for ligne in lignes:
        champs = [c.strip() for c in ligne]
        if len(champs) == 4:            # format TREC : q 0 doc grade
            q, doc, grade = champs[0], champs[2], champs[3]
        elif len(champs) == 3:          # query_id, doc_id, grade
            q, doc, grade = champs
        else:
            continue
        try:
            grade = int(grade)
        except ValueError:              # ligne d'en-tete
            continue
        qrels.setdefault(q, {})[doc] = grade
    return qrels
