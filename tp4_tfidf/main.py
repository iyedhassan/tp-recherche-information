"""Moteur TF-IDF : mode interactif et mode evaluation.

  python main.py                                   # mode interactif
  python main.py --docs documents.tsv --requetes requetes.tsv --qrels qrels.txt --k 10
"""
import argparse
import csv

from donnees import charger_documents, charger_requetes, charger_qrels
from moteur import MoteurTFIDF
from evaluation import evaluer_requete, evaluer_moteur, NIVEAUX_RAPPEL, moyenne_courbe


def colonnes(k):
    return ["P@5", f"P@{k}", f"R@{k}", f"F1@{k}", "AP", "RR", "nDCG@5", f"nDCG@{k}"]


def afficher_tableau(par_requete, moyennes, courbe, k):
    cols = colonnes(k)
    print(f"{'Requete':<9}" + "".join(f"{c:>9}" for c in cols))
    print("-" * (9 + 9 * len(cols)))
    for q_id, m in par_requete.items():
        print(f"{q_id:<9}" + "".join(f"{m[c]:>9.3f}" for c in cols))
    print("-" * (9 + 9 * len(cols)))
    print()
    print("Moyennes sur", len(par_requete), "requetes")
    for nom, v in moyennes.items():
        print(f"  {nom:<16} {v:.3f}")
    print()
    print("Courbe precision-rappel interpolee moyenne (11 points)")
    print(f"  {'Rappel':<8}{'Precision':>10}")
    for r, p in zip(NIVEAUX_RAPPEL, courbe):
        print(f"  {r:<8.1f}{p:>10.3f}  " + "#" * round(p * 40))
    print(f"  moyenne 11 points : {moyenne_courbe(courbe):.3f}")


def exporter_csv(chemin, par_requete, moyennes, k):
    cols = colonnes(k)
    with open(chemin, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + cols)
        for q_id, m in par_requete.items():
            w.writerow([q_id] + [f"{m[c]:.4f}" for c in cols])
        w.writerow([])
        for nom, v in moyennes.items():
            w.writerow([nom, f"{v:.4f}"])


def tracer_courbe(courbe, chemin):
    """PNG seulement si matplotlib est installe."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib absent : pas de PNG)")
        return
    plt.figure(figsize=(5, 4))
    plt.plot(NIVEAUX_RAPPEL, courbe, marker="o")
    plt.xlabel("Rappel")
    plt.ylabel("Precision interpolee")
    plt.title("TF-IDF : courbe precision-rappel moyenne")
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(chemin)
    plt.close()
    print("courbe enregistree dans", chemin)


def mode_evaluation(moteur, requetes, qrels, k):
    par_requete, moyennes, courbe = evaluer_moteur(moteur, requetes, qrels, k)
    ignorees = [q for q in requetes if q not in par_requete]
    if ignorees:
        print("requetes sans document pertinent dans les qrels (ignorees) :", ignorees)
    afficher_tableau(par_requete, moyennes, courbe, k)
    print()
    exporter_csv("resultats.csv", par_requete, moyennes, k)
    print("resultats exportes dans resultats.csv")
    tracer_courbe(courbe, "courbe_pr.png")


def trouver_requete(texte, requetes):
    """Renvoie l'identifiant de la requete si le texte (ou l'id) existe dans le fichier de requetes."""
    for q_id, t in requetes.items():
        if texte == q_id or texte.lower() == t.lower():
            return q_id
    return None


def mode_interactif(moteur, requetes, qrels):
    k = 5
    derniere = None
    print("=" * 50)
    print("   MOTEUR TF-IDF")
    print("=" * 50)
    print("Documents indexes :", moteur.N)
    print("Vocabulaire       :", len(moteur.vocabulaire))
    print("commandes : :k 3 | :k 5 | :k 10 | :eval | :quit")
    if requetes:
        print("on peut aussi taper l'identifiant d'une requete du fichier (ex. q1)")
    print()
    while True:
        try:
            saisie = input("Requete > ").strip()
        except EOFError:
            break
        if saisie == "":
            continue
        if saisie == ":quit":
            break
        if saisie.startswith(":k"):
            morceaux = saisie.split()
            if len(morceaux) == 2 and morceaux[1] in ("3", "5", "10"):
                k = int(morceaux[1])
                print("top-k =", k)
            else:
                print("valeurs possibles : 3, 5 ou 10")
            continue
        if saisie == ":eval":
            if derniere is None:
                print("tapez d'abord une requete")
                continue
            q_id = trouver_requete(derniere, requetes)
            if q_id is None or q_id not in qrels:
                print("cette requete n'existe pas dans les qrels")
                continue
            classement = [d for d, _ in moteur.search(requetes[q_id], None)]
            print(f"mesures pour {q_id} ({requetes[q_id]}) :")
            for nom, v in evaluer_requete(classement, qrels[q_id], 10).items():
                print(f"  {nom:<8} {v:.3f}")
            continue

        derniere = saisie
        q_id = trouver_requete(saisie, requetes)
        texte = requetes[q_id] if q_id else saisie
        if q_id:
            print(f"{q_id} : {texte}")
        resultats = moteur.search(texte, k)
        if not resultats:
            print("aucun document trouve")
        for r, (doc_id, score) in enumerate(resultats, 1):
            note = ""
            if q_id in qrels:
                note = f"  [grade {qrels[q_id].get(doc_id, 0)}]"
            print(f"{r:>2}. {doc_id:<5} {score:.4f}  {moteur.documents[doc_id]}{note}")
        print("-" * 50)


def main():
    parser = argparse.ArgumentParser(description="Moteur vectoriel TF-IDF et evaluation")
    parser.add_argument("--docs", default="documents.tsv")
    parser.add_argument("--requetes", default=None)
    parser.add_argument("--qrels", default=None)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--interactif", action="store_true",
                        help="forcer le mode interactif meme si --qrels est donne")
    args = parser.parse_args()

    moteur = MoteurTFIDF(charger_documents(args.docs))
    requetes = charger_requetes(args.requetes) if args.requetes else {}
    qrels = charger_qrels(args.qrels) if args.qrels else {}

    if requetes and qrels and not args.interactif:
        mode_evaluation(moteur, requetes, qrels, args.k)
    else:
        mode_interactif(moteur, requetes, qrels)


if __name__ == "__main__":
    main()
