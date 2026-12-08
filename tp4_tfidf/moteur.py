"""Moteur de recherche vectoriel TF-IDF + cosinus.

On reutilise les fonctions du TP3 (pretraitement, index inverse enrichi,
poids tf et idf). La seule difference : les vecteurs sont stockes sous forme
creuse {terme: poids} avec leur norme, calcules une seule fois a la creation
du moteur, au lieu de listes de la taille du vocabulaire.
"""
import math
import os
import sys

# acces au code du TP3 (ajoute a la fin de sys.path pour ne pas masquer nos modules)
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tp3"))
from tp3 import preprocess, construire_index_enrichi, poids_tf, calculer_idf  # noqa: E402


class MoteurTFIDF:

    def __init__(self, documents, stemming=True):
        self.documents = documents              # {doc_id: texte}
        self.stemming = stemming
        self.N = len(documents)
        # index construit une seule fois : {terme: {"df", "postings": {doc: {"tf"}}}}
        self.index = construire_index_enrichi(documents, stemming)
        self.vocabulaire = sorted(self.index)
        self.idf = {t: calculer_idf(t, self.index, self.N) for t in self.index}
        self.ordre = {doc_id: i for i, doc_id in enumerate(documents)}  # pour departager les egalites
        self.vecteurs, self.normes = self.construire_vecteurs()

    def construire_vecteurs(self):
        """Vecteurs documents creux {terme: (1 + log10 tf) * log10(N/df)} et leurs normes."""
        vecteurs = {doc_id: {} for doc_id in self.documents}
        for terme, info in self.index.items():
            for doc_id, p in info["postings"].items():
                vecteurs[doc_id][terme] = poids_tf(p["tf"]) * self.idf[terme]
        normes = {}
        for doc_id, v in vecteurs.items():
            normes[doc_id] = math.sqrt(sum(w * w for w in v.values()))
        return vecteurs, normes

    def vecteur_requete(self, requete):
        """Meme pipeline et meme ponderation que les documents.
        Les termes hors vocabulaire sont ignores."""
        tf_q = {}
        for t in preprocess(requete, self.stemming):
            if t in self.index:
                tf_q[t] = tf_q.get(t, 0) + 1
        return {t: poids_tf(tf) * self.idf[t] for t, tf in tf_q.items()}

    def cosinus(self, vq, norme_q, doc_id):
        norme_d = self.normes[doc_id]
        if norme_q == 0 or norme_d == 0:
            return 0.0
        vd = self.vecteurs[doc_id]
        produit = sum(w * vd.get(t, 0.0) for t, w in vq.items())
        return produit / (norme_q * norme_d)

    def search(self, requete, k=10):
        """[(doc_id, score)] tries par score decroissant, scores nuls exclus.
        k=None renvoie tous les documents de score > 0."""
        vq = self.vecteur_requete(requete)
        norme_q = math.sqrt(sum(w * w for w in vq.values()))
        # seuls les documents qui partagent un terme avec la requete peuvent avoir un score > 0
        candidats = set()
        for t in vq:
            candidats.update(self.index[t]["postings"])
        resultats = []
        for doc_id in candidats:
            score = self.cosinus(vq, norme_q, doc_id)
            if score > 0:
                resultats.append((doc_id, score))
        resultats.sort(key=lambda x: (-x[1], self.ordre[x[0]]))
        if k is None:
            return resultats
        return resultats[:k]
