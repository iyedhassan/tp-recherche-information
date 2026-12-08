"""Tests des mesures sur les exemples corriges du cours (classements donnes).
Lancement : python -m unittest -v test_evaluation
"""
import os
import tempfile
import unittest

from evaluation import (precision, rappel, f_mesure, precision_at_k, rappel_at_k, r_precision,
                        average_precision, reciprocal_rank, dcg_at_k, ndcg_at_k,
                        courbe_interpolee, moyenne_courbe, mean_average_precision,
                        mean_reciprocal_rank)
from donnees import charger_documents, charger_qrels

TOL = 3  # assertAlmostEqual(places=3) -> tolerance ~1e-3


def classement_avec_pertinents(rangs, n, nb_pertinents):
    """Fabrique un classement de n documents ou les documents aux 'rangs' sont pertinents.
    qrels : nb_pertinents documents pertinents au total (certains peuvent ne pas etre renvoyes)."""
    classement = [f"N{i}" for i in range(1, n + 1)]
    qrels = {}
    for j, r in enumerate(rangs):
        classement[r - 1] = f"P{j}"
        qrels[f"P{j}"] = 1
    for j in range(len(rangs), nb_pertinents):
        qrels[f"P{j}"] = 1  # pertinent jamais renvoye
    return classement, qrels


class TestPrecisionRappelK(unittest.TestCase):
    qrels_q1 = {"D4": 3, "D2": 2, "D7": 2, "D9": 1}

    def test_classement_1(self):
        c = ["D3", "D4", "D1", "D7", "D6"]
        self.assertAlmostEqual(precision_at_k(c, self.qrels_q1, 5), 0.40, TOL)
        self.assertAlmostEqual(rappel_at_k(c, self.qrels_q1, 5), 0.50, TOL)

    def test_classement_2(self):
        c = ["D4", "D2", "D5", "D8", "D7"]
        self.assertAlmostEqual(precision_at_k(c, self.qrels_q1, 5), 0.60, TOL)
        self.assertAlmostEqual(rappel_at_k(c, self.qrels_q1, 5), 0.75, TOL)


class TestAveragePrecision(unittest.TestCase):

    def test_ap_rangs_1_2_5_10(self):
        c, q = classement_avec_pertinents([1, 2, 5, 10], 10, 4)
        self.assertAlmostEqual(average_precision(c, q), 0.750, TOL)

    def test_ap_rangs_2_4_6_9(self):
        c, q = classement_avec_pertinents([2, 4, 6, 9], 10, 4)
        self.assertAlmostEqual(average_precision(c, q), 0.486, TOL)

    def test_map(self):
        self.assertAlmostEqual(mean_average_precision([0.486, 0.750, 0.444]), 0.560, TOL)


class TestFMesure(unittest.TestCase):

    def test_8_renvoyes_3_pertinents_6_au_total(self):
        renvoyes = ["P0", "P1", "P2", "N1", "N2", "N3", "N4", "N5"]
        pertinents = {"P0", "P1", "P2", "P3", "P4", "P5"}
        p = precision(renvoyes, pertinents)
        r = rappel(renvoyes, pertinents)
        self.assertAlmostEqual(p, 0.375, TOL)
        self.assertAlmostEqual(r, 0.50, TOL)
        self.assertAlmostEqual(f_mesure(p, r, 1), 0.429, TOL)
        self.assertAlmostEqual(f_mesure(p, r, 2), 0.469, TOL)
        self.assertAlmostEqual(f_mesure(p, r, 0.5), 0.395, TOL)

    def test_hopital(self):
        renvoyes = [f"P{i}" for i in range(125)] + [f"N{i}" for i in range(125)]  # 250 renvoyes
        pertinents = {f"P{i}" for i in range(150)}                               # 150 pertinents
        p = precision(renvoyes, pertinents)
        r = rappel(renvoyes, pertinents)
        self.assertAlmostEqual(p, 0.50, TOL)
        self.assertAlmostEqual(r, 0.833, TOL)
        self.assertAlmostEqual(f_mesure(p, r, 1), 0.625, TOL)
        self.assertAlmostEqual(f_mesure(p, r, 2), 0.735, TOL)


class TestS1S2(unittest.TestCase):
    # S1 = [P,N,N,N,N], S2 = [N,N,P,P,P], 3 pertinents binaires
    s1, q = classement_avec_pertinents([1], 5, 3)
    s2, _ = classement_avec_pertinents([3, 4, 5], 5, 3)

    def test_ap(self):
        self.assertAlmostEqual(average_precision(self.s1, self.q), 0.333, TOL)
        self.assertAlmostEqual(average_precision(self.s2, self.q), 0.478, TOL)

    def test_rr(self):
        self.assertAlmostEqual(reciprocal_rank(self.s1, self.q), 1.0, TOL)
        self.assertAlmostEqual(reciprocal_rank(self.s2, self.q), 0.333, TOL)
        self.assertAlmostEqual(mean_reciprocal_rank([1.0, 1 / 3]), 0.667, TOL)

    def test_ndcg5(self):
        self.assertAlmostEqual(ndcg_at_k(self.s1, self.q, 5), 0.469, TOL)
        self.assertAlmostEqual(ndcg_at_k(self.s2, self.q, 5), 0.618, TOL)


class TestInterpolation(unittest.TestCase):

    def test_11_points(self):
        c, q = classement_avec_pertinents([1, 2, 5, 10], 10, 4)
        courbe = courbe_interpolee(c, q)
        attendu = [1, 1, 1, 1, 1, 1, 0.6, 0.6, 0.4, 0.4, 0.4]
        for a, b in zip(courbe, attendu):
            self.assertAlmostEqual(a, b, TOL)
        self.assertAlmostEqual(moyenne_courbe(courbe), 0.764, TOL)


class TestAutres(unittest.TestCase):

    def test_dcg_avec_grades(self):
        q = {"D4": 3, "D2": 2, "D7": 2, "D9": 1}
        # 3/log2(2) + 2/log2(3) = 3 + 1.2619
        self.assertAlmostEqual(dcg_at_k(["D4", "D2"], q, 2), 4.262, TOL)
        self.assertAlmostEqual(ndcg_at_k(["D4", "D2", "D7", "D9"], q, 4), 1.0, TOL)

    def test_r_precision(self):
        c, q = classement_avec_pertinents([1, 2, 5, 10], 10, 4)
        self.assertAlmostEqual(r_precision(c, q), 0.5, TOL)  # P@4 = 2/4

    def test_rr_avec_k(self):
        c, q = classement_avec_pertinents([3], 5, 1)
        self.assertEqual(reciprocal_rank(c, q, k=2), 0.0)
        self.assertAlmostEqual(reciprocal_rank(c, q, k=5), 0.333, TOL)

    def test_cas_limites(self):
        vide = {}
        self.assertEqual(precision([], {"D1"}), 0.0)          # rien renvoye
        self.assertEqual(rappel(["D1"], set()), 0.0)          # |R| = 0
        self.assertEqual(f_mesure(0.0, 0.0), 0.0)
        self.assertEqual(precision_at_k([], {"D1": 1}, 5), 0.0)  # requete sans resultat
        self.assertEqual(average_precision([], {"D1": 1}), 0.0)
        self.assertEqual(average_precision(["D1"], vide), 0.0)
        self.assertEqual(ndcg_at_k(["D1"], vide, 5), 0.0)
        self.assertEqual(reciprocal_rank([], {"D1": 1}), 0.0)
        self.assertEqual(courbe_interpolee(["D1"], vide), [0.0] * 11)
        self.assertEqual(mean_average_precision([]), 0.0)


class TestChargement(unittest.TestCase):

    def ecrire(self, nom, contenu):
        chemin = os.path.join(self.dossier.name, nom)
        with open(chemin, "w", encoding="utf-8", newline="") as f:
            f.write(contenu)
        return chemin

    def setUp(self):
        self.dossier = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.dossier.cleanup()

    def test_csv_avec_entete_et_guillemets(self):
        c = self.ecrire("d.csv", 'texte,doc_id\n"hello, world",D1\nsimple,D2\n')
        self.assertEqual(charger_documents(c), {"D1": "hello, world", "D2": "simple"})

    def test_csv_sans_entete_virgules(self):
        c = self.ecrire("d.csv", "D1,un texte, avec virgule\n")
        self.assertEqual(charger_documents(c), {"D1": "un texte, avec virgule"})

    def test_qrels_trec_et_csv(self):
        trec = self.ecrire("q.txt", "q1 0 D4 3\nq1\t0\tD2\t0\n")
        self.assertEqual(charger_qrels(trec), {"q1": {"D4": 3, "D2": 0}})
        csv_ = self.ecrire("q.csv", "query_id,doc_id,grade\nq1,D4,3\n")
        self.assertEqual(charger_qrels(csv_), {"q1": {"D4": 3}})


if __name__ == "__main__":
    unittest.main()
