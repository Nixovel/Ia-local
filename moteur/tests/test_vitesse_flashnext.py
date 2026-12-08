# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Flash-Next plus rapide en écrivant (décembre 2026) : décodage spéculatif par la tête MTP (architectures/qwen4exp_mtp.py,
vérification exacte modele.Modele.verifier / retenir, lignes_exactes.py) et lecture d'avance des experts de la couche
suivante (lecture_avance.py, cache_experts.ExpertsEnCache.anticiper).

  TestCatalogue        (partout) « mtp-*.gguf » rattaché au modèle de son dossier (champ « mtp »), jamais listé comme
                       un modèle ; d'architecture « <modèle>-mtp » seulement ; le plus petit s'il y en a plusieurs
  TestCandidats        (partout) ordre des experts lus d'avance : rang par rang, jeton par jeton, sans doublon
  TestReglage          (partout) speculation.Reglage : acceptation position par position, jeton seul remesuré
  TestLignesExactes    (créneau puce) gemv et qmv : chaque ligne de T = 2 à 5 lignes AU BIT PRÈS celle de MLX pour une
                       ligne, aux formes de Flash-Next ; mélanges des hyper-connexions compilés ; auto-contrôle
  TestVerification     (créneau puce) miniature qwen4exp (2 couches, GDN puis QSA avec PLE) : verifier(T jetons) donne
                       les logits de T passes d'un jeton AU BIT PRÈS ; retenir(n) rend l'état d'après n jetons (même
                       suite ensuite) ; indexeur clairsemé (BLOCS_MAX = 4) ; avec et sans lecture d'avance
  TestLectureAvance    (créneau puce) places réservées hors du LRU : un expert lu d'avance et demandé entre dans le
                       cache (octets du GGUF), un expert lu d'avance et jamais demandé n'évince rien

Créneau puce (LUMEN_PARITE=…,mlx) : cd moteur && LUMEN_PARITE=mlx .venv/bin/python -m unittest tests.test_vitesse_flashnext
Le vrai modèle : outils/mesure_opti.py exactitude et vitesse (mesures/vitesse-flashnext-*.json).
"""
from __future__ import annotations

import gc
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fabrique  # noqa: E402

AVEC_MLX = importlib.util.find_spec("mlx") is not None
CRENEAU = "mlx" in [n.strip() for n in os.environ.get("LUMEN_PARITE", "").split(",")]


def _annexe(chemin: Path, architecture: str) -> Path:
    """Un petit GGUF annexe (en-tête seulement, un tenseur) d'architecture donnée."""
    return fabrique.ecrire(chemin, {"general.architecture": fabrique.Valeur(fabrique.CHAINE, architecture)},
                           [fabrique.TenseurEcrit("mtp.fc_embedding.weight", (4, 4), "F32",
                                                  np.zeros((4, 4), np.float32).tobytes())])


class TestCatalogue(unittest.TestCase):
    def test_tete_rattachee(self):
        from lumen_moteur import catalogue
        from lumen_moteur.preparation import est_mtp
        self.assertTrue(est_mtp("mtp-q2_0.gguf"))
        self.assertTrue(est_mtp("MTP-Q8_0.gguf"))
        self.assertFalse(est_mtp("modele-mtp.gguf"))
        with tempfile.TemporaryDirectory() as d:
            modele = fabrique.fabriquer("qwen4exp", "F16", d)
            _annexe(Path(d) / "mtp-q8_0.gguf", "qwen4exp-mtp")
            petit = _annexe(Path(d) / "mtp-q2_0.gguf", "qwen4exp-mtp")
            with open(Path(d) / "mtp-q8_0.gguf", "ab") as f:          # le Q8_0 est plus gros
                f.write(b"\0" * 4096)
            _annexe(Path(d) / "mtp-autre.gguf", "llama-mtp")
            fiches = catalogue.lister([d], bibliotheque=False)
            self.assertEqual([f["chemin"] for f in fiches], [str(Path(modele).absolute())])
            self.assertEqual(fiches[0]["mtp"], str(petit.absolute()))
            self.assertEqual(catalogue.decrire(modele)["mtp"], str(petit.absolute()))
            gc.collect()

    def test_vision_rattachee_malgre_la_tete(self):
        """Une tête MTP (même sans « mtp- » dans son nom) ne compte pas comme un second modèle : le fichier de vision
        du dossier reste rattaché au modèle seul."""
        from lumen_moteur import catalogue
        with tempfile.TemporaryDirectory() as d:
            modele = fabrique.fabriquer("qwen4exp", "F16", d)
            vision = _annexe(Path(d) / "mmproj-Qwen3.8-Flash-Next-BF16.gguf", "clip")
            tete = _annexe(Path(d) / "tete-flash.gguf", "qwen4exp-mtp")
            fiches = catalogue.lister([d], bibliotheque=False)
            self.assertEqual(len(fiches), 1)
            self.assertEqual(fiches[0]["vision"], str(vision.absolute()))
            self.assertEqual(fiches[0]["mtp"], str(tete.absolute()))
            gc.collect()

    def test_sans_tete(self):
        from lumen_moteur import catalogue
        with tempfile.TemporaryDirectory() as d:
            modele = fabrique.fabriquer("qwen4exp", "F16", d)
            _annexe(Path(d) / "mtp-q2_0.gguf", "qwen35-mtp")         # tête d'un autre modèle : pas la sienne
            self.assertIsNone(catalogue.decrire(modele)["mtp"])
            gc.collect()


class TestCandidats(unittest.TestCase):
    def test_ordre(self):
        from lumen_moteur.lecture_avance import LectureAvance

        class M:
            experts = None
        la = LectureAvance(M(), rang=3, limite=2, active=True)
        logits = np.array([[0.0, 5.0, 4.0, 3.0, 1.0], [9.0, 5.0, 0.0, 0.0, 8.0]], dtype=np.float32)
        self.assertEqual(la.candidats(logits[:1]), [1, 2, 3])
        self.assertEqual(la.candidats(logits), [1, 0, 2, 4, 3])        # rang 0 : 1, 0 ; rang 1 : 2, 4 ; rang 2 : 3


class TestReglage(unittest.TestCase):
    """speculation.Reglage (décembre 2026) : acceptation position par position, jeton seul remesuré."""

    def _entrainer(self, r, accepte_max: int, tours: int) -> None:
        for n in (0, 0, 1, 1, 2, 2, 3, 3, 4, 4):
            r.noter_pas(0.1) if n == 0 else r.noter(n, min(n, accepte_max), 0.005 * n, 0.1 + 0.03 * n)
        for _ in range(tours):
            r.noter(4, accepte_max, 0.02, 0.22)

    def test_par_position(self):
        """Le premier jeton du brouillon toujours accepté, le deuxième jamais : un seul jeton de brouillon (une α
        commune, ≈ 0,5, en aurait pris plus)."""
        from lumen_moteur import speculation
        r = speculation.Reglage()
        self._entrainer(r, 1, 30)
        self.assertGreater(r.alpha_position(1), 0.9)
        self.assertLess(r.alpha_position(2), 0.2)
        self.assertEqual(r.choisir(), 1)

    def test_debut_requete(self):
        """Chaque requête remesure une fois le jeton seul puis chaque taille, avant de choisir."""
        from lumen_moteur import speculation
        r = speculation.Reglage()
        self._entrainer(r, 4, 10)
        r.debut_requete()
        vus = []
        for _ in range(5):
            vus.append(r.choisir())
            r.noter_pas(0.1) if vus[-1] == 0 else r.noter(vus[-1], vus[-1], 0.005 * vus[-1], 0.1 + 0.03 * vus[-1])
        self.assertEqual(vus, [0, 1, 2, 3, 4])

    def test_jeton_seul_remesure(self):
        from lumen_moteur import speculation
        r = speculation.Reglage()
        self._entrainer(r, 4, speculation.REFRAIS)
        self.assertEqual(r.choisir(), 0)                        # un jeton seul, pour remesurer son temps
        r.noter_pas(0.1)
        self.assertEqual(r.choisir(), 4)


@unittest.skipUnless(AVEC_MLX and CRENEAU, "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class TestLignesExactes(unittest.TestCase):
    def test_disponible(self):
        from lumen_moteur import lignes_exactes as E
        self.assertIsNone(E.disponible())

    def test_gemv_qmv_au_bit_pres(self):
        import mlx.core as mx
        from lumen_moteur import lignes_exactes as E
        cle = mx.random.key(7)
        for dtype in (mx.float16, mx.float32):
            for N, K in E.FORMES_GEMV + ((4, 2560), (256, 2560), (2560, 256), (200, 2560)):
                k1, k2, cle = mx.random.split(cle, 3)
                W = (mx.random.normal((N, K), key=k1) * 0.02).astype(dtype)
                for T in (2, 3, 5):
                    x = mx.random.normal((T, K), key=k2)
                    ref = mx.concatenate([x[t : t + 1].astype(dtype) @ W.T for t in range(T)])
                    self.assertTrue(mx.array_equal(E.gemv(x, W), ref).item(), (N, K, dtype, T))
        for N, K, bits, groupe in E.FORMES_QMV:
            k1, k2, cle = mx.random.split(cle, 3)
            q = mx.quantize((mx.random.normal((N, K), key=k1) * 0.02).astype(mx.float16), group_size=groupe, bits=bits)
            for T in (2, 4, 5):
                x = mx.random.normal((T, K), key=k2).astype(mx.float16)
                ref = mx.concatenate([mx.quantized_matmul(x[t : t + 1], *q, transpose=True, group_size=groupe,
                                                          bits=bits) for t in range(T)])
                self.assertTrue(mx.array_equal(E.qmv(x, *q, groupe, bits), ref).item(), (N, K, bits, T))

    def test_melanges_compiles(self):
        import mlx.core as mx
        from lumen_moteur import lignes_exactes as E
        from lumen_moteur.blocs.hyper import combiner_mix, hc_mix_rapide
        from lumen_moteur.poids import Lineaire
        cle = mx.random.key(3)
        k = mx.random.split(cle, 8)
        lin = lambda n, kk, i: Lineaire(W=(mx.random.normal((n, kk), key=k[i]) * 0.02).astype(mx.float16))  # noqa
        down, up, inj = lin(320, 10240, 0), lin(10240, 320, 1), lin(4, 10240, 2)
        norme = mx.random.normal((10240,), key=k[3]) + 1
        T = 4
        R = mx.random.normal((T, 4, 2560), key=k[4])
        i0 = mx.random.normal((T, 4), key=k[5])
        y = mx.random.normal((T, 2560), key=k[6])
        un = [combiner_mix(R[t : t + 1], i0[t : t + 1], y[t : t + 1], norme, down, up, inj) for t in range(T)]
        un_tete = [hc_mix_rapide(R[t : t + 1], norme, down, up)[0] for t in range(T)]
        with E.mode_exact():
            tout = combiner_mix(R, i0, y, norme, down, up, inj)
            tete = hc_mix_rapide(R, norme, down, up)[0]
        for j in range(3):
            self.assertTrue(mx.array_equal(mx.concatenate([u[j] for u in un]), tout[j]).item(), j)
        self.assertTrue(mx.array_equal(mx.concatenate(un_tete), tete).item())


class _Miniature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lumen_moteur.gguf import ouvrir
        from lumen_moteur.modele import Modele
        cls.d = tempfile.TemporaryDirectory(prefix="lumen-vitesse-", ignore_cleanup_errors=True)
        cls.g = ouvrir(fabrique.fabriquer("qwen4exp", "F16", cls.d.name))
        cls.m = Modele(str(cls.g.fichiers[0]), gguf=ouvrir(cls.g.fichiers[0]), budget_experts_gio=0.5)
        cls.m.charger(lambda *x: None, False)

    @classmethod
    def tearDownClass(cls):
        import mlx.core as mx
        cls.m.experts.fermer()
        cls.m.gguf.fermer()
        mx.clear_cache()
        fabrique.ranger(cls.d, cls.g)


@unittest.skipUnless(AVEC_MLX and CRENEAU, "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class TestVerification(_Miniature):
    def _verifier(self, prompt: int, avance: bool, budget: int | None = None) -> None:
        from lumen_moteur.blocs import qsa
        m = self.m
        ancien = qsa.BLOCS_MAX
        m.lecture_avance.voulue = avance
        try:
            if budget is not None:
                qsa.BLOCS_MAX = budget
            rng = np.random.default_rng(prompt)
            ids = rng.integers(10, 200, prompt).tolist()
            suite = rng.integers(10, 200, 24).tolist()
            e = m.etat_neuf()
            m.avancer(ids, e)
            base = e.copie()
            L = []
            for t in suite:
                L.append(np.array(m.avancer([t], e)[-1]))
            e2 = base.copie()
            j, i = 0, 0
            motif = [(3, 3), (3, 1), (2, 2), (4, 2), (5, 5), (2, 1), (4, 4), (3, 2), (5, 1)]
            while j < len(suite) - 1:
                T, n = motif[i % len(motif)]
                i += 1
                T = min(T, len(suite) - j)
                lv = np.array(m.verifier(suite[j : j + T], e2))
                for r in range(T):
                    np.testing.assert_array_equal(lv[r], L[j + r], f"ligne {r} de la passe à {j}")
                n = min(n, T)
                m.retenir(e2, n)
                self.assertEqual(e2.longueur, e.longueur - len(suite) + j + n)
                self.assertEqual(e2.ids, e.ids[: e2.longueur])
                j += n
            # l'état retenu continue exactement comme la lecture un par un
            a = np.array(m.avancer([7, 8, 9], e2, tous_les_logits=True))
            b = np.array(m.avancer([7, 8, 9], base_suite(m, base, suite[:j]), tous_les_logits=True))
            np.testing.assert_array_equal(a, b)
        finally:
            qsa.BLOCS_MAX = ancien
            m.lecture_avance.voulue = None

    def test_dense(self):
        self._verifier(12, avance=False)

    def test_indexeur_clairseme(self):
        self._verifier(40, avance=False, budget=4)              # l'indexeur sert dès 17 jetons

    def test_avec_lecture_avance(self):
        self._verifier(20, avance=True)

    def test_erreurs(self):
        m = self.m
        e = m.etat_neuf()
        m.avancer([5, 6, 7], e)
        with self.assertRaises(ValueError):
            m.retenir(e, 1)                                     # pas de verifier en cours
        m.verifier([8, 9], e)
        with self.assertRaises(ValueError):
            m.retenir(e, 3)


def base_suite(m, base, ids: list[int]):
    """L'état d'après `ids` lus un par un à partir de base."""
    e = base.copie()
    for t in ids:
        m.avancer([t], e)
    return e


@unittest.skipUnless(AVEC_MLX and CRENEAU, "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class TestLectureAvance(_Miniature):
    def test_places_reservees(self):
        from lumen_moteur.cache_experts import ExpertsEnCache
        ex = ExpertsEnCache(self.m.gguf, 0.5, nb_couches=self.m.nb_couches)
        try:
            c = ex.classes[ex._classe_de[1]]
            self.assertGreater(len(c.avance), 0)
            reserve = len(c.avance)
            self.assertEqual(ex.anticiper(1, [0, 1, 2], limite=2), 2)
            self.assertEqual(ex.anticiper(1, [0, 1, 2], limite=2), 1)          # 0 et 1 déjà en vol : 2 seul
            self.assertEqual(len(ex.ordre()), 0)                              # rien dans le LRU
            places = ex.places_de(1, [0, 3])
            self.assertTrue(ex.en_cache(1, 0) and ex.en_cache(1, 3) and not ex.en_cache(1, 1))
            self.assertEqual(ex.avance["utiles"], 1)
            ex.finir_anticipations()
            self.assertEqual(ex.avance["perdues"] + ex.avance["annulees"], 2)             # 1 et 2, jamais demandés
            self.assertFalse(ex.en_cache(1, 1) or ex.en_cache(1, 2))
            self.assertEqual(len(c.avance), reserve)                          # places réservées rendues
            d = ex.dispositions[1]
            for e, p in zip((0, 3), places):
                t = self.m.gguf.tenseurs["blk.1.ffn_down_exps.weight"]
                n = t.nb_octets // t.dims[2]
                attendu = bytes(self.m.gguf.octets(t.nom)[e * n : (e + 1) * n])
                self.assertEqual(bytes(ex.tranche(p, d.debuts[2], n)), attendu)
        finally:
            ex.fermer()

    def test_jamais_deux_fois_la_meme_place(self):
        """Lectures d'avance prises dans le cache, puis un long prompt (zones reprises puis rendues) : aucune place n'est
        à deux endroits (libre, LRU, réservée), et les places réservées ne sont jamais dans les zones tampon."""
        from lumen_moteur.cache_experts import ExpertsEnCache
        ex = ExpertsEnCache(self.m.gguf, 0.5, nb_couches=self.m.nb_couches)
        try:
            for tour in range(3):
                for l in range(self.m.nb_couches):
                    ex.anticiper(l, [0, 1, 2, 3], limite=4)
                    ex.places_de(l, [0, 1, 2, 3])                     # toutes adoptées : réserves reprises au cache
                ex.finir_anticipations()
                ex.liberer_zones()
                ex.rendre_zones()
                limite = ex.debut_zones // ex.unite
                vues = [p for c in ex.classes for p in c.libres + list(c.lru.values()) + c.avance]
                self.assertEqual(len(vues), len(set(vues)), tour)
                self.assertTrue(all(p < limite for c in ex.classes for p in c.avance))
        finally:
            ex.fermer()


if __name__ == "__main__":
    unittest.main()
