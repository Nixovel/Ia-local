# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Prédiction multi-jetons (MTP, lot M1 de docs/multiplateforme.md) : la tête de qwen35 (architectures/qwen35_mtp.py),
la vérification d'un brouillon (Qwen35.verifier, retenir), le décodage spéculatif du générateur (speculation.py,
generateur.py) et le serveur (/props, draft_num_predict). Miniatures à poids aléatoires (tests/fabrique.py) sur la
référence NumPy ; jamais un vrai modèle.

  TestTete           tête chargée (ou coupée, ou refusée avec la raison) ; brouillon = celui d'une tête écrite ici en
                     float64 (plongement d'abord, état caché après output_norm, cache KV propre, enchaînement) ;
                     cache de la tête identique en un appel, par morceaux ou jeton par jeton ; proposer ne change pas
                     l'état
  TestVerification   verifier puis retenir(n), pour chaque n : état (GDN, caches KV, tête) IDENTIQUE à celui de la
                     lecture des n jetons, logits suivants identiques ; le repli générique d'Architecture aussi
  TestGenerateur     même sortie avec et sans MTP (température 0, et avec échantillonnage à graine égale), avec la vraie
                     tête et avec une tête « oracle »
                     qui propose la bonne suite avec des erreurs (préfixes acceptés de toutes longueurs) ; arrêt et
                     max_tokens exacts ; reprise de conversation ; brouillon coupé ou limité par requête
  TestSpeculation    acceptation déterministe ; avec échantillonnage, loi exacte (chaîne de Markov, tirages comparés à
                     la loi calculée) ; réglage automatique de n (1 à 4, ou sans brouillon quand il ne paie pas)
  TestServeur        /props annonce le MTP ; draft_num_predict lu dans la requête

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_mtp -v
"""
from __future__ import annotations

import gc
import sys
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fabrique  # noqa: E402
from test_arch_qwen35 import _poids, _rms, _sig  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul, speculation  # noqa: E402
from lumen_moteur.architectures import qwen35, qwen35_mtp  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.serveur import Echantillonnage, _brouillon_demande  # noqa: E402

REF = calcul.charger("numpy")
TAILLES = dict(couches=8, rangs=6, tetes=6)
SILENCE = dict(journal=lambda *a: None)


def _np(x) -> np.ndarray:
    return np.asarray(REF.vers_numpy(x), dtype=np.float64)


class _Miniature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dossier = tempfile.TemporaryDirectory(prefix="lumen-mtp-")
        cls.chemin = fabrique.fabriquer("qwen35", "Q8_0", cls._dossier.name, **TAILLES)
        cls.g = ouvrir(cls.chemin)

    @classmethod
    def tearDownClass(cls):
        gc.collect()                                  # architectures et têtes (références croisées) d'abord
        cls.g.fermer()
        cls._dossier.cleanup()

    def arch(self, **plan) -> qwen35.Qwen35:
        plan.setdefault("contexte", 256)
        plan.setdefault("type_kv", "f32")
        self._derniere_arch = A.ouvrir(self.g, REF, A.Plan(**plan))
        return self._derniere_arch

    def ids(self, n: int, graine: int = 3, arch=None) -> list[int]:
        return np.random.default_rng(graine).integers(0, (arch or self.arch()).vocabulaire, n).tolist()

    # comparaisons d'états : tout ce que lit la suite du calcul
    def assertEtatsEgaux(self, a, b, msg=""):
        self.assertEqual((a.longueur, a.ids), (b.longueur, b.ids), msg)
        n = a.longueur
        for l, (ca, cb) in enumerate(zip(a.couches, b.couches)):
            if "S" in ca:
                for cle in ("conv", "S"):
                    np.testing.assert_array_equal(_np(ca[cle]), _np(cb[cle]), f"{msg} couche {l} {cle}")
            else:
                for cle in ("K", "V"):
                    np.testing.assert_array_equal(_np(ca[cle])[:n], _np(cb[cle])[:n], f"{msg} couche {l} {cle}")
        ha, hb = a.extra.get(qwen35_mtp.CLE_H), b.extra.get(qwen35_mtp.CLE_H)
        self.assertEqual(ha is None, hb is None, msg)
        if ha is not None:
            tete = getattr(getattr(self, "_derniere_arch", None), "mtp", None)
            for e in (a, b):                          # lignes de la tête encore en attente (lot O3a) : écrites
                if tete is not None:
                    tete.ecrire_attente(e)
            np.testing.assert_array_equal(_np(ha), _np(hb), f"{msg} h de la tête")
            for cle in ("K", "V"):
                np.testing.assert_array_equal(_np(a.extra[qwen35_mtp.CLE_KV][cle])[: n - 1],
                                              _np(b.extra[qwen35_mtp.CLE_KV][cle])[: n - 1], f"{msg} tête {cle}")


# ---------------------------------------------------------------------------------------------------------------

def tete_a_la_main(g, H: np.ndarray, ids: list[int], suivant: int, n: int) -> list[int]:
    """Brouillon de n jetons écrit ici en float64, sans F : H (N, E) les états cachés du modèle APRÈS output_norm
    pour les N jetons ids ; paires (H[i], ids[i + 1]) en position i, puis (H[N − 1], suivant), puis la sortie de la
    tête (après shared_head_norm) avec le jeton qu'elle vient de proposer."""
    m, a = g.meta, "qwen35."
    E, Hq, Hkv, D = (int(m[a + k]) for k in ("embedding_length", "attention.head_count", "attention.head_count_kv",
                                             "attention.key_length"))
    R, base, eps = int(m[a + "rope.dimension_count"]), float(m[a + "rope.freq_base"]), float(
        m[a + "attention.layer_norm_rms_epsilon"])
    l = int(m[a + "block_count"]) - 1
    w = lambda nom: _poids(g, f"blk.{l}.{nom}")                                  # noqa: E731
    emb = _poids(g, "token_embd.weight")
    tete = _poids(g, "output.weight")
    caches, jetons = [H[i] for i in range(len(ids))], list(ids[1:]) + [suivant]
    sortie = []
    for _ in range(n):
        T = len(jetons)
        e = _rms(emb[jetons], w("nextn.enorm.weight"), eps)
        h = _rms(np.stack(caches[:T]), w("nextn.hnorm.weight"), eps)
        x = np.concatenate([e, h], axis=1) @ w("nextn.eh_proj.weight").T             # plongement d'abord
        hh = _rms(x, w("attn_norm.weight"), eps)
        qg = (hh @ w("attn_q.weight").T).reshape(T, Hq, 2, D)
        q, porte = qg[:, :, 0, :], qg[:, :, 1, :].reshape(T, Hq * D)
        k = (hh @ w("attn_k.weight").T).reshape(T, Hkv, D)
        v = (hh @ w("attn_v.weight").T).reshape(T, Hkv, D)
        q, k = _rms(q, w("attn_q_norm.weight"), eps), _rms(k, w("attn_k_norm.weight"), eps)
        rot = np.exp(1j * np.arange(T)[:, None, None] * base ** (-np.arange(R // 2) * 2.0 / R))
        for u in (q, k):
            c = (u[..., : R // 2] + 1j * u[..., R // 2 : R]) * rot
            u[..., : R // 2], u[..., R // 2 : R] = c.real, c.imag
        o = np.zeros((T, Hq, D))
        futur = np.triu(np.ones((T, T), dtype=bool), 1)
        for t in range(Hq):
            kv = t // (Hq // Hkv)
            s = np.where(futur, -np.inf, q[:, t] @ k[:, kv].T / np.sqrt(D))
            p = np.exp(s - s.max(axis=1, keepdims=True))
            o[:, t] = (p / p.sum(axis=1, keepdims=True)) @ v[:, kv]
        x = x + (o.reshape(T, Hq * D) * _sig(porte)) @ w("attn_output.weight").T
        hh = _rms(x, w("post_attention_norm.weight"), eps)
        pg = hh @ w("ffn_gate.weight").T
        x = x + ((pg * _sig(pg)) * (hh @ w("ffn_up.weight").T)) @ w("ffn_down.weight").T
        mm = _rms(x[-1], w("nextn.shared_head_norm.weight"), eps)
        d = int(np.argmax(tete @ mm))
        sortie.append(d)
        caches.append(mm)
        jetons.append(d)
    return sortie


class TestTete(_Miniature):
    def test_chargee_coupee_refusee(self):
        arch = self.arch()
        self.assertIsInstance(arch.mtp, qwen35_mtp.TeteMTPQwen35)
        self.assertEqual((arch.mtp.couche, arch.mtp.nb_couches, arch.mtp_raison), (8, 1, ""))
        self.assertEqual(arch.crochet_mtp, arch.mtp.lire)
        self.assertTrue(all(getattr(v, "nom", "blk.8.").startswith("blk.8.") for v in arch.mtp.p.values()
                            if hasattr(v, "nom")))
        coupee = self.arch(mtp=False)
        self.assertIsNone(coupee.mtp)
        self.assertIsNone(coupee.crochet_mtp)
        self.assertIn("coupée", coupee.mtp_raison)
        # couche MTP abîmée : le modèle reste servi, sans MTP, avec la raison
        plan = fabrique.planifier("qwen35", "Q8_0", **TAILLES)
        tenseurs = [t for t in plan.tenseurs if t.nom != "blk.8.nextn.eh_proj.weight"]
        with tempfile.TemporaryDirectory() as d:
            g = ouvrir(fabrique.ecrire(Path(d) / "sans-eh.gguf", dict(plan.meta), tenseurs))
            try:
                sans = A.ouvrir(g, REF, A.Plan(contexte=64))
                self.assertIsNone(sans.mtp)
                self.assertIn("blk.8.nextn.eh_proj.weight absent", sans.mtp_raison)
                self.assertEqual(sans.avancer([1, 2, 3], sans.etat_neuf()).shape, (1, sans.vocabulaire))
                sans.fermer()
                del sans
            finally:
                gc.collect()
                g.fermer()

    def test_place_sur_la_carte(self):
        """Lot P3 : F-ggml avec une carte demande au planificateur la place de la tête MTP (preparer_placement) avant
        les poids ; la tête est chargée si elle est sur la carte (ou forcée), coupée sinon quand des couches restent au
        processeur, avec la raison du plan. Faux F : la référence NumPy, vue comme une carte qui prend 4 couches."""
        from lumen_moteur.calcul.ggml.carte import repartir

        class CarteFactice:
            sur_carte = True

            def __init__(self, sur_carte_mtp: bool, couches: int = 4):
                self.voulu, self.sur_carte_mtp, self.couches = None, sur_carte_mtp, couches
                self.repartition = self.choix_carte = None

            def __getattr__(self, nom):
                return getattr(REF, nom)

            def preparer_placement(self, gguf, *, mtp):
                self.voulu = mtp
                self.repartition = repartir(gguf.tenseurs, gguf.meta, 1 << 40, 1 << 40, lambda t: t.nb_octets,
                                            "carte", {"LUMEN_GGML_COUCHES_CARTE": str(self.couches)},
                                            mtp=self.sur_carte_mtp and mtp != "non")

                class Choix:
                    raison_mtp = "raison du plan"
                self.choix_carte = Choix()

        def charger(F, **plan):
            arch = A.ouvrir(self.g, F, A.Plan(contexte=64, type_kv="f32", **plan))
            self.addCleanup(arch.fermer)
            return arch

        F = CarteFactice(sur_carte_mtp=True)
        arch = charger(F)
        self.assertEqual(F.voulu, "auto")
        self.assertTrue(F.repartition.mtp)
        self.assertIsInstance(arch.mtp, qwen35_mtp.TeteMTPQwen35)              # sur la carte : chargée
        F = CarteFactice(sur_carte_mtp=False)
        arch = charger(F)
        self.assertIsNone(arch.mtp)                                            # pas sur la carte, 4 couches au
        self.assertIn("raison du plan", arch.mtp_raison)                       # processeur : coupée par défaut
        self.assertIn("4 couches sur 8", arch.mtp_raison)
        F = CarteFactice(sur_carte_mtp=False)
        arch = charger(F, mtp_force=True)
        self.assertEqual(F.voulu, "oui")
        self.assertIsNotNone(arch.mtp)                                         # --mtp oui : gardée
        F = CarteFactice(sur_carte_mtp=False, couches=8)
        self.assertIsNotNone(charger(F).mtp)                                   # tout sur la carte : gardée
        F = CarteFactice(sur_carte_mtp=True)
        arch = charger(F, mtp=False)
        self.assertEqual((F.voulu, F.repartition.mtp, arch.mtp), ("non", False, None))

    def test_brouillon_contre_la_main(self):
        """proposer = la tête écrite ici en float64 (sur les états cachés que le crochet a vus) : ordre de la
        concaténation, état caché après output_norm, cache KV de la tête, enchaînement sur sa propre sortie."""
        arch = self.arch()
        ids = self.ids(11, graine=8, arch=arch)
        vus = []
        lire = arch.crochet_mtp
        arch.crochet_mtp = lambda x, bout, etat: (vus.append(_np(x)), lire(x, bout, etat))
        etat = arch.etat_neuf()
        arch.avancer(ids, etat)
        arch.crochet_mtp = lire
        X = np.concatenate(vus)
        H = _rms(X, _poids(self.g, "output_norm.weight"), arch.dim.eps)
        np.testing.assert_allclose(_np(etat.extra[qwen35_mtp.CLE_H])[0], H[-1], rtol=1e-5, atol=1e-6)
        for suivant in (5, 77):
            self.assertEqual(arch.mtp.proposer(etat, suivant, 3), tete_a_la_main(self.g, H, ids, suivant, 3))

    def test_cache_de_la_tete_par_morceaux(self):
        """Lignes 0 … n − 2 du cache de la tête et h du dernier jeton : mêmes en un appel, par morceaux de 4 et jeton
        par jeton (la paire qui chevauche deux passes prend le h gardé de la passe d'avant)."""
        arch = self.arch()
        ids = self.ids(10, arch=arch)
        un = arch.etat_neuf()
        arch.avancer(ids, un)
        arch.morceau = 4
        morceaux = arch.etat_neuf()
        arch.avancer(ids, morceaux)
        arch.morceau = qwen35.MORCEAU
        pas = arch.etat_neuf()
        for i in ids:
            arch.avancer([i], pas)
        for e in (un, morceaux, pas):
            arch.mtp.ecrire_attente(e)                # lignes de la tête encore en attente (lot O3a)
        for autre in (morceaux, pas):
            np.testing.assert_allclose(_np(autre.extra[qwen35_mtp.CLE_H]), _np(un.extra[qwen35_mtp.CLE_H]),
                                       rtol=1e-5, atol=1e-6)
            for cle in ("K", "V"):
                np.testing.assert_allclose(_np(autre.extra["mtp_kv"][cle])[:9], _np(un.extra["mtp_kv"][cle])[:9],
                                           rtol=1e-4, atol=1e-5)

    def test_proposer_ne_change_pas_l_etat(self):
        arch = self.arch()
        ids = self.ids(12, arch=arch)
        etat = arch.etat_neuf()
        arch.avancer(ids, etat)
        copie = arch.copier_etat(etat)
        brouillon = arch.mtp.proposer(etat, 9, 4)
        self.assertEqual(len(brouillon), 4)
        self.assertTrue(all(0 <= j < arch.vocabulaire for j in brouillon))
        self.assertEtatsEgaux(etat, copie)
        np.testing.assert_array_equal(arch.avancer([9, 4], etat, tous_les_logits=True),
                                      arch.avancer([9, 4], copie, tous_les_logits=True))
        self.assertEqual(arch.mtp.proposer(etat, 3, 0), [])
        self.assertEqual(arch.mtp.proposer(arch.etat_neuf(), 3, 2), [])           # rien de lu : pas d'état caché


# ---------------------------------------------------------------------------------------------------------------

class TestVerification(_Miniature):
    def test_retenir_chaque_prefixe(self):
        """verifier([s] + brouillon) puis retenir(n) : état identique (bit à bit) à celui de la lecture de ces n
        jetons, et logits suivants identiques, pour n = 1 … 5 ; tout gardé aussi."""
        arch = self.arch()
        prompt = self.ids(9, arch=arch)
        lus = self.ids(5, graine=4, arch=arch)
        for n in range(1, 6):
            for pas_a_pas in (False, True):
                ref = arch.etat_neuf()
                arch.avancer(prompt, ref)
                spec = arch.copier_etat(ref)
                if pas_a_pas:                                      # référence : un jeton à la fois
                    for i in lus[:n]:
                        arch.avancer([i], ref)
                else:
                    arch.avancer(lus[:n], ref)
                logits = arch.verifier(lus, spec)
                self.assertEqual(logits.shape, (5, arch.vocabulaire))
                arch.retenir(spec, n)
                self.assertEtatsEgaux(spec, ref, f"n = {n}, pas à pas {pas_a_pas}")
                suite = [7, 8]
                np.testing.assert_array_equal(arch.avancer(suite, spec, tous_les_logits=True),
                                              arch.avancer(suite, ref, tous_les_logits=True))

    def test_logits_de_verification(self):
        """Les n + 1 logits de verifier sont ceux de la lecture jeton par jeton (même brouillon)."""
        arch = self.arch()
        prompt, lus = self.ids(9, arch=arch), self.ids(4, graine=6, arch=arch)
        a = arch.etat_neuf()
        arch.avancer(prompt, a)
        b = arch.copier_etat(a)
        v = arch.verifier(lus, a)
        arch.retenir(a, 4)
        pas = np.concatenate([arch.avancer([i], b) for i in lus])
        np.testing.assert_allclose(v, pas, rtol=1e-6, atol=1e-6)

    def test_erreurs(self):
        arch = self.arch()
        etat = arch.etat_neuf()
        arch.avancer([1, 2, 3], etat)
        with self.assertRaises(ValueError):
            arch.retenir(etat, 1)                                  # pas de verifier en cours
        arch.verifier([4, 5], etat)
        with self.assertRaises(ValueError):
            arch.retenir(arch.etat_neuf(), 1)                      # pas le même état

    def test_repli_generique(self):
        """Architecture.verifier / retenir (copie avant, puis relecture) : même état que la lecture du préfixe."""
        arch = self.arch()
        prompt, lus = self.ids(8, arch=arch), self.ids(4, graine=9, arch=arch)
        ref = arch.etat_neuf()
        arch.avancer(prompt, ref)
        spec = arch.copier_etat(ref)
        arch.avancer(lus[:2], ref)
        A.Architecture.verifier(arch, lus, spec)
        arch.retenir(spec, 2)                                     # Qwen35.retenir passe au repli générique
        self.assertEtatsEgaux(spec, ref)


# ---------------------------------------------------------------------------------------------------------------

class TeteOracle(A.TeteMTP):
    """Propose la suite connue `vrai` (indexée par la longueur de l'état), en se trompant aux positions de `fautes`."""

    def __init__(self, vrai: list[int], debut: int, fautes: set[int], vocabulaire: int):
        self.vrai, self.debut, self.fautes, self.V = vrai, debut, fautes, vocabulaire
        self.appels: list[int] = []

    def proposer(self, etat, suivant, n=1):
        self.appels.append(n)
        sortie = []
        for j in range(n):
            i = etat.longueur - self.debut + 1 + j               # place, dans la réponse, du jeton proposé
            if i >= len(self.vrai):
                break
            t = self.vrai[i]
            sortie.append((t + 1) % self.V if i in self.fautes else t)
        return sortie


class TestGenerateur(_Miniature):
    def _generer(self, arch, ids, n, ech=None, mtp="auto", arret=(), tete=None):
        gen = GenerateurLumen(arch, "mini", 256, mtp=mtp, **SILENCE)
        if tete is not None:
            vraie, arch.mtp = arch.mtp, tete
        try:
            return list(gen.generer(ids, n, ech or Echantillonnage(temperature=0), set(arret))), gen
        finally:
            if tete is not None:
                arch.mtp = vraie

    def test_meme_sortie_vraie_tete(self):
        arch = self.arch()
        for graine in (1, 2, 3):
            ids = self.ids(7 + graine, graine=graine, arch=arch)
            sans, _ = self._generer(arch, ids, 30, mtp="non")
            avec, gen = self._generer(arch, ids, 30)
            self.assertEqual(avec, sans)
            self.assertGreater(gen.reglage.tours, 5)

    def test_meme_sortie_tete_oracle(self):
        """Une tête qui propose la bonne suite avec des fautes : préfixes acceptés de toutes les longueurs (0 à n),
        tout accepté compris ; la sortie reste celle du décodage jeton par jeton, et les fautes coûtent un tour."""
        arch = self.arch()
        ids = self.ids(9, graine=5, arch=arch)
        vrai, _ = self._generer(arch, ids, 60, mtp="non")
        for fautes in (set(), {3, 4, 9, 17, 18, 19, 30}, set(range(0, 60, 2))):
            oracle = TeteOracle(vrai, len(ids), fautes, arch.vocabulaire)
            avec, gen = self._generer(arch, ids, 60, tete=oracle)
            self.assertEqual(avec, vrai, f"fautes {sorted(fautes)}")
            r = gen.reglage
            if not fautes:
                self.assertEqual(r.acceptes, r.proposes)
                self.assertLess(r.tours, 25)                       # ≥ 2 jetons par tour
            else:
                self.assertLess(r.acceptes, r.proposes)

    def test_arret_et_max_tokens(self):
        arch = self.arch()
        ids = self.ids(9, graine=5, arch=arch)
        vrai, _ = self._generer(arch, ids, 40, mtp="non")
        oracle = TeteOracle(vrai, len(ids), set(), arch.vocabulaire)
        for m in (1, 2, 3, 5, 6, 7, 13):
            avec, _ = self._generer(arch, ids, m, tete=oracle)
            self.assertEqual(avec, vrai[:m])
        arret = vrai[11]                                          # au milieu d'un brouillon accepté
        attendu = vrai[: vrai.index(arret) + 1]
        avec, _ = self._generer(arch, ids, 40, tete=oracle, arret=[arret])
        self.assertEqual(avec, attendu)

    def test_brouillon_par_requete(self):
        arch = self.arch()
        ids = self.ids(9, graine=5, arch=arch)
        vrai, _ = self._generer(arch, ids, 20, mtp="non")
        oracle = TeteOracle(vrai, len(ids), set(), arch.vocabulaire)
        coupe, gen = self._generer(arch, ids, 20, ech=Echantillonnage(temperature=0, brouillon=0), tete=oracle)
        self.assertEqual((coupe, gen.reglage.tours, oracle.appels), (vrai, 0, []))
        un, gen = self._generer(arch, ids, 20, ech=Echantillonnage(temperature=0, brouillon=1), tete=oracle)
        self.assertEqual(un, vrai)
        self.assertEqual(set(oracle.appels), {1})
        oracle.appels.clear()
        _, gen = self._generer(arch, ids, 20, ech=Echantillonnage(temperature=0, brouillon=9), tete=oracle)
        self.assertLessEqual(max(oracle.appels), speculation.N_MAX)
        _, gen = self._generer(arch, ids, 20, mtp="non", tete=oracle)
        self.assertFalse(gen.etat_mtp()["actif"])

    def test_reprise_de_conversation(self):
        """Instantanés de conversation avec la tête : la seconde requête reprend son préfixe, même sortie qu'un
        générateur neuf, avec et sans MTP."""
        arch = self.arch()
        debut = self.ids(1, graine=77, arch=arch)[0]
        r = np.random.default_rng(5)
        tour = lambda n: [debut] + r.integers(0, arch.vocabulaire, n).tolist()       # noqa: E731
        ech = Echantillonnage(temperature=0)
        gen = GenerateurLumen(arch, "mini", 256, debut_reponse=debut, **SILENCE)
        p1 = tour(9) + tour(6) + tour(3)
        r1 = list(gen.generer(p1, 8, ech, set()))
        p2 = p1 + r1 + tour(5) + tour(3)
        r2 = list(gen.generer(p2, 8, ech, set()))
        self.assertGreater(gen.reutilises, 0)
        for mtp in ("auto", "non"):
            neuf = GenerateurLumen(arch, "mini", 256, debut_reponse=debut, mtp=mtp, **SILENCE)
            self.assertEqual(list(neuf.generer(p2, 8, ech, set())), r2, mtp)

    def test_echantillonnage_meme_sortie(self):
        """Avec échantillonnage et une graine : même sortie avec et sans MTP (un tirage par jeton écrit, dans l'ordre),
        avec la vraie tête et avec la tête oracle (brouillons acceptés), et d'une génération à l'autre."""
        arch = self.arch()
        ids = self.ids(9, graine=5, arch=arch)
        for graine in (11, 12):
            ech = Echantillonnage(temperature=0.8, top_k=40, top_p=0.95, graine=graine)
            sans, _ = self._generer(arch, ids, 25, ech=ech, mtp="non")
            avec, _ = self._generer(arch, ids, 25, ech=ech)
            self.assertEqual(avec, sans)
            oracle = TeteOracle(sans, len(ids), {4, 9}, arch.vocabulaire)
            par_oracle, gen = self._generer(arch, ids, 25, ech=ech, tete=oracle)
            self.assertEqual(par_oracle, sans)
            self.assertGreater(gen.reglage.acceptes, 5)


# ---------------------------------------------------------------------------------------------------------------

@dataclass
class _EtatMarkov:
    longueur: int = 0
    ids: list = field(default_factory=list)

    def copie(self):
        return _EtatMarkov(self.longueur, list(self.ids))


class _Markov(A.Architecture):
    """Chaîne de Markov : la loi du jeton suivant ne dépend que du dernier (logits P[t]) ; tête MTP déterministe
    qui suit le plus probable d'une AUTRE chaîne Q (brouillon souvent faux)."""

    def __init__(self, P: np.ndarray, Q: np.ndarray):
        self.P, self.Q = P, Q
        self.vocabulaire = P.shape[0]
        self.contexte_max, self.chemin, self.capacite_max = 10_000, "", 10_000
        mere = self

        class Tete(A.TeteMTP):
            def proposer(self, etat, suivant, n=1):
                sortie, t = [], suivant
                for _ in range(n):
                    t = int(np.argmax(mere.Q[t]))
                    sortie.append(t)
                return sortie
        self.mtp = Tete()

    def charger(self, gguf, F, plan=None):
        pass

    def etat_neuf(self):
        return _EtatMarkov()

    def avancer(self, ids, etat, images=None, *, tous_les_logits=False):
        etat.longueur += len(ids)
        etat.ids.extend(int(i) for i in ids)
        L = self.P[list(ids)].astype(np.float32)
        return L if tous_les_logits else L[-1:]


class TestSpeculation(unittest.TestCase):
    def test_acceptation_deterministe(self):
        ech = Echantillonnage(temperature=0)
        L = np.zeros((4, 6), np.float32)
        L[0, 2] = L[1, 3] = L[2, 1] = L[3, 5] = 1.0
        rng = np.random.default_rng(0)
        self.assertEqual(speculation.accepter(L, [2, 3, 1], ech, rng), ([2, 3, 1], 5))
        self.assertEqual(speculation.accepter(L, [2, 4, 1], ech, rng), ([2], 3))
        self.assertEqual(speculation.accepter(L, [0, 3, 1], ech, rng), ([], 2))
        with self.assertRaises(ValueError):
            speculation.accepter(L, [1], ech, rng)

    def test_distribution_comme_choisir(self):
        from lumen_moteur.generateur import choisir
        z = np.random.default_rng(1).standard_normal(50).astype(np.float32) * 3
        ech = Echantillonnage(temperature=0.7, top_k=10, top_p=0.9)
        c, p = speculation.distribution(z, ech)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
        tires = {choisir(z, ech, np.random.default_rng(g)) for g in range(300)}
        self.assertLessEqual(tires, set(c.tolist()))

    def test_distribution_sans_tout_trier(self):
        """Grand vocabulaire (speculation.meilleurs écarte d'abord presque tout) : le calcul complet, au bit près."""
        r = np.random.default_rng(5)
        for V, k, p in ((248_320, 20, 0.95), (248_320, 1, 1.0), (40_000, 64, 0.5), (3_000, 20, 0.9)):
            z = (r.standard_normal(V) * 3).astype(np.float32)
            if k == 20:
                z[r.integers(0, V, 2_000)] = z.max()                # ex æquo
            ech = Echantillonnage(temperature=0.7, top_k=k, top_p=p)
            c, q = speculation.distribution(z, ech)
            with mock.patch.object(speculation, "meilleurs", lambda logits, k: np.arange(logits.size)):
                _, attendu = speculation.distribution(z, ech)
            np.testing.assert_array_equal(q, attendu)
            np.testing.assert_array_equal(z[c], np.sort(z)[::-1][:len(c)])

    def test_loi_exacte_avec_echantillonnage(self):
        """Échantillonnage spéculatif : les jetons 2 à 4 suivent la loi du tirage jeton par jeton (calculée exactement
        sur la chaîne de Markov), alors que le brouillon suit une autre loi ; écart en variation totale < 0,02 sur
        20 000 tirages, pour les lois de chaque position et du couple (jeton 2, jeton 3)."""
        r = np.random.default_rng(42)
        V = 5
        P = r.standard_normal((V, V)) * 1.5
        Q = r.standard_normal((V, V)) * 1.5
        arch = _Markov(P, Q)
        ech = Echantillonnage(temperature=1.0, top_k=0, top_p=1.0)
        gen = GenerateurLumen(arch, "markov", 10_000, **SILENCE)
        N, n = 20_000, 4
        tirages = np.array([list(gen.generer([0], n, Echantillonnage(1.0, 1.0, 0, g), set())) for g in range(N)])
        self.assertGreater(gen.reglage.acceptes, 0)
        self.assertLess(gen.reglage.acceptes, gen.reglage.proposes)
        Pn = np.exp(P - P.max(1, keepdims=True))
        Pn /= Pn.sum(1, keepdims=True)
        loi = Pn[0]
        for pos in range(n):
            vue = np.bincount(tirages[:, pos], minlength=V) / N
            self.assertLess(0.5 * np.abs(vue - loi).sum(), 0.02, f"position {pos}")
            if pos == 1:
                couple = np.zeros((V, V))
                np.add.at(couple, (tirages[:, 1], tirages[:, 2]), 1.0 / N)
                exact = loi[:, None] * Pn                       # P(t1 = a) · P(t2 = b | a)
                self.assertLess(0.5 * np.abs(couple - exact).sum(), 0.03)
            loi = loi @ Pn
        # le brouillon seul suit bien une autre loi (le test a du sens)
        self.assertGreater(np.abs(np.argmax(P, 1) - np.argmax(Q, 1)).sum(), 0)

    def test_reglage(self):
        """Premiers tours : un jeton seul, puis chaque taille ; ensuite le n le plus rentable d'après les temps mesurés
        et l'acceptation ; sans brouillon quand il ne paie pas, avec un essai tous les REESSAI tours."""
        def tour(r, n, accepte, t_un=0.1, t_b=0.01, pente=0.01):
            if n == 0:
                r.noter_pas(t_un)
            else:
                r.noter(n, min(accepte, n), t_b * n, t_un + pente * n)

        r = speculation.Reglage()
        vus = []
        for _ in range(10):
            vus.append(r.choisir())
            tour(r, vus[-1], 4)
        self.assertEqual(sorted(vus), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
        for _ in range(40):                                       # tout accepté, brouillon bon marché : le plus long
            tour(r, 4, 4)
        self.assertEqual(r.choisir(), 4)
        self.assertEqual((r.choisir(0), r.choisir(1), r.choisir(2)), (0, 1, 2))
        cher = speculation.Reglage()                              # 3 jetons et plus : vérification hors de prix
        for n in (0, 0, 1, 1, 2, 2, 3, 3, 4, 4):
            cher.noter_pas(0.1) if n == 0 else cher.noter(n, 1, 0.005 * n, 0.118 if n == 1 else 0.24 + 0.1 * n)
        for _ in range(30):
            cher.noter(1, 1, 0.005, 0.118)
        self.assertEqual(cher.choisir(), 1)
        lent = speculation.Reglage()                              # tout refusé : jeton par jeton, sauf les réessais
        for n in (0, 0, 1, 1, 2, 2, 3, 3, 4, 4):
            tour(lent, n, 0)
        for _ in range(60):
            tour(lent, 1, 0)
        choix = [lent.choisir() for _ in range(2 * speculation.REESSAI)]
        self.assertEqual(choix.count(0), 2 * speculation.REESSAI - 2)
        self.assertEqual(sorted(set(choix)), [0, 1])
        self.assertLess(lent.alpha, 0.1)
        resume = r.resume()
        self.assertEqual(resume["acceptation"], 1.0)
        self.assertEqual(sorted(resume["ms_verification"]), ["1", "2", "3", "4", "5"])
        self.assertEqual(lent.resume()["tours_sans_brouillon"], 2 * speculation.REESSAI)


# ---------------------------------------------------------------------------------------------------------------

class TestServeur(_Miniature):
    def test_props_et_requete(self):
        from lumen_moteur.gabarit import Gabarit
        from lumen_moteur.serveur import Serveur
        from lumen_moteur.tokeniseur import Tokeniseur
        arch = self.arch()
        gen = GenerateurLumen(arch, "mini", 256, **SILENCE)
        serveur = Serveur(gen, Tokeniseur(self.g.meta), Gabarit(self.g.meta), self.g.meta)
        mtp = serveur.props()["lumen_mtp"]
        self.assertEqual((mtp["disponible"], mtp["actif"], mtp["couches"]), (True, True, 1))
        self.assertIn("1 à 4", mtp["brouillon"])
        coupe = Serveur(GenerateurLumen(arch, "mini", 256, mtp="non", **SILENCE), Tokeniseur(self.g.meta),
                        Gabarit(self.g.meta), self.g.meta).props()["lumen_mtp"]
        self.assertEqual((coupe["disponible"], coupe["actif"]), (True, False))
        sans_tete = GenerateurLumen(self.arch(mtp=False), "mini", 256, **SILENCE).etat_mtp()
        self.assertEqual((sans_tete["disponible"], sans_tete["actif"]), (False, False))
        self.assertIn("coupée", sans_tete["raison"])
        self.assertEqual(_brouillon_demande({}), None)
        self.assertEqual(_brouillon_demande({"draft_num_predict": 4}), 4)
        self.assertEqual(_brouillon_demande({"options": {"draft_num_predict": 0}}), 0)
        self.assertEqual(_brouillon_demande({"speculative.n_max": "3"}), 3)
        with self.assertRaises(ValueError):
            _brouillon_demande({"draft_num_predict": "beaucoup"})
        corps = {"messages": [{"role": "user", "content": "bonjour"}], "max_tokens": 5, "temperature": 0,
                 "draft_num_predict": 0}
        evenements = list(serveur.completer(corps))
        self.assertEqual(evenements[-1]["jetons_sortie"], 5)
        self.assertEqual(gen.reglage.tours, 0)                   # brouillon coupé pour cette requête


if __name__ == "__main__":
    unittest.main()
