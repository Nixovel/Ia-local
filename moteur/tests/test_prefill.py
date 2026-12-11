# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lecture des prompts de Flash-Next plus rapide (décembre 2026, branche opti-prefill ; docs/mlx-et-ssd.md § 13) :

  TestTuiles              noyaux.moe_tuiles (experts d'un segment de prompt calculés par tuiles, chaque expert décodé
                          une fois pour ses jetons) contre une référence float64, formats mélangés (dont ceux de
                          Flash-Next IQ3_XXS), plusieurs largeurs de tuile ; preparer_tuiles couvre chaque paire une fois.
  TestGenerateurPoints    (sans puce) une architecture qui lit un segment d'un trait (points_en_une_passe) : le
                          générateur lui donne les points de sauvegarde au lieu de couper la lecture, et garde les états
                          rendus aux mêmes places qu'avant ; Architecture.avancer_points par défaut = lecture coupée.
  TestUnion               (créneau puce) ExpertsEnCache.lancer_experts / places_experts : seuls les experts demandés
                          sont lus, ceux prédits à tort sont annulés, le cache n'est pas touché, les octets sont justes.
  TestUnePasse            (créneau puce) miniature qwen4exp : avancer_points(ids, points) donne les mêmes logits (aux
                          arrondis près) que la lecture coupée à chaque point, des états aux points qui continuent comme
                          eux, et la lecture couche par couche sert dès NT_MAX + 1 jetons.
"""
import importlib.util
import os
import tempfile
import unittest

import numpy as np

import fabrique
from lumen_moteur.architectures import Architecture
from lumen_moteur.generateur import GenerateurLumen
from lumen_moteur.gguf import TYPES
from lumen_moteur.quants import decoder
from lumen_moteur.serveur import Echantillonnage

AVEC_MLX = importlib.util.find_spec("mlx") is not None
CRENEAU = "mlx" in [n.strip() for n in os.environ.get("LUMEN_PARITE", "").split(",")]
PAR_NOM = {v[0]: (v[1], v[2]) for v in TYPES.values()}


def ecart(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@unittest.skipUnless(AVEC_MLX, "MLX absent")
class TestTuiles(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_preparer_couvre_chaque_paire(self):
        from lumen_moteur import noyaux
        places = self.rng.integers(0, 7, size=(37, 3)).astype(np.int32)
        w = self.rng.random((37, 3)).astype(np.float32)
        for bn in (8, 16, 32):
            t = noyaux.preparer_tuiles(places, w, bn)
            tu = t["tuiles"].reshape(-1, 3)
            self.assertEqual(int(tu[:, 2].sum()), places.size)
            self.assertTrue((tu[:, 2] >= 1).all() and (tu[:, 2] <= bn).all())
            vus = np.zeros(places.size, bool)
            for place, p0, n in tu:
                rangs = t["ordre"][p0 : p0 + n]                        # paires (jeton·k + rang) de la tuile
                self.assertTrue((places.reshape(-1)[rangs] == place).all())
                vus[rangs] = True
            self.assertTrue(vus.all())
            self.assertTrue((t["jetons"] == t["ordre"] // 3).all())
        self.assertEqual(noyaux.largeur_tuile(100, 50), 8)
        self.assertEqual(noyaux.largeur_tuile(3200, 100), 8)
        self.assertEqual(noyaux.largeur_tuile(5000, 100), 16)

    def test_formats_melanges(self):
        """Paires (jeton, expert) d'un segment : plusieurs jetons par expert, nombres inégaux (tuiles incomplètes ou
        plusieurs tuiles par expert), contre le calcul float64 sur les poids décodés et contre moe_experts."""
        import mlx.core as mx

        from lumen_moteur import noyaux
        from test_formats import blocs_aleatoires
        D, F = 2560, 640
        for formats in (("IQ3_S", "IQ3_XXS", "IQ4_NL"), ("IQ2_XXS", "IQ2_S", "Q2_0"), ("Q4_K", "Q6_K", "F16")):
            tailles = [F * D // PAR_NOM[f][0] * PAR_NOM[f][1] for f in formats]
            debuts = (0, tailles[0], tailles[0] + tailles[1])
            disp = noyaux.Disposition(formats, debuts, sum(tailles), D, F)
            self.assertTrue(noyaux.tuiles_possibles(disp))
            n = 5
            arene_np = np.zeros((n, disp.place), np.uint8)
            mats = []
            for e in range(n):
                m = []
                for j, (fmt, (lig, col)) in enumerate(zip(formats, ((F, D), (F, D), (D, F)))):
                    b = blocs_aleatoires(fmt, lig * col // PAR_NOM[fmt][0], self.rng).reshape(-1)
                    arene_np[e, debuts[j] : debuts[j] + b.size] = b
                    m.append(decoder(fmt, b).reshape(lig, col).astype(np.float64))
                mats.append(m)
            arene = mx.array(arene_np)
            T, k = 41, 3
            # expert 0 très demandé (plus d'une tuile), 4 jamais
            places = np.array([[0, 1 + t % 3, 3 - t % 2] if t % 4 else [0, 2, 1] for t in range(T)], np.int32)
            w = self.rng.random((T, k)).astype(np.float32)
            w /= w.sum(1, keepdims=True)
            x = (0.05 * self.rng.standard_normal((T, D))).astype(np.float32)
            ref = np.zeros((T, D))
            for t in range(T):
                for r in range(k):
                    G, U, Dn = mats[places[t, r]]
                    g = G @ x[t]
                    ref[t] += w[t, r] * (Dn @ (g / (1 + np.exp(-g)) * (U @ x[t])))
            paires = np.array(noyaux.moe_experts(mx.array(x), arene, mx.array(places), mx.array(w), disp))
            for bn in (None, 8, 16, 32):
                y = np.array(noyaux.moe_tuiles(mx.array(x), arene, places, w, disp, bn=bn))
                self.assertLess(ecart(y, ref), 1e-5, f"{formats} bn={bn}")
                self.assertLess(ecart(y, paires), 1e-5, f"{formats} bn={bn}")
                # gros segments : tuiles en float16, sommes en float32 (comme l'ancien chemin des longs prompts)
                y16 = np.array(noyaux.moe_tuiles(mx.array(x), arene, places, w, disp, bn=bn, demi=True))
                self.assertLess(ecart(y16, ref), 3e-3, f"{formats} bn={bn} float16")


class _Etat:
    def __init__(self):
        self.longueur, self.ids = 0, []


class _UnePasse(Architecture):
    """Faux modèle qui lit un segment d'un trait (points_en_une_passe) : note les appels."""
    chemin, contexte_max, vocabulaire = "/faux.gguf", 32768, 50
    points_en_une_passe = True

    def __init__(self):
        self.appels = []

    def charger(self, gguf, F, plan=None):
        pass

    def etat_neuf(self):
        return _Etat()

    def copier_etat(self, etat):
        e = _Etat()
        e.longueur, e.ids = etat.longueur, list(etat.ids)
        return e

    def _logits(self, dernier):
        z = np.full((1, 50), -10.0, np.float32)
        z[0, (dernier + 1) % 40] = 5.0
        return z

    def avancer(self, ids, etat, images=None, *, tous_les_logits=False):
        self.appels.append(("avancer", etat.longueur, list(ids)))
        etat.longueur += len(ids)
        etat.ids.extend(ids)
        return self._logits(ids[-1])

    def avancer_points(self, ids, etat, points):
        self.appels.append(("points", etat.longueur, list(ids), list(points)))
        copies = []
        for c in points:
            e = _Etat()
            e.longueur, e.ids = etat.longueur + c, etat.ids + list(ids[:c])
            copies.append(e)
        etat.longueur += len(ids)
        etat.ids.extend(ids)
        return self._logits(ids[-1]), copies


class TestGenerateurPoints(unittest.TestCase):
    DEBUT = 49

    def test_une_seule_lecture_et_memes_instantanes(self):
        m = _UnePasse()
        g = GenerateurLumen(m, "faux", debut_reponse=self.DEBUT, journal=lambda *a: None)
        D = self.DEBUT
        message = list(range(5, 25))                                  # 20 jetons : plus qu'un message « vide »
        prompt = [1, 2, 3, D, *message, D, *message, D, 12]          # consignes | message | message | réponse
        list(g.generer(prompt, 1, Echantillonnage(temperature=0), {39}))
        self.assertEqual(m.appels, [("points", 0, prompt, [3, 45])])         # première et dernière frontière
        self.assertEqual([e.longueur for e in g._socles], [3])                    # fin des consignes : socle
        self.assertEqual([e.longueur for e, _ in g._instantanes], [45])          # début de la réponse
        # Préchauffage de Lumen (dernier message vide) : la frontière d'avant lui aussi, lue d'un trait
        m.appels.clear()
        vide = prompt[:45] + [D, 30, 31, D, 33]
        list(g.generer(vide, 1, Echantillonnage(temperature=0), {39}))
        self.assertEqual(m.appels, [("points", 45, vide[45:], [3])])
        self.assertEqual(sorted(e.longueur for e, _ in g._instantanes), [45, 48])
    def test_par_defaut_lecture_coupee(self):
        """Architecture.avancer_points par défaut : une passe par morceau, une copie à chaque point."""
        class Coupe(_UnePasse):
            points_en_une_passe = False
            avancer_points = Architecture.avancer_points
        m = Coupe()
        e = m.etat_neuf()
        _, copies = m.avancer_points([1, 2, 3, 4, 5], e, [2, 4])
        self.assertEqual([a[2] for a in m.appels], [[1, 2], [3, 4], [5]])
        self.assertEqual([c.longueur for c in copies], [2, 4])
        self.assertEqual(e.longueur, 5)


class _Miniature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lumen_moteur.gguf import ouvrir
        from lumen_moteur.modele import Modele
        cls.d = tempfile.TemporaryDirectory(prefix="lumen-prefill-", ignore_cleanup_errors=True)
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
class TestUnion(_Miniature):
    def test_seuls_les_demandes(self):
        from lumen_moteur.cache_experts import ExpertsEnCache
        ex = ExpertsEnCache(self.m.gguf, 0.5, nb_couches=self.m.nb_couches)
        try:
            self.assertGreaterEqual(ex.zones, 2)
            ex.liberer_zones()                                         # (comme avant un prompt)
            ex.places_de(1, [3])                                       # l'expert 3 de la couche 1 en cache
            avant = ex.ordre()
            self.assertEqual(ex.lancer_experts(1, 1, [0, 1, 3]), 2)    # 3 est en cache : pas relu
            self.assertEqual(ex.lancer_experts(1, 1, [1, 2]), 1)       # 1 déjà lancé
            places = ex.places_experts(1, 1, [1, 2, 3])                # 0 : prédit à tort
            self.assertEqual(places[0], -1)
            self.assertTrue((places[1:] >= 0).all())
            self.assertEqual(ex.prompt["utiles"], 2)                   # 1 et 2
            self.assertEqual(ex.prompt["inutiles"], 1)                 # 0
            self.assertEqual(ex.prompt["urgents"], 0)
            places2 = ex.places_experts(0, 0, [2])                     # rien de lancé : lu en urgence
            self.assertEqual(ex.prompt["urgents"], 1)
            ex.rendre_zones()
            self.assertEqual(ex.ordre(), avant)                        # le cache n'a pas bougé
            d = ex.dispositions[1]
            for e in (1, 2, 3):
                t = self.m.gguf.tenseurs["blk.1.ffn_down_exps.weight"]
                n = t.nb_octets // t.dims[2]
                attendu = bytes(self.m.gguf.octets(t.nom)[e * n : (e + 1) * n])
                self.assertEqual(bytes(ex.tranche(int(places[e]), d.debuts[2], n)), attendu, e)
            self.assertGreaterEqual(places2[2], 0)
        finally:
            ex.fermer()


    def test_mode_cache(self):
        """lancer_cache / places_cache : l'union lue dans le cache, au bout froid, protégée le temps de sa couche ; un
        expert prédit à tort et pas encore lu rend sa place ; les zones restent prêtées au cache."""
        from lumen_moteur.cache_experts import ExpertsEnCache
        ex = ExpertsEnCache(self.m.gguf, 0.5, nb_couches=self.m.nb_couches)
        try:
            ex.places_de(0, [0, 1])
            chauds = ex.ordre()
            self.assertEqual(ex.lancer_cache(1, [0, 1, 2]), 3)
            self.assertEqual(ex.lancer_cache(1, [2]), 0)                  # déjà en lecture
            self.assertEqual([c for c in ex.ordre() if c in chauds], chauds)   # rien d'évincé (places libres)
            places = ex.places_cache(1, [1, 2, 3])                       # 0 prédit à tort, 3 lu en urgence
            self.assertEqual(places[0], -1)
            self.assertTrue((places[1:] >= 0).all())
            self.assertEqual((ex.prompt["utiles"], ex.prompt["urgents"], ex.prompt["inutiles"]), (2, 1, 1))
            self.assertTrue({(1, 1), (1, 2), (1, 3)} <= ex._proteges)
            ex.rechauffer(1, [3])
            self.assertEqual(ex.ordre()[-1], (1, 3))                     # au bout chaud
            ex.finir_cache()
            self.assertFalse(ex._proteges or ex._en_lecture or ex._froids)
            ordre = ex.ordre()
            self.assertEqual(set(ordre[:2]), {(1, 1), (1, 2)})           # lus par le segment : au bout froid
            self.assertEqual(ordre[-1], (1, 3))                          # réchauffé : au bout chaud
            d = ex.dispositions[1]
            for e in (1, 2, 3):
                t = self.m.gguf.tenseurs["blk.1.ffn_gate_exps.weight"]
                n = t.nb_octets // t.dims[2]
                attendu = bytes(self.m.gguf.octets(t.nom)[e * n : (e + 1) * n])
                self.assertEqual(bytes(ex.tranche(int(places[e]), d.debuts[0], n)), attendu, e)
            vues = [p for c in ex.classes for p in c.libres + list(c.lru.values()) + c.avance]
            self.assertEqual(len(vues), len(set(vues)))                  # aucune place à deux endroits
        finally:
            ex.fermer()


@unittest.skipUnless(AVEC_MLX and CRENEAU, "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class TestUnePasse(_Miniature):
    def _comparer(self, prompt: int, points: list[int], budget: int | None = None):
        from lumen_moteur.blocs import qsa
        m = self.m
        ancien = qsa.BLOCS_MAX
        try:
            if budget is not None:
                qsa.BLOCS_MAX = budget
            rng = np.random.default_rng(prompt + len(points))
            debut = rng.integers(10, 200, 30).tolist()
            ids = rng.integers(10, 200, prompt).tolist()
            suite = rng.integers(10, 200, 12).tolist()
            e0 = m.etat_neuf()
            m.avancer(debut, e0)
            # Référence : lecture coupée à chaque point (une passe par morceau)
            ref, fait, copies_ref = e0.copie(), 0, []
            for c in points + [len(ids)]:
                z_ref = np.array(m.avancer(ids[fait:c], ref))
                if c < len(ids):
                    copies_ref.append(ref.copie())
                fait = c
            e = e0.copie()
            z, copies = m.avancer_points(ids, e, points)
            z = np.array(z)
            self.assertLess(ecart(z, z_ref), 1e-3)
            self.assertEqual(int(z.argmax()), int(z_ref.argmax()))
            self.assertEqual(e.longueur, ref.longueur)
            self.assertEqual(e.ids, ref.ids)
            self.assertEqual([c.longueur for c in copies], [e0.longueur + c for c in points])
            for c, cp, cr in zip(points, copies, copies_ref):
                self.assertEqual(cp.ids, cr.ids)
                a = np.array(m.avancer(suite, cp, tous_les_logits=True))
                b = np.array(m.avancer(suite, cr, tous_les_logits=True))
                self.assertLess(ecart(a, b), 1e-3, c)
                self.assertTrue((a.argmax(-1) == b.argmax(-1)).all(), c)
            # l'état final continue comme la référence
            a = np.array(m.avancer(suite, e, tous_les_logits=True))
            b = np.array(m.avancer(suite, ref, tous_les_logits=True))
            self.assertLess(ecart(a, b), 1e-3)
        finally:
            qsa.BLOCS_MAX = ancien

    def test_points(self):
        self._comparer(40, [5, 31])

    def test_points_mode_zones(self):
        from lumen_moteur import modele
        ancien = modele.SEUIL_ZONES
        modele.SEUIL_ZONES = 0                                   # même segment, lu par les zones tampon
        try:
            self._comparer(40, [5, 31])
        finally:
            modele.SEUIL_ZONES = ancien

    def test_points_indexeur_clairseme(self):
        self._comparer(60, [3, 50], budget=4)                    # l'indexeur sert dès 17 jetons

    def test_chemin_couche_par_couche_des_neuf_jetons(self):
        from lumen_moteur.noyaux import NT_MAX
        m = self.m
        self.assertTrue(m._generiques())
        self.assertFalse(m._par_couche(NT_MAX))
        self.assertTrue(m._par_couche(NT_MAX + 1))
        u0 = dict(m.experts.prompt)
        e = m.etat_neuf()
        m.avancer(list(range(10, 10 + NT_MAX + 1)), e)
        self.assertGreater(m.experts.prompt["utiles"] + m.experts.prompt["urgents"],
                           u0["utiles"] + u0["urgents"] - 1)


if __name__ == "__main__":
    unittest.main()
