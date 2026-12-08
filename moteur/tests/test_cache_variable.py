# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Cache d'experts à places de taille variable (cache_experts.py), sur le vrai Flash-Next IQ3_XXS (experts de 1 305 600
à 2 329 600 octets selon la couche, 9 tailles) :

  - une classe par taille, places exactement à la taille de l'expert, numéros en unités de 25 600 octets ;
  - chaque expert lu dans l'arène = le GGUF au bit près, et le noyau MoE y calcule comme une référence float64 ;
  - le budget donne autant de places à chaque couche (~33 % de places de plus qu'avec la place unique) ;
  - classe pleine d'experts protégés : emprunt d'une place plus grande ; garantie de 512 + 16 places ;
  - zones tampon d'un long prompt, adoption, préchauffage, changement de taille à chaud (relecture des plus récents,
    remplissage en fond) ;
  - place unique (LUMEN_PLACES_UNIFORMES) : comportement d'avant.

Ignoré si le fichier IQ3_XXS n'est pas sur cette machine.
"""
import json
import socket
import time
import unittest
import urllib.request
from pathlib import Path

import numpy as np

from lumen_moteur.gguf import ouvrir
from lumen_moteur.quants import decoder

try:                                    # MLX n'existe que sur Mac ; sans lui, TestRouteMemoire tourne quand même
    import mlx.core as mx
    from lumen_moteur import noyaux
    from lumen_moteur.cache_experts import ExpertsEnCache
except ImportError:
    mx = noyaux = ExpertsEnCache = None

IQ3 = Path("~/modeles-geants/flash-next-iq3_xxs/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf"
           ).expanduser()


def ecart(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@unittest.skipUnless(mx is not None and IQ3.exists(), "MLX ou Flash-Next IQ3_XXS absent de cette machine")
class TestCacheVariable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ouvrir(IQ3)

    @classmethod
    def tearDownClass(cls):
        cls.m.fermer()

    def mat(self, l, proj, e):
        t = self.m.tenseurs[f"blk.{l}.ffn_{proj}_exps.weight"]
        n = t.nb_octets // t.dims[2]
        return decoder(t.nom_type, self.m.octets(t.nom)[e * n : (e + 1) * n]).reshape(t.dims[1], t.dims[0])

    def brut(self, l, proj, e) -> bytes:
        t = self.m.tenseurs[f"blk.{l}.ffn_{proj}_exps.weight"]
        n = t.nb_octets // t.dims[2]
        return bytes(self.m.octets(t.nom)[e * n : (e + 1) * n])

    def test_classes_et_contenu(self):
        ex = ExpertsEnCache(self.m, budget_gio=4.0, zones=0)
        try:
            self.assertEqual(len(ex.classes), 9)
            self.assertEqual(ex.unite, 25_600)
            self.assertEqual(ex.taille, 2_329_600)
            self.assertAlmostEqual(ex.taille_moyenne, 1_746_133, delta=1)
            # Autant de places par couche (à deux près : le reste d'octets va à la plus petite classe), places à la
            # taille exacte de la classe ; sans zones tampon, la plus grande classe reçoit la garantie de 528 places
            par_couche = [c.quota / len(c.couches) for c in ex.classes[:-1]]
            self.assertLess(max(par_couche) - min(par_couche), 2.01)
            self.assertEqual(ex.classes[-1].quota, 528)
            for c in ex.classes:
                self.assertTrue(all(ex.tailles[l] == c.taille for l in c.couches))
            # Des experts de couches de tailles différentes, lus au bit près
            for l in (0, 1, 12, 35, 47):
                ids = [3, 100, 511]
                places = ex.places_de(l, ids)
                d = ex.dispositions[l]
                self.assertEqual(d.place, ex.unite)
                for p, e in zip(places, ids):
                    for k, proj in enumerate(("gate", "up", "down")):
                        b = self.brut(l, proj, e)
                        self.assertEqual(bytes(ex.tranche(p, d.debuts[k], len(b))), b, (l, proj, e))
            # Le noyau MoE dans l'arène (formats différents d'une couche à l'autre) = référence float64
            rng = np.random.default_rng(1)
            for l in (1, 35, 46):
                ids = [int(i) for i in rng.choice(512, 10, replace=False)]
                pl = np.asarray(ex.places_de(l, ids), np.int32)[None, :]
                x = rng.standard_normal((1, 2560)).astype(np.float32)
                w = rng.random((1, 10)).astype(np.float32)
                ref = np.zeros(2560)
                for r, e in enumerate(ids):
                    g = self.mat(l, "gate", e).astype(np.float64) @ x[0]
                    h = g / (1 + np.exp(-g)) * (self.mat(l, "up", e).astype(np.float64) @ x[0])
                    ref += w[0, r] * (self.mat(l, "down", e).astype(np.float64) @ h)
                y = noyaux.moe_experts(mx.array(x), ex.arene, mx.array(pl), mx.array(w), ex.dispositions[l])
                self.assertLess(ecart(np.array(y)[0], ref), 1e-5, l)
        finally:
            ex.fermer()

    def test_parts_selon_le_profil(self):
        """Avec un profil d'usage, une classe dont les couches dispersent leurs choix reçoit plus de places ; le
        total d'octets reste celui du budget."""
        u = np.zeros((48, 512), np.int64)
        u[:, :20] = 100                                                        # chaque couche : 20 experts favoris
        l = 0
        u[l, :400] = 50                                                        # la couche 0 disperse ses choix
        sans = ExpertsEnCache(self.m, budget_gio=3.0, zones=0)
        avec = ExpertsEnCache(self.m, budget_gio=3.0, zones=0, profil=u)
        try:
            j = sans._classe_de[l]
            self.assertGreater(avec.classes[j].quota, 1.5 * sans.classes[j].quota)
            for ex in (sans, avec):
                octets = sum(c.quota * c.taille for c in ex.classes)
                self.assertLessEqual(octets, 3.0 * 2**30)
                self.assertGreater(octets, 3.0 * 2**30 - ex.taille * len(ex.classes))
        finally:
            sans.fermer()
            avec.fermer()

    def test_gain_de_places(self):
        """Même budget : ~33 % d'experts en plus qu'avec la place unique (plus gros expert)."""
        a = ExpertsEnCache(self.m, budget_gio=8.0)
        b = ExpertsEnCache(self.m, budget_gio=8.0, uniformes=True)
        try:
            self.assertEqual(len(b.classes), 1)
            self.assertEqual(b.unite, 2_329_600)
            na, nb = a.nb_libres(), b.nb_libres()                 # cache + zones prêtées, tout est libre au départ
            self.assertGreater(na / nb, 1.25)
            self.assertLess(na / nb, 1.34)
        finally:
            a.fermer()
            b.fermer()

    def test_emprunt_et_garantie(self):
        """Une demande des 512 experts d'une couche (prompt de ≤ 64 jetons) tient toujours : sa classe déborde dans
        les places des classes plus grandes ; la plus grande classe garde au moins 528 places."""
        ex = ExpertsEnCache(self.m, budget_gio=6.5)                            # réglage « econome »
        try:
            grande = ex.classes[-1]
            self.assertGreaterEqual(len(grande.libres), 528)
            l = ex.classes[0].couches[0]                                       # couche de la plus petite classe
            places = ex.places_de(l, list(range(512)))
            self.assertEqual(len(set(places)), 512)
            d = ex.dispositions[l]
            for e in (0, 300, 511):
                b = self.brut(l, "down", e)
                self.assertEqual(bytes(ex.tranche(places[e], d.debuts[2], len(b))), b)
            l2 = grande.couches[0]
            places = ex.places_de(l2, list(range(512)))
            self.assertEqual(len(set(places)), 512)
            self.assertTrue(all(ex.en_cache(l2, e) for e in range(512)))
        finally:
            ex.fermer()

    def abimes(self, ex) -> list:
        """Experts du cache dont les octets ne sont plus ceux du GGUF."""
        sortie = []
        for c in ex.classes:
            for (l, e), place in c.lru.items():
                d = ex.dispositions[l]
                for k, proj in enumerate(("gate", "up", "down")):
                    b = self.brut(l, proj, e)
                    if bytes(ex.tranche(place, d.debuts[k], len(b))) != b:
                        sortie.append((l, e, proj))
                        break
        return sortie

    def test_adoption_sans_corruption(self):
        """Régression (26/11/2026) : adopter un expert de la zone pouvait évincer un AUTRE expert de la liste encore en
        cache (donc jamais lu dans la zone), ensuite « adopté » depuis sa place vide de la zone : poids faux, NaN au long
        prompt suivant. Ici : la classe d'une couche est pleine d'experts de cette couche, et la liste à adopter mêle
        experts lus dans la zone et experts en cache, les plus anciens du LRU."""
        ex = ExpertsEnCache(self.m, budget_gio=6.5)
        try:
            j = next(i for i, c in enumerate(ex.classes) if len(c.couches) == 1)
            c, l = ex.classes[j], ex.classes[j].couches[0]
            n = len(c.libres)                                                  # places de la classe (cache + zones prêtées)
            ex.places_de(l, list(range(min(n, 500))))                          # la classe remplie par la couche l
            ex.liberer_zones()                                                  # long prompt : zones reprises
            q = len(c.lru)
            self.assertGreater(q, 20)
            ex.lancer_couche(l, 0)
            places = ex.places_couche(l, 0)
            nouveaux = [e for e in range(512) if not ex.en_cache(l, e)][:10]
            anciens = list(c.lru)[:10]                                         # en cache, les plus anciens
            ex.adopter(l, 0, nouveaux + [e for _, e in anciens], places)
            ex.rendre_zones()
            self.assertEqual(self.abimes(ex), [])
            self.assertTrue(all(ex.en_cache(l, e) for e in nouveaux))
        finally:
            ex.fermer()

    def test_zones_et_redimensionnement(self):
        ex = ExpertsEnCache(self.m, budget_gio=6.5)
        try:
            self.assertEqual(ex.zones, 2)
            l = 12
            ex.places_de(l, [1, 2, 3])
            ex.liberer_zones()
            ex.lancer_couche(l, 1)
            places = ex.places_couche(l, 1)
            d = ex.dispositions[l]
            for e in (1, 200, 511):                                            # cache (1) et zone tampon (200, 511)
                b = self.brut(l, "gate", e)
                self.assertEqual(bytes(ex.tranche(int(places[e]), d.debuts[0], len(b))), b)
            ex.adopter(l, 1, [200, 201])
            self.assertTrue(ex.en_cache(l, 200))
            ex.rendre_zones()
            # Changement de taille à chaud : les plus récents sont relus, au bit près
            recents = [(47, e) for e in range(40)] + [(0, e) for e in range(40)]
            for l2, e in recents:
                ex.places_de(l2, [e])
            r = ex.redimensionner(3.0)
            self.assertLess(ex.arene.nbytes, 3.0 * 2**30 + 1)
            self.assertGreater(r["experts_gardes"], 0)
            for l2, e in recents[-10:]:
                self.assertTrue(ex.en_cache(l2, e))
                p = ex.places_de(l2, [e])[0]
                b = self.brut(l2, "up", e)
                self.assertEqual(bytes(ex.tranche(p, ex.dispositions[l2].debuts[1], len(b))), b)
            # Plus grande : les places restantes se remplissent en fond avec les plus demandés
            u = np.zeros_like(ex.usage)
            u[5, :50] = np.arange(50, 0, -1)
            avant = len(ex._ou)
            ex.redimensionner(6.5, u)
            for _ in range(200):
                if ex._fond is None or not ex._fond.is_alive():
                    break
                time.sleep(0.05)
            self.assertTrue(ex.en_cache(5, 0))
            self.assertGreater(len(ex._ou), avant)
            p = ex.places_de(5, [0])[0]
            b = self.brut(5, "down", 0)
            self.assertEqual(bytes(ex.tranche(p, ex.dispositions[5].debuts[2], len(b))), b)
            self.assertEqual(self.abimes(ex), [])
        finally:
            ex.fermer()

    def test_zones_dans_une_petite_arene(self):
        """Arène d'econome réduite pour un long contexte (plancher 2,836 Gio) : elle garde ses deux zones tampon (il
        fallait 4,44 Gio avant le 08/12/2026 ; sans elles, un long prompt se lisait 2 fois plus lentement)."""
        ex = ExpertsEnCache(self.m, budget_gio=2.836)
        try:
            self.assertEqual(ex.zones, 2)
            self.assertAlmostEqual(ex.budget_min_zones_gio(), 2.5 * 512 * ex.taille / 2**30, places=6)
            l = 7
            ex.places_de(l, [3, 4])
            ex.liberer_zones()
            ex.lancer_couche(l, 0)
            places = ex.places_couche(l, 0)
            d = ex.dispositions[l]
            for e in (3, 300, 511):                                            # cache (3) et zone tampon (300, 511)
                b = self.brut(l, "down", e)
                self.assertEqual(bytes(ex.tranche(int(places[e]), d.debuts[2], len(b))), b)
            ex.adopter(l, 0, [300], places)
            ex.rendre_zones()
            self.assertTrue(ex.en_cache(l, 300))
            self.assertEqual(self.abimes(ex), [])
        finally:
            ex.fermer()
        petite = ExpertsEnCache(self.m, budget_gio=2.7)
        try:
            self.assertEqual(petite.zones, 0)
        finally:
            petite.fermer()

    def test_redimensionner_rend_les_oublies(self):
        """Une réduction de l'arène retient les experts qu'elle fait sortir ; quand l'arène regrandit, ils reviennent
        (en fond) avant ceux du profil : le cache retrouve son contenu d'avant la réduction."""
        ex = ExpertsEnCache(self.m, budget_gio=3.0)
        try:
            recents = [(l, e) for e in range(8) for l in range(48)]            # ≈ 0,7 Gio : tiennent dans 3 Gio
            for l, e in recents:
                ex.places_de(l, [e])
            r = ex.redimensionner(0.5)
            self.assertGreater(r["experts_oublies"], 0)
            sortis = [k for k in recents if not ex.en_cache(*k)]
            self.assertTrue(sortis)
            self.assertTrue(all(ex.en_cache(*k) for k in recents[-5:]))        # les plus récents sont restés
            u = np.zeros_like(ex.usage)
            u[:, 400:] = 1000                                                  # profil : d'autres experts
            ex.redimensionner(6.5, u)
            # les plus récents sont dans les places du cache lui-même, pas dans les zones qu'un long prompt reprend
            limite = ex.debut_zones // ex.unite
            self.assertTrue(all(ex._place_en_cache(k) < limite for k in recents[-5:]))
            for _ in range(400):
                if ex._fond is None or not ex._fond.is_alive():
                    break
                time.sleep(0.05)
            self.assertEqual([k for k in recents if not ex.en_cache(*k)], [])  # tous revenus
            ex.liberer_zones()                                                 # un long prompt : rien de perdu
            self.assertEqual([k for k in recents if not ex.en_cache(*k)], [])
            ex.rendre_zones()
            self.assertEqual(self.abimes(ex), [])
        finally:
            ex.fermer()


class _FauxGen:
    """Générateur minimal avec un réglage de mémoire à chaud (la route POST /lumen/memoire du serveur)."""
    nom, contexte, chemin_modele, reutilises, memoire = "faux", 4096, "/faux.gguf", 0, "rapide"

    def generer(self, ids, max_jetons, ech, arret):
        yield from ()

    def changer_memoire(self, memoire):
        self.memoire = memoire
        return {"instantanes": 2}


class TestRouteMemoire(unittest.TestCase):
    def test_route(self):
        import contextlib
        import io

        from lumen_moteur.serveur import Serveur, servir

        # Le serveur écrit son journal (« … → … Gio ») sur la sortie standard, ici celle du lanceur de tests : redirigée
        # sous Windows, elle suit cp1252, où « → » lève UnicodeEncodeError (le moteur lancé par Lumen passe la sienne
        # en UTF-8 : __main__._sorties_utf8). Le journal est donc capté.
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

        class Tok:
            ids = {"<|im_end|>": 1, "<|endoftext|>": 2}

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        http = servir(Serveur(_FauxGen(), Tok(), None, {}), port=port)

        def post(corps):
            req = urllib.request.Request(f"http://127.0.0.1:{port}/lumen/memoire", data=json.dumps(corps).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        try:
            code, r = post({"memoire": "econome"})
            self.assertEqual(code, 200)
            self.assertTrue(r["applique"])
            self.assertEqual(r["memoire"], "econome")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=10) as rep:
                self.assertEqual(json.loads(rep.read())["lumen_memoire"], "econome")
            self.assertTrue(post({"memoire": "econome"})[1].get("deja"))
            self.assertEqual(post({"memoire": "turbo"})[0], 400)
        finally:
            http.shutdown()


if __name__ == "__main__":
    unittest.main()
