# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Noyaux fusionnés du lot O3b (lumen_moteur/calcul/mlx/noyaux_fusion.py) : génération de Gemma 4 et d'Inkling 2 sur la
puce.

  TestBranchement   (sans la puce) CalculMlx.noyau sert toujours ses noms d'avant par ses propres méthodes (rien ne
                    passe par noyaux_fusion pour eux) ; noyaux_fusion.extension rend None pour un nom inconnu ; ses noms
                    ne recouvrent aucun des noms d'avant ; l'importer ne compile aucun noyau.
  TestPuce          chaque noyau contre son repli (les opérations de F) et contre la référence NumPy :
                    attention_biais_indexe (fenêtre, puits, causale ou non, positions données, cache circulaire à places
                    vides, contextes longs, GQA de 1 à 4, têtes de 64 et 128), routeur_topk (softmax et sigmoïde),
                    normes de Gemma 4, puis les miniatures gemma4 (dense, experts) et inkling2_loop lues jeton par jeton :
                    chemin fusionné contre chemin ordinaire et contre numpy.
                    Seulement dans un créneau puce : LUMEN_PARITE doit contenir « mlx » (règle des créneaux).

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_fusion_mlx -v
         LUMEN_PARITE=numpy,mlx .venv/bin/python -m unittest tests.test_fusion_mlx -v      (créneau puce)
"""
from __future__ import annotations

import functools
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI.parent))

from lumen_moteur import calcul  # noqa: E402

AVEC_MLX = importlib.util.find_spec("mlx") is not None
CRENEAU = "mlx" in [n.strip() for n in os.environ.get("LUMEN_PARITE", "").split(",")]
MOTEUR = ICI.parent
# Noms que CalculMlx.noyau servait avant le lot O3b, et la méthode qui les sert
NOMS_D_AVANT = {"gdn_qwen35": "_gdn_qwen35", "moe_porte_haut": "_moe_porte_haut", "moe_situ": "_moe_situ",
                "rope_qkv": "_rope_qkv", "lin_groupe": "_lin_groupe", "porte_haut": "_porte_haut",
                "argmax_tete": "_argmax_tete", "norme_lin_groupe": "_norme_lin_groupe",
                "norme_porte_haut": "_norme_porte_haut"}


def _ecart(obtenu, attendu) -> float:
    o, a = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    if o.shape != a.shape:
        return float("inf")
    return float(np.abs(o - a).max() / max(float(np.abs(a).max()), 1e-30))


@unittest.skipUnless(AVEC_MLX, "MLX absent de cette machine")
class TestBranchement(unittest.TestCase):
    def test_import_leger(self):
        """Importer noyaux_fusion ne compile rien (aucun appel à mx.fast.metal_kernel à l'import)."""
        code = ("import mlx.core as mx\nn = [0]\nmx.fast.metal_kernel = lambda **k: n.__setitem__(0, n[0] + 1)\n"
                "from lumen_moteur.calcul.mlx import noyaux_fusion\nprint(n[0], len(noyaux_fusion._NOYAUX))")
        r = subprocess.run([sys.executable, "-c", code], cwd=MOTEUR, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(), ["0", "0"])

    def test_noms_inconnus(self):
        from lumen_moteur.calcul.mlx import noyaux_fusion as NF
        repli = object()
        for nom in ("", "inconnu", "attention", "gemma4", *NOMS_D_AVANT):
            self.assertIsNone(NF.extension(None, nom, repli), nom)
        self.assertFalse(set(NF._EXTENSIONS) & set(NOMS_D_AVANT))

    def test_noms_d_avant_inchanges(self):
        """Sur la puce, chaque nom d'avant est servi par la même méthode de CalculMlx qu'avant (jamais par
        noyaux_fusion) ; un nom inconnu rend le repli. Sans la puce (mlx-cpu) : le repli pour tous."""
        from lumen_moteur.calcul.mlx.calcul import CalculMlx
        repli = lambda *a, **k: None   # noqa: E731
        appareils = ["cpu"] + (["gpu"] if CRENEAU else [])
        for appareil in appareils:
            F = CalculMlx(appareil)
            for nom, methode in NOMS_D_AVANT.items():
                with self.subTest(appareil=appareil, nom=nom):
                    f = F.noyau(nom, repli)
                    if appareil == "cpu":
                        self.assertIs(f, repli)
                    else:
                        self.assertIsInstance(f, functools.partial)
                        self.assertEqual(f.func, getattr(F, methode))
                        self.assertEqual(f.args, (repli,))
            self.assertIs(F.noyau("inconnu_o3b", repli), repli)


@unittest.skipUnless(AVEC_MLX and CRENEAU, "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class TestPuce(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx
        cls.mx = mx
        cls.F = calcul.charger("mlx")
        cls.REF = calcul.charger("numpy")

    # ---------- attention à biais indexé

    def test_attention_biais_indexe(self):
        from lumen_moteur.architectures import inkling2_ops as O
        F, mx = self.F, self.mx
        r = np.random.default_rng(31)
        cas = []
        for (H, Hkv, D) in ((24, 8, 128), (4, 2, 64), (8, 8, 64), (16, 4, 128)):
            for n in (1, 37, 700, 2300):
                for fenetre in (None, 64, 1024):
                    cas.append((H, Hkv, D, n, fenetre, True, True))
        cas += [(24, 8, 128, 300, None, False, True), (4, 2, 64, 90, None, False, False),
                (24, 8, 128, 2300, None, True, False)]
        for H, Hkv, D, n, fenetre, causale, avec_puits in cas:
            for circulaire in ((False, True) if fenetre else (False,)):
                with self.subTest(H=H, Hkv=Hkv, D=D, n=n, fenetre=fenetre, causale=causale, puits=avec_puits,
                                  circulaire=circulaire):
                    N = 33
                    q = r.normal(size=(1, H, D)).astype(np.float32)
                    k = r.normal(size=(n, Hkv, D)).astype(np.float16)
                    v = r.normal(size=(n, Hkv, D)).astype(np.float16)
                    p = n + 5 if circulaire else n - 1
                    if circulaire:                       # cache circulaire : places dans le désordre, deux vides
                        pos_k = (p - r.permutation(n)).astype(np.int64)
                        pos_k[r.choice(n, min(2, n), replace=False)] = O.VIDE
                    else:
                        pos_k = np.arange(n)
                    table = r.normal(size=(1, H, N)).astype(np.float32)
                    indices = O.indices_relatifs([p], pos_k, N - 1)
                    puits = r.normal(size=H).astype(np.float32) if avec_puits else None
                    attendu = O.attention_biais_indexe_np(q, k, v, table, indices, echelle=D ** -0.5,
                                                          causale=causale, fenetre=fenetre, puits=puits,
                                                          pos_q=[p], pos_k=pos_k)
                    args = [mx.array(a) for a in (q, k, v, table, indices)]
                    kw = dict(echelle=D ** -0.5, causale=causale, fenetre=fenetre,
                              puits=None if puits is None else mx.array(puits),
                              pos_q=mx.array(np.array([p], np.int32)), pos_k=mx.array(pos_k.astype(np.int32)))
                    obtenu = np.asarray(O.attention_biais_indexe(F, *args, **kw))
                    repli = np.asarray(O._attention_biais_indexe_repli(F, *args, **kw))
                    # le repli calcule en float16 (sdpa, biais arrondi) ; le noyau en float32 (clés et valeurs float16)
                    self.assertLess(_ecart(obtenu, attendu), 2e-5)
                    self.assertLess(_ecart(obtenu, repli), 2e-2)

    def test_attention_biais_indexe_prompt(self):
        """Plus d'une requête (lecture d'un prompt) : masque float16 écrit directement, puis le même sdpa que le repli :
        résultat identique au repli au bit près (le repli découpe les requêtes en paquets : chaque requête y est
        calculée de la même façon), et proche de la référence NumPy (à la précision du float16)."""
        from lumen_moteur.architectures import inkling2_ops as O
        F, mx = self.F, self.mx
        r = np.random.default_rng(5)
        cas = [(7, 40, 4, 2, 64, 16, True, True, False), (64, 300, 24, 8, 128, 64, True, True, True),
               (512, 2300, 24, 8, 128, None, True, True, False), (512, 1536, 24, 8, 128, 1024, True, True, True),
               (9, 30, 8, 8, 64, None, False, False, False)]
        for Tq, n, H, Hkv, D, fenetre, causale, avec_puits, circulaire in cas:
            with self.subTest(Tq=Tq, n=n, H=H, Hkv=Hkv, D=D, fenetre=fenetre, causale=causale, circulaire=circulaire):
                q = r.normal(size=(Tq, H, D)).astype(np.float32)
                k, v = (r.normal(size=(n, Hkv, D)).astype(np.float16) for _ in range(2))
                N = 33
                table = r.normal(size=(Tq, H, N)).astype(np.float32)
                p0 = n + 3 if circulaire else n - Tq
                pos_q = np.arange(p0, p0 + Tq)
                pos_k = (p0 + Tq - 1 - r.permutation(n)) if circulaire else np.arange(n)
                if circulaire:
                    pos_k[:2] = O.VIDE
                indices = O.indices_relatifs(pos_q, pos_k, N - 1)
                puits = r.normal(size=H).astype(np.float32) if avec_puits else None
                kw = dict(echelle=D ** -0.5, causale=causale, fenetre=fenetre,
                          puits=None if puits is None else mx.array(puits), pos_q=mx.array(pos_q.astype(np.int32)),
                          pos_k=mx.array(pos_k.astype(np.int32)))
                args = [mx.array(a) for a in (q, k, v, table, indices)]
                a = np.asarray(O.attention_biais_indexe(F, *args, **kw))
                b = np.asarray(O._attention_biais_indexe_repli(F, *args, **kw))
                np.testing.assert_array_equal(a, b)
                attendu = O.attention_biais_indexe_np(q, k, v, table, indices, echelle=D ** -0.5, causale=causale,
                                                      fenetre=fenetre, puits=puits, pos_q=pos_q, pos_k=pos_k)
                self.assertLess(_ecart(a, attendu), 2e-2)

    # ---------- routeur

    def test_routeur_topk(self):
        from lumen_moteur.calcul.mlx import noyaux_fusion as NF
        F, mx = self.F, self.mx
        r = np.random.default_rng(8)
        for mode in ("softmax", "sigmoide"):
            for N, k in ((128, 8), (32, 2), (64, 5)):
                with self.subTest(mode=mode, N=N, k=k):
                    z = r.normal(size=(1, N)).astype(np.float32) * 3
                    z[0, 7] = z[0, 9]                      # une égalité : le plus petit indice d'abord
                    vec = r.uniform(0.5, 2.0, N).astype(np.float32)
                    if mode == "softmax":
                        p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
                        sel = p
                    else:
                        p = 1 / (1 + np.exp(-z.astype(np.float64)))
                        vec = vec - 1.0
                        sel = p + vec
                    ids_att = np.argsort(-sel[0], kind="stable")[:k]
                    w = p[0, ids_att]
                    w_att = w * vec[ids_att] / w.sum() if mode == "softmax" else w / (w.sum() + 1e-20) * 8.0
                    ids, ww = NF.routeur_topk(F, None, mx.array(z), k, mode, mx.array(vec),
                                              1.0 if mode == "softmax" else 8.0)
                    self.assertEqual(np.asarray(ids)[0].tolist(), ids_att.tolist())
                    self.assertLess(_ecart(np.asarray(ww)[0], w_att), 1e-5)

    # ---------- miniatures jeton par jeton

    def _comparer(self, arch, ids, eteindre=()):
        """(logits du chemin fusionné, logits du chemin ordinaire) jeton par jeton sur ids."""
        from lumen_moteur.calcul.mlx import noyaux_fusion as NF
        res = []
        for fusion in (True, False):
            fz = arch._fusion
            if not fusion:
                arch._fusion = None
                NF.ETEINTS.update(eteindre)
            try:
                e = arch.etat_neuf()
                res.append(np.concatenate([np.asarray(arch.avancer([i], e)) for i in ids]))
            finally:
                arch._fusion = fz
                NF.ETEINTS.clear()
        return res

    def test_gemma4_miniatures(self):
        import test_arch_gemma4 as TG
        from lumen_moteur import architectures as A
        with tempfile.TemporaryDirectory() as d:
            # 32 experts (le routeur fusionné en veut un multiple de 32) ; Q4_K seul : porte, haut et bas des experts au
            # même format que le FFN dense, pour que le FFN fusionné (gemma4_ffn) serve
            for nom, kw in (("dense", {}), ("moe", dict(experts=32, experts_actifs=4)),
                            ("moe_q4k", dict(experts=32, experts_actifs=4, formats=("Q4_K",)))):
                g = TG.miniature(d, nom, **kw)
                ids = np.random.default_rng(3).integers(5, 600, 80).tolist()
                ref = A.ouvrir(TG.ouvrir(g), self.REF, A.Plan(contexte=256, type_kv="f32"))
                zr = np.asarray(ref.avancer(ids, ref.etat_neuf(), tous_les_logits=True))
                for kv in ("f32", "f16"):
                    with self.subTest(modele=nom, kv=kv):
                        a = A.ouvrir(TG.ouvrir(g), self.F, A.Plan(contexte=256, type_kv=kv))
                        self.assertIsNotNone(a._fusion)
                        fu, ordi = self._comparer(a, ids)
                        self.assertTrue((fu.argmax(-1) == ordi.argmax(-1)).all())
                        self.assertLess(_ecart(fu, ordi), 1e-4 if kv == "f32" else 2e-2)
                        self.assertLess(_ecart(fu, zr), 1e-4 if kv == "f32" else 2e-2)

    def test_inkling2_miniatures(self):
        import test_arch_inkling2 as TI
        from lumen_moteur import architectures as A
        from lumen_moteur.architectures import inkling2 as I
        from lumen_moteur.gguf import ouvrir
        for formats in (("Q8_0", "Q4_K", "Q5_0"), "Q8_0"):
            chemin = TI.miniature(formats, experts=32, experts_actifs=4)
            ref = I.Inkling2()
            ref.charger(ouvrir(chemin), self.REF, A.Plan(contexte=512, type_kv="f32"))
            ids = np.random.default_rng(3).integers(0, ref.vocabulaire, 90).tolist()     # au-delà de la fenêtre (64)
            zr = np.asarray(ref.avancer(ids, ref.etat_neuf(), tous_les_logits=True))
            with self.subTest(formats=formats):
                a = I.Inkling2()
                a.charger(ouvrir(chemin), self.F, A.Plan(contexte=512, type_kv="f32"))
                self.assertIsNotNone(a._fusion)
                fu, ordi = self._comparer(a, ids, eteindre={"attention_biais_indexe"})
                self.assertTrue((fu.argmax(-1) == ordi.argmax(-1)).all())
                self.assertLess(_ecart(fu, ordi), 2e-4)
                self.assertLess(_ecart(fu, zr), 2e-4)


if __name__ == "__main__":
    unittest.main()
