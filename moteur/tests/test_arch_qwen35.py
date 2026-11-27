# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie l'architecture qwen35 (lumen_moteur/architectures/qwen35.py, lot A2 de docs/multiplateforme.md) sur des GGUF
miniatures à poids aléatoires (tests/fabrique.py), avec le backend de référence NumPy. Jamais un vrai modèle sur ce
backend : des vrais 27B et 9B, seul l'en-tête est lu (diagnostic).

  TestDiagnostic     en-têtes des vrais modèles s'ils sont là ; refus clairs d'une miniature abîmée (tenseur manquant
                     ou de trop, forme fausse, couche du mauvais type)
  TestQwen35         registre et protocole ; mêmes logits en un appel, par morceaux et jeton par jeton, et mêmes états
                     GDN en mode « prompt » et « pas à pas » ; caches KV qui grandissent par paliers ; copie d'état
                     indépendante (états GDN ET caches KV) ; générateur et instantanés de conversation ; couche MTP
                     ignorée et son crochet ; contexte dépassé et images refusés ; cache q8_0 ; formats du vrai 27B
  TestALaMain        logits contre une implémentation NumPy de qwen35 écrite ici, en float64, sans F
  TestVraisModeles   (LUMEN_VRAIS_MODELES=1 et un backend rapide sur le processeur, ggml-cpu ou mlx-cpu) premiers mots
                     du 9B contre la référence Ollama R0 ; le critère complet est outils/verifier_r0.py

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_arch_qwen35 -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fabrique  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul  # noqa: E402
from lumen_moteur.architectures import qwen35  # noqa: E402
from lumen_moteur.catalogue import ModeleNonPrisEnCharge  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402
from lumen_moteur.serveur import Echantillonnage  # noqa: E402

MOTEUR = Path(__file__).resolve().parent.parent
REF = calcul.charger("numpy")
FORMATS_27B = ("Q5_K", "Q4_K", "Q6_K", "IQ4_XS", "IQ4_NL", "Q8_0", "Q3_K", "IQ3_S")    # § 8 du plan
# 8 couches (attention en 3 et 7) ; 6 têtes v pour 2 têtes k et 6 têtes q pour 2 têtes kv : un appariement faux se voit
TAILLES = dict(couches=8, rangs=6, tetes=6)
VRAI_9B = fabrique.BLOBS / "sha256-49d470957cebe56aee450cda02f5d0c46b9c48a8212481a9338ec668a1938bbc"
VRAI_27B = fabrique.BLOBS / "sha256-ebbc66b45cf36bf47dc052d560337ff047a8b4eef851c8919d83d623703b6aa4"


def _ecart(obtenu, attendu) -> float:
    """max |obtenu − attendu| / max |attendu|."""
    obtenu, attendu = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    return float(np.abs(obtenu - attendu).max() / max(np.abs(attendu).max(), 1e-30))


def _id(g, jeton: str) -> int:
    return list(g.meta["tokenizer.ggml.tokens"]).index(jeton)


class _Miniatures(unittest.TestCase):
    """Les miniatures, écrites une fois dans un dossier temporaire."""

    @classmethod
    def setUpClass(cls):
        cls._dossier = tempfile.TemporaryDirectory(prefix="lumen-qwen35-")
        d = cls._dossier.name
        cls.chemins = {
            "q8": fabrique.fabriquer("qwen35", "Q8_0", d, **TAILLES),
            "27b": fabrique.fabriquer("qwen35", FORMATS_27B, d, **TAILLES),
            "tous": fabrique.fabriquer("qwen35", "tous", d),
        }
        cls.g = {nom: ouvrir(ch) for nom, ch in cls.chemins.items()}

    @classmethod
    def tearDownClass(cls):
        for g in cls.g.values():
            g.fermer()
        cls._dossier.cleanup()

    def arch(self, nom="q8", **plan) -> qwen35.Qwen35:
        plan.setdefault("contexte", 128)
        return A.ouvrir(self.g[nom], REF, A.Plan(**plan))

    def ids(self, n: int, graine: int = 3, arch=None) -> list[int]:
        V = (arch or self.arch()).vocabulaire
        return np.random.default_rng(graine).integers(0, V, n).tolist()


# ---------------------------------------------------------------------------------------------------------------

class TestDiagnostic(unittest.TestCase):
    def test_vrais_modeles(self):
        """Les en-têtes des vrais 27B et 9B (lus sans les poids) sont acceptés, avec les dimensions du § 8."""
        vus = 0
        for chemin, attendu in ((VRAI_27B, (64, 24, 48, 6144, 10240)), (VRAI_9B, (32, 16, 32, 4096, 8192))):
            if not chemin.exists():
                continue
            vus += 1
            g = ouvrir(chemin, leger=True)
            self.assertIsNone(qwen35.diagnostic(g))
            d = qwen35.dimensions(g.meta)
            self.assertEqual((d.couches, d.tetes, d.tetes_v, d.interieur, d.canaux), attendu)
            self.assertEqual((d.mtp, d.tetes_k, d.dim_k, d.dim_v, d.noyau, d.tetes_kv, d.dim_tete, d.dims_rope),
                             (1, 16, 128, 128, 4, 4, 256, 64))
            self.assertEqual((d.sections, d.base_rope, d.intervalle), ((11, 11, 10, 0), 1e7, 4))
            self.assertEqual([l for l in range(d.couches) if not d.est_gdn(l)][:3], [3, 7, 11])
            g.fermer()
        if not vus:
            self.skipTest("vrais modèles qwen35 absents de cette machine")

    def _abime(self, dossier, modifier) -> str | None:
        plan = fabrique.planifier("qwen35", "Q8_0")
        meta, tenseurs = dict(plan.meta), list(plan.tenseurs)
        modifier(meta, tenseurs)
        chemin = fabrique.ecrire(Path(dossier) / "abime.gguf", meta, tenseurs)
        g = ouvrir(chemin)
        try:
            raison = qwen35.diagnostic(g)
            if raison:
                with self.assertRaises(ModeleNonPrisEnCharge) as e:
                    A.ouvrir(g, REF)
                self.assertEqual(str(e.exception), raison)
            return raison
        finally:
            g.fermer()

    def test_refus_clairs(self):
        V, T = fabrique.Valeur, fabrique.TenseurEcrit

        def sans(nom):
            return lambda meta, t: t.remove(next(x for x in t if x.nom == nom))

        def biais(meta, t):
            t.append(T("blk.0.attn_qkv.bias", (512,), "F32", np.zeros(512, "<f4").view(np.uint8)))

        def intervalle(meta, t):
            meta["qwen35.full_attention_interval"] = V(fabrique.U32, 2)

        def forme(meta, t):
            i = next(k for k, x in enumerate(t) if x.nom == "blk.1.ssm_norm.weight")
            t[i] = T("blk.1.ssm_norm.weight", (32,), "F32", np.ones(32, "<f4").view(np.uint8))

        def cle(meta, t):
            del meta["qwen35.ssm.state_size"]

        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(self._abime(d, lambda meta, t: None))
            for modifier, morceau in ((sans("blk.1.ssm_a"), "blk.1.ssm_a absent"),
                                      (sans("blk.3.attn_q_norm.weight"), "blk.3.attn_q_norm.weight absent"),
                                      (biais, "tenseurs inattendus attn_qkv.bias"),
                                      (intervalle, "couche 1 : GDN, alors que full_attention_interval = 2"),
                                      (forme, "blk.1.ssm_norm.weight de forme (32,), (64,) attendue"),
                                      (cle, "qwen35.ssm.state_size absente")):
                raison = self._abime(d, modifier)
                self.assertIsNotNone(raison)
                self.assertIn(morceau, raison)


# ---------------------------------------------------------------------------------------------------------------

class TestQwen35(_Miniatures):
    def test_registre_et_protocole(self):
        self.assertIs(A.classe("qwen35"), qwen35.Qwen35)
        self.assertEqual(A.MODULES["qwen35"], "qwen35")
        arch = self.arch()
        d = arch.dim
        self.assertEqual((d.couches, d.mtp, len(arch.couches)), (8, 1, 8))
        self.assertEqual([c.gdn for c in arch.couches], [True, True, True, False] * 2)
        self.assertEqual((arch.contexte_max, arch.capacite_max, arch.vision, arch.instantanes), (4096, 128, False, 4))
        self.assertIsInstance(arch.mtp, A.TeteMTP)                  # lot M1 : tests/test_mtp.py
        self.assertEqual(arch.vocabulaire, len(self.g["q8"].meta["tokenizer.ggml.tokens"]))
        etat = arch.etat_neuf()
        self.assertIsInstance(etat, A.Etat)
        ids = self.ids(9, arch=arch)
        logits = arch.avancer(ids[:5], etat)
        self.assertIsInstance(logits, np.ndarray)
        self.assertEqual((logits.shape, logits.dtype), ((1, arch.vocabulaire), np.float32))
        self.assertTrue(np.isfinite(logits).all())
        self.assertEqual((etat.longueur, etat.ids), (5, ids[:5]))
        self.assertEqual(arch.avancer(ids[5:], etat, tous_les_logits=True).shape, (4, arch.vocabulaire))
        self.assertEqual(arch.changer_memoire("econome"), {"memoire": "econome", "pris_en_compte": True})
        self.assertEqual(arch.instantanes, 2)
        with self.assertRaises(ValueError):
            arch.avancer([], etat)
        with self.assertRaises(ValueError):
            arch.avancer([arch.vocabulaire], etat)
        with self.assertRaises(ValueError) as e:
            arch.avancer(ids[:2], etat, images=["image"])
        self.assertIn("V1", str(e.exception))

    def test_un_appel_morceaux_et_pas_a_pas(self):
        """Un appel, des morceaux, des passes internes de 7 jetons et jeton par jeton : mêmes logits."""
        arch = self.arch()
        ids = self.ids(30, arch=arch)
        un = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
        etat = arch.etat_neuf()
        morceaux = [arch.avancer(ids[a:b], etat, tous_les_logits=True) for a, b in ((0, 11), (11, 12), (12, 30))]
        self.assertLess(_ecart(np.concatenate(morceaux), un), 1e-5)
        arch.morceau = 7
        self.assertLess(_ecart(arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True), un), 1e-5)
        self.assertLess(_ecart(arch.avancer(ids, arch.etat_neuf()), un[-1:]), 1e-5)
        arch.morceau = qwen35.MORCEAU
        etat = arch.etat_neuf()
        pas = np.concatenate([arch.avancer([i], etat) for i in ids])
        self.assertLess(_ecart(pas, un), 1e-5)

    def test_etats_gdn_prompt_et_pas_a_pas(self):
        """Le GDN est le même en mode « prompt » (T jetons d'un coup) et « pas à pas » : mêmes états S et de
        convolution à la fin, mêmes caches KV (en f32 : un cache f16 arrondit à 1e-3 près)."""
        arch = self.arch(type_kv="f32")
        ids = self.ids(20, arch=arch)
        prompt, pas = arch.etat_neuf(), arch.etat_neuf()
        arch.avancer(ids, prompt)
        for i in ids:
            arch.avancer([i], pas)
        for l, (a, b) in enumerate(zip(prompt.couches, pas.couches)):
            for cle in a:
                x, y = REF.vers_numpy(a[cle]), REF.vers_numpy(b[cle])
                if cle in ("K", "V"):
                    x, y = x[:20], y[:20]
                self.assertLess(_ecart(x, y), 1e-5, f"couche {l}, {cle}")

    def test_caches_kv_par_paliers(self):
        """Les caches K et V naissent à la première écriture et grandissent par paliers de `pas` positions, sans
        changer les logits : la recopie est exacte en f16 et en q8_0, donc les mêmes appels donnent les mêmes logits
        au bit près, qu'il y ait eu des agrandissements ou non."""
        bouts = ((0, 5), (5, 6), (6, 21), (21, 30))
        for type_kv in ("f16", "q8_0"):
            grand, petit = self.arch(type_kv=type_kv), self.arch(type_kv=type_kv)
            petit.pas = 8
            ids = self.ids(30, arch=grand)
            e = grand.etat_neuf()
            attendu = [grand.avancer(ids[a:b], e, tous_les_logits=True) for a, b in bouts]
            etat = petit.etat_neuf()
            self.assertIsNone(etat.couches[3]["K"])
            obtenu = [petit.avancer(ids[a:b], etat, tous_les_logits=True) for a, b in bouts]
            self.assertTrue(np.array_equal(np.concatenate(obtenu), np.concatenate(attendu)), type_kv)
            self.assertEqual(REF.forme(e.couches[3]["K"])[0], 128)       # un seul palier, borné par le contexte
            self.assertEqual(REF.forme(etat.couches[3]["K"]), (32, 2 * 64))
            self.assertEqual(REF.type_de(etat.couches[7]["V"]), type_kv)
            # la capacité ne dépasse jamais le contexte prévu
            court = self.arch(contexte=20, type_kv=type_kv)
            court.pas = 16
            e = court.etat_neuf()
            court.avancer(ids[:20], e)
            self.assertEqual(REF.forme(e.couches[3]["K"])[0], 20)

    def test_copie_d_etat_independante(self):
        """copier_etat copie les états GDN ET les caches KV : avancer sur la copie ne touche pas l'original, et un
        instantané repris donne la même suite que l'original."""
        arch = self.arch()
        ids = self.ids(24, arch=arch)
        etat = arch.etat_neuf()
        arch.avancer(ids[:12], etat)
        instantane = arch.copier_etat(etat)
        for c0, c1 in zip(etat.couches, instantane.couches):
            self.assertEqual(set(c0), set(c1))
            for cle in c0:
                self.assertIsNot(c0[cle], c1[cle], cle)
        valeurs = [[REF.vers_numpy(v) for v in c.values()] for c in instantane.couches]
        branche = arch.copier_etat(etat)
        arch.avancer([1, 2, 3, 4], branche)                           # branche abandonnée
        suite = arch.avancer(ids[12:], etat, tous_les_logits=True)   # l'original avance aussi
        for avant, c in zip(valeurs, instantane.couches):            # l'instantané n'a pas bougé
            for a, v in zip(avant, c.values()):
                self.assertTrue(np.array_equal(a, REF.vers_numpy(v)))
        self.assertEqual((instantane.longueur, instantane.ids, branche.longueur), (12, ids[:12], 16))
        reprise = arch.avancer(ids[12:], instantane, tous_les_logits=True)
        self.assertTrue(np.array_equal(suite, reprise))
        frais = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)[12:]
        self.assertLess(_ecart(reprise, frais), 1e-5)

    def test_generateur_et_instantanes(self):
        """GenerateurLumen garde des instantanés aux « <|im_start|> » et reprend la conversation suivante : mêmes mots
        qu'en relisant tout depuis le début."""
        arch = self.arch(contexte=256)
        debut = _id(self.g["q8"], "<|im_start|>")
        r = np.random.default_rng(5)
        tour = lambda n: [debut] + r.integers(0, 400, n).tolist()       # noqa: E731
        ech = Echantillonnage(temperature=0)
        gen = GenerateurLumen(arch, "mini", 256, debut_reponse=debut, journal=lambda *a: None)
        p1 = tour(9) + tour(6) + tour(3)
        r1 = list(gen.generer(p1, 6, ech, set()))
        self.assertEqual(len(r1), 6)
        p2 = p1 + r1 + tour(5) + tour(3)
        r2 = list(gen.generer(p2, 6, ech, set()))
        self.assertEqual(gen.reutilises, len(p1) - 4)               # l'instantané juste avant le 3e « <|im_start|> »
        neuf = GenerateurLumen(arch, "mini", 256, debut_reponse=debut, journal=lambda *a: None)
        self.assertEqual(list(neuf.generer(p2, 6, ech, set())), r2)
        self.assertEqual(neuf.reutilises, 0)

    def test_mtp_ignoree_et_crochet(self):
        """Plan(mtp=False) : la couche MTP (blk.8, nextn.*) n'est pas chargée, ses noms sont gardés ; crochet_mtp reçoit
        les états cachés avant output_norm, sans changer les logits. La tête elle-même (lot M1) : tests/test_mtp.py."""
        arch = self.arch(mtp=False)
        self.assertIsNone(arch.mtp)
        self.assertEqual(len(arch.couches_mtp), 1)
        mtp = arch.couches_mtp[0]
        self.assertEqual(mtp["nextn.eh_proj"], "blk.8.nextn.eh_proj.weight")
        self.assertEqual({"nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm", "attn_q", "ffn_down"} - set(mtp),
                         set())
        charges = [v for c in arch.couches for v in c.p.values()] + [arch.emb, arch.sortie]
        self.assertFalse([v for v in charges if "nextn" in getattr(v, "nom", "") or "blk.8." in getattr(v, "nom", "")])
        ids = self.ids(10, arch=arch)
        sans = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
        vus = []
        arch.crochet_mtp = lambda x, bout, etat: vus.append((REF.forme(x), list(bout), etat.longueur))
        arch.morceau = 4
        avec = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
        self.assertLess(_ecart(avec, sans), 1e-5)
        E = arch.dim.plongement
        self.assertEqual(vus, [((4, E), ids[:4], 4), ((4, E), ids[4:8], 8), ((2, E), ids[8:], 10)])

    def test_noyau_gdn_fusionnable(self):
        """Le cœur de chaque couche GDN passe par F.noyau("gdn_qwen35", gdn_generique) : un backend qui le remplace
        reçoit les sorties des projections et l'état, et rend (y, conv, S) ; le résultat ne change pas."""
        appels = []

        class Espion(type(REF)):
            def noyau(self, nom, repli):
                if nom != "gdn_qwen35":
                    return repli

                def fusionne(F, qkv, z, a, b, conv, S, p, **options):
                    appels.append((F.forme(qkv), F.forme(z), F.forme(a), F.forme(conv), F.forme(S), sorted(options)))
                    return repli(F, qkv, z, a, b, conv, S, p, **options)
                return fusionne

        espion = Espion()
        ids = self.ids(6)
        attendu = self.arch().avancer(ids, self.arch().etat_neuf())
        arch = A.ouvrir(self.g["q8"], espion, A.Plan(contexte=64))
        self.assertTrue(np.array_equal(arch.avancer(ids, arch.etat_neuf()), attendu))
        d = arch.dim
        self.assertEqual(len(appels), 6)                                  # 6 couches GDN sur 8
        self.assertEqual(appels[0], ((6, d.canaux), (6, d.interieur), (6, d.tetes_v), (d.noyau - 1, d.canaux),
                                     (d.tetes_v, d.dim_k, d.dim_v), ["appariement", "dim", "porte"]))

    def test_plan_non_modifie(self):
        plan = A.Plan(contexte=64)
        arch = A.ouvrir(self.g["q8"], REF, plan)
        arch.changer_memoire("econome")
        self.assertEqual((plan.memoire, arch.plan.memoire, arch.instantanes), ("rapide", "econome", 2))
        with self.assertRaises(ValueError):
            arch.changer_memoire("turbo")

    def test_contexte(self):
        arch = self.arch(contexte=16)
        ids = self.ids(17, arch=arch)
        etat = arch.etat_neuf()
        arch.avancer(ids[:16], etat)
        with self.assertRaises(ValueError) as e:
            arch.avancer(ids[16:], etat)
        self.assertIn("contexte", str(e.exception))
        self.assertEqual(etat.longueur, 16)

    def test_cache_q8_0(self):
        """Cache KV q8_0 (réglage d'Ollama pendant R0) : logits proches de ceux du cache f16."""
        a16, a8 = self.arch(), self.arch(type_kv="q8_0")
        ids = self.ids(20, arch=a16)
        self.assertLess(_ecart(a8.avancer(ids, a8.etat_neuf()), a16.avancer(ids, a16.etat_neuf())), 5e-2)

    def test_formats_du_27b_et_tous_les_formats(self):
        """Les 8 formats du vrai 27B (et tous ceux que quants.py décode) : logits finis, mêmes en un appel et par
        morceaux."""
        formats = {t.nom_type for t in self.g["27b"].tenseurs.values()} - {"F32"}
        self.assertEqual(formats, set(FORMATS_27B))
        for nom in ("27b", "tous"):
            arch = self.arch(nom)
            ids = self.ids(16, arch=arch)
            un = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
            self.assertTrue(np.isfinite(un).all(), nom)
            etat = arch.etat_neuf()
            deux = np.concatenate([arch.avancer(ids[:9], etat, tous_les_logits=True),
                                   arch.avancer(ids[9:], etat, tous_les_logits=True)])
            self.assertLess(_ecart(deux, un), 1e-5, nom)


# ---------------------------------------------------------------------------------------------------------------
# qwen35 « à la main » : NumPy float64, sans F, écrit autrement (convolution par np.convolve, RoPE par les nombres
# complexes, attention et règle delta par des boucles sur les têtes), d'après les poids décodés du GGUF.

def _poids(g, nom: str) -> np.ndarray:
    t = g.tenseurs[nom]
    brut = np.frombuffer(g.octets(nom), dtype=np.uint8)
    return decoder(t.nom_type, brut).reshape(tuple(reversed(t.dims))).astype(np.float64)


def _rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def qwen35_a_la_main(g, ids: list[int], interleave: bool = False) -> np.ndarray:
    """Logits (T, V) de tous les jetons, en float64. interleave : tête v j ↔ tête k j // (Hv / Hk)."""
    m, a = g.meta, "qwen35."
    E, H, Hkv, D = (int(m[a + k]) for k in ("embedding_length", "attention.head_count", "attention.head_count_kv",
                                            "attention.key_length"))
    Hk, Dk, Hv, I, K = (int(m[a + k]) for k in ("ssm.group_count", "ssm.state_size", "ssm.time_step_rank",
                                                "ssm.inner_size", "ssm.conv_kernel"))
    R, base, eps = int(m[a + "rope.dimension_count"]), float(m[a + "rope.freq_base"]), float(
        m[a + "attention.layer_norm_rms_epsilon"])
    L = int(m[a + "block_count"]) - int(m[a + "nextn_predict_layers"])
    Dv, T = I // Hv, len(ids)
    x = _poids(g, "token_embd.weight")[ids]
    for l in range(L):
        b = f"blk.{l}."
        w = lambda n: _poids(g, b + n)                                           # noqa: E731
        h = _rms(x, w("attn_norm.weight"), eps)
        if b + "attn_qkv.weight" in g.tenseurs:
            qkv, z = h @ w("attn_qkv.weight").T, h @ w("attn_gate.weight").T
            noyau = w("ssm_conv1d.weight")                                       # (C, K)
            u = np.stack([np.convolve(qkv[:, c], noyau[c, ::-1])[:T] for c in range(qkv.shape[1])], axis=1)
            u = u * _sig(u)
            q = u[:, : Hk * Dk].reshape(T, Hk, Dk)
            k = u[:, Hk * Dk : 2 * Hk * Dk].reshape(T, Hk, Dk)
            v = u[:, 2 * Hk * Dk :].reshape(T, Hv, Dv)
            q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6)
            k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
            beta = _sig(h @ w("ssm_beta.weight").T)
            gamma = np.exp(w("ssm_a") * np.logaddexp(0.0, h @ w("ssm_alpha.weight").T + w("ssm_dt.bias")))
            o = np.zeros((T, Hv, Dv))
            for j in range(Hv):
                kappa = j // (Hv // Hk) if interleave else j % Hk
                S = np.zeros((Dk, Dv))
                for t in range(T):
                    kt, qt = k[t, kappa], q[t, kappa] / np.sqrt(Dk)
                    S = gamma[t, j] * S
                    S = S + beta[t, j] * np.outer(kt, v[t, j] - S.T @ kt)
                    o[t, j] = S.T @ qt
            o = _rms(o, w("ssm_norm.weight"), eps) * (z.reshape(T, Hv, Dv) * _sig(z.reshape(T, Hv, Dv)))
            y = o.reshape(T, Hv * Dv) @ w("ssm_out.weight").T
        else:
            qg = (h @ w("attn_q.weight").T).reshape(T, H, 2, D)
            q, porte = qg[:, :, 0, :], qg[:, :, 1, :].reshape(T, H * D)
            k = (h @ w("attn_k.weight").T).reshape(T, Hkv, D)
            v = (h @ w("attn_v.weight").T).reshape(T, Hkv, D)
            q, k = _rms(q, w("attn_q_norm.weight"), eps), _rms(k, w("attn_k_norm.weight"), eps)
            # RoPE : la paire (i, i + R/2) des R premières dimensions est le nombre complexe u_i + i·u_{i+R/2}
            rot = np.exp(1j * np.arange(T)[:, None, None] * base ** (-np.arange(R // 2) * 2.0 / R))
            for u in (q, k):
                c = (u[..., : R // 2] + 1j * u[..., R // 2 : R]) * rot
                u[..., : R // 2], u[..., R // 2 : R] = c.real, c.imag
            o = np.zeros((T, H, D))
            futur = np.triu(np.ones((T, T), dtype=bool), 1)
            for t_q in range(H):
                kv = t_q // (H // Hkv)
                s = np.where(futur, -np.inf, q[:, t_q] @ k[:, kv].T / np.sqrt(D))
                p = np.exp(s - s.max(axis=1, keepdims=True))
                o[:, t_q] = (p / p.sum(axis=1, keepdims=True)) @ v[:, kv]
            y = (o.reshape(T, H * D) * _sig(porte)) @ w("attn_output.weight").T
        x = x + y
        h = _rms(x, w("post_attention_norm.weight"), eps)
        porte = h @ w("ffn_gate.weight").T
        x = x + ((porte * _sig(porte)) * (h @ w("ffn_up.weight").T)) @ w("ffn_down.weight").T
    sortie = "output.weight" if "output.weight" in g.tenseurs else "token_embd.weight"
    return _rms(x, _poids(g, "output_norm.weight"), eps) @ _poids(g, sortie).T


class TestALaMain(_Miniatures):
    def test_contre_numpy_a_la_main(self):
        """Logits de Qwen35 (sur F-numpy, cache KV f32, lus en deux appels) = qwen35_a_la_main, pour l'appariement
        tuilé (celui du GGUF) et, en contrôle, l'entrelacé ; un appariement faux se voit."""
        for nom in ("q8", "27b"):
            g = self.g[nom]
            arch = self.arch(nom, type_kv="f32")
            ids = self.ids(13, graine=11, arch=arch)
            attendu = qwen35_a_la_main(g, ids)
            etat = arch.etat_neuf()
            obtenu = np.concatenate([arch.avancer(ids[:5], etat, tous_les_logits=True),
                                     arch.avancer(ids[5:], etat, tous_les_logits=True)])
            self.assertLess(_ecart(obtenu, attendu), 1e-4, nom)
            entrelace = qwen35_a_la_main(g, ids, interleave=True)
            self.assertGreater(_ecart(entrelace, attendu), 1e-3, nom)
            arch.appariement = "entrelace"
            self.assertLess(_ecart(arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True), entrelace), 1e-4, nom)


# ---------------------------------------------------------------------------------------------------------------

def backend_rapide() -> str | None:
    """Le premier backend rapide qui se charge sur le processeur (jamais la puce graphique, jamais numpy)."""
    for nom in ("ggml-cpu", "mlx-cpu"):
        if calcul.disponible(nom):
            try:
                calcul.charger(nom)
                return nom
            except calcul.CalculIndisponible:
                continue
    return None


@unittest.skipUnless(os.environ.get("LUMEN_VRAIS_MODELES") == "1", "LUMEN_VRAIS_MODELES=1 pour charger le vrai 9B")
class TestVraisModeles(unittest.TestCase):
    def test_9b_premiers_mots_contre_r0(self):
        """Le 9B, sur un backend rapide du processeur : les 16 premiers mots de « court » sont ceux d'Ollama (R0)."""
        nom = backend_rapide()
        if nom is None:
            self.skipTest("aucun backend rapide sur le processeur (lots C1, C2) : jamais un vrai modèle sur numpy")
        if not VRAI_9B.exists():
            self.skipTest("9B absent de cette machine")
        from lumen_moteur.tokeniseur import Tokeniseur
        ref = sorted((MOTEUR / "mesures").glob("ollama-hf.co_mradermacher_Qwen3.8-9B-*.json"))[-1]
        test = next(t for t in json.loads(ref.read_text(encoding="utf-8"))["tests"] if t["id"] == "court")
        g = ouvrir(VRAI_9B)
        arch = A.ouvrir(g, calcul.charger(nom), A.Plan(contexte=4096, type_kv="q8_0"))
        tok = Tokeniseur(g.meta)
        etat = arch.etat_neuf()
        logits = arch.avancer(tok.encoder(test["prompt_rendu"]), etat)
        pareils = 0
        for attendu in test["logprobs"][:16]:
            choisi = int(np.argmax(logits[-1]))
            pareils += tok.decoder([choisi]) == attendu["jeton"]
            logits = arch.avancer(tok.encoder(attendu["jeton"])[:1], etat)
        self.assertGreaterEqual(pareils, 15)


if __name__ == "__main__":
    unittest.main()
