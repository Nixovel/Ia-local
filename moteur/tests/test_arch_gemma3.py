# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie gemma3 écrite contre F (lumen_moteur/architectures/gemma3.py, lot A4) sur des GGUF miniatures à poids
aléatoires (tests/fabrique.py, miniature « gemma3 » : 7 couches, motif de llama.cpp 5 à fenêtre puis 1 globale, fenêtre
de 32 jetons, têtes de 96 pour E = 256), sans la puce graphique ni les vrais modèles. Et l'analyseur de sortie gemma3.

  TestConfig           en-tête : motif de fenêtre, bases de RoPE (10 000 à fenêtre), interpolation linéaire des couches
                       globales, échelle 1/√D (1/√(E/H) pour 62 couches, le 27B), softcap facultatifs ; vision ignorée ;
                       refus propres (YaRN, tenseur absent ou inattendu, forme fausse, motif autre, têtes kv variables)
  TestCalcul           logits contre une implémentation « à la main » en NumPy pur écrite ici (plongements × √E, normes
                       q et k par tête, normes après l'attention et après le FFN, GeGLU tanh, fenêtre glissante, RoPE par
                       type de couche, sortie liée) ; en un appel, par morceaux et jeton par jeton, cache à fenêtre
                       circulaire compris ; jeton de génération par F.rejouable ; caches f16 et q8_0 ; la fenêtre compte
  TestEtat             copie d'état, tronquer (linéaire et circulaire), caches qui grandissent, instantanés du
                       générateur (frontière <start_of_turn>), mémoire économe
  TestAutresBackends   ggml-cpu et mlx-cpu (jamais la puce graphique) : concordance interne et proximité de numpy
  TestAnalyseur        famille gemma3 (frontière, arrêts), texte, jetons spéciaux cachés, appel JSON nu
  TestContreLlamaCpp   (LUMEN_LLAMACPP=1 et le llama-server d'Ollama) la miniature (poids F32) relevée par llama.cpp sur
                       le processeur : mêmes mots, log-probabilités à moins de 2e-3 en moyenne, cache circulaire compris

Lancer : cd moteur && nice -n 19 .venv/bin/python -m unittest tests.test_arch_gemma3 -v
"""
from __future__ import annotations

import dataclasses
import importlib.util
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI.parent))
sys.path.insert(0, str(ICI.parent / "outils"))

import fabrique  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul, outils_appel  # noqa: E402
from lumen_moteur.architectures import gemma3 as G  # noqa: E402
from lumen_moteur.catalogue import ModeleNonPrisEnCharge  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402
from lumen_moteur.serveur import Echantillonnage  # noqa: E402

_spec = importlib.util.spec_from_file_location("reference_llamacpp", ICI.parent / "outils" / "reference_llamacpp.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

REF = calcul.charger("numpy")
FORMATS = ("Q8_0", "Q4_K", "Q6_K", "Q5_0")          # Gemma 3 en Q4_K_M et Q8_0
TOL_MAIN = 2e-5


def _ecart(obtenu, attendu) -> float:
    o, a = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    if o.shape != a.shape:
        return math.inf
    return float(np.abs(o - a).max() / max(float(np.abs(a).max()), 1e-30))


# ---------------------------------------------------------------------------------------------------------------
# Gemma 3 « à la main » : NumPy en float64, tout le prompt d'un coup, sans cache ni gemma3.py ; d'après la
# sémantique de Gemma 3 telle que llama.cpp la calcule (gains des normes tels quels : le « +1 » est dans le GGUF)

def _w(g, nom: str) -> np.ndarray:
    t = g.tenseurs[nom]
    return decoder(t.nom_type, g.octets(nom)).astype(np.float64).reshape(tuple(reversed(t.dims)))


def _rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def _rope(x, pos, base):
    """rotate_half de transformers sur toute la tête (rope.dimension_count = D)."""
    D = x.shape[-1]
    inv = base ** (-np.arange(0, D, 2, dtype=np.float64) / D)
    angle = np.outer(np.asarray(pos, np.float64), inv)
    cos = np.cos(np.concatenate([angle, angle], -1))[:, None, :]
    sin = np.sin(np.concatenate([angle, angle], -1))[:, None, :]
    return x * cos + np.concatenate([-x[..., D // 2:], x[..., :D // 2]], -1) * sin


def _cache(x, type_kv):
    T = x.shape[0]
    if type_kv == "f16":
        return x.astype(np.float32).astype(np.float16).astype(np.float64)
    if type_kv == "q8_0":
        b = x.astype(np.float32).reshape(-1, 32)
        d = (np.abs(b).max(axis=1) / np.float32(127)).astype(np.float32)
        inv = np.zeros_like(d)
        np.divide(np.float32(1), d, out=inv, where=d != 0)
        u = b * inv[:, None]
        q = np.sign(u) * np.floor(np.abs(u) + np.float32(0.5))
        return (q * d.astype(np.float16).astype(np.float32)[:, None]).reshape(x.shape).astype(np.float64)
    return x


def gemma3_a_la_main(g, ids, avec_fenetre: bool = True, type_kv: str = "f32") -> np.ndarray:
    m = g.meta
    a = "gemma3."
    L, E, H = m[a + "block_count"], m[a + "embedding_length"], m[a + "attention.head_count"]
    Hkv, D = m[a + "attention.head_count_kv"], m[a + "attention.key_length"]
    eps, W = m[a + "attention.layer_norm_rms_epsilon"], m.get(a + "attention.sliding_window", 0)
    base = m[a + "rope.freq_base"]
    facteur = m.get(a + "rope.scaling.factor", 1.0) if m.get(a + "rope.scaling.type") == "linear" else 1.0
    echelle = (E / H) ** -0.5 if L == 62 else D ** -0.5
    cap, cap_att = m.get(a + "final_logit_softcapping"), m.get(a + "attn_logit_softcapping")
    ids = np.asarray(ids)
    T = ids.size
    pos = np.arange(T)
    emb = _w(g, "token_embd.weight")
    x = emb[ids] * math.sqrt(E)
    for l in range(L):
        b = f"blk.{l}."
        w = lambda s: _w(g, b + s)                                             # noqa: E731
        fen = bool(W) and l % 6 < 5
        h = _rms(x, w("attn_norm.weight"), eps)
        q = _rms((h @ w("attn_q.weight").T).reshape(T, H, D), w("attn_q_norm.weight"), eps)
        k = _rms((h @ w("attn_k.weight").T).reshape(T, Hkv, D), w("attn_k_norm.weight"), eps)
        v = (h @ w("attn_v.weight").T).reshape(T, Hkv, D)
        p = pos if fen else pos / facteur
        q, k = _rope(q, p, 10000.0 if fen else base), _rope(k, p, 10000.0 if fen else base)
        k, v = _cache(k, type_kv), _cache(v, type_kv)
        k, v = np.repeat(k, H // Hkv, axis=1), np.repeat(v, H // Hkv, axis=1)
        s = np.einsum("ihd,jhd->hij", q, k) * echelle
        if cap_att:
            s = cap_att * np.tanh(s / cap_att)
        i, j = np.meshgrid(pos, pos, indexing="ij")
        visible = (j <= i) & ((i - j < W) if (fen and avec_fenetre) else True)
        s = np.where(visible[None], s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("hij,jhd->ihd", s, v).reshape(T, H * D)
        x = x + _rms(o @ w("attn_output.weight").T, w("post_attention_norm.weight"), eps)
        h = _rms(x, w("ffn_norm.weight"), eps)
        y = (_gelu(h @ w("ffn_gate.weight").T) * (h @ w("ffn_up.weight").T)) @ w("ffn_down.weight").T
        x = x + _rms(y, w("post_ffw_norm.weight"), eps)
    logits = _rms(x, _w(g, "output_norm.weight"), eps) @ emb.T
    return cap * np.tanh(logits / cap) if cap else logits


# ---------------------------------------------------------------------------------------------------------------
# Miniatures

_DOSSIER = tempfile.TemporaryDirectory(prefix="lumen-a4-gemma3-")
DOSSIER = Path(_DOSSIER.name)


def tearDownModule():
    fabrique.ranger(_DOSSIER)                # miniatures encore projetées : sous Windows, elles ne s'effacent pas


def miniature(formats=FORMATS, extra=(), **tailles) -> Path:
    if not extra:
        return fabrique.fabriquer("gemma3", formats, DOSSIER, gabarit="maison", **tailles)
    plan = fabrique.planifier("gemma3", formats, gabarit="maison", **tailles)
    return fabrique.ecrire(DOSSIER / f"gemma3-extra-{len(extra)}.gguf", plan.meta, list(plan.tenseurs) + list(extra))


def charger(chemin, F=REF, morceau: int | None = None, changer=None, **plan) -> G.Gemma3:
    g = ouvrir(chemin)
    if changer:
        changer(g)
    arch = G.Gemma3()
    if morceau:
        arch.morceau = morceau                       # avant charger : fixe aussi la taille des caches à fenêtre
    arch.charger(g, F, A.Plan(**({"type_kv": "f32", "contexte": 256} | plan)))
    return arch


def ids_aleatoires(arch, n: int, graine: int = 7) -> list[int]:
    return np.random.default_rng(graine).integers(0, arch.vocabulaire, n).tolist()


# ---------------------------------------------------------------------------------------------------------------

class TestConfig(unittest.TestCase):
    def test_miniature(self):
        c = G.lire_hyper(ouvrir(miniature()))
        self.assertEqual((c.couches, c.plongement, c.ff, c.tetes, c.tetes_kv, c.dim_k, c.dim_v, c.fenetre),
                         (7, 256, 512, 4, 2, 96, 96, 32))
        self.assertEqual(c.a_fenetre, (True, True, True, True, True, False, True))
        self.assertEqual((c.rope_dims, c.rope_base, c.rope_base_fen, c.rope_echelle), (96, 1e6, 1e4, 1.0))
        self.assertAlmostEqual(c.echelle_attention, 96 ** -0.5)
        self.assertEqual((c.lies, c.softcap_final, c.softcap_attention, c.ignores), (True, None, None, ()))
        c = G.lire_hyper(ouvrir(miniature(echelle_rope=8)))                 # Gemma 3 4B à 27B : facteur 8, global
        self.assertEqual(c.rope_echelle, 1 / 8)

    def test_27b_et_sans_fenetre(self):
        petit = dict(plongement=64, ff=128, tetes=2, tetes_kv=1, dim_tete=64)
        c = G.lire_hyper(ouvrir(miniature("Q8_0", couches=62, **petit)))
        self.assertAlmostEqual(c.echelle_attention, (64 / 2) ** -0.5)       # query_pre_attn_scalar = E / H
        self.assertEqual(sum(not f for f in c.a_fenetre), 10)              # couches 5, 11, … 59
        g = ouvrir(miniature())
        g.meta["gemma3.attention.sliding_window"] = 0
        self.assertFalse(any(G.lire_hyper(g).a_fenetre))
        g.meta["gemma3.attention.sliding_window"] = 32
        g.meta["gemma3.attention.sliding_window_pattern"] = 6                # la clé, si elle existe, doit concorder
        G.lire_hyper(g)
        g.meta["gemma3.attention.sliding_window_pattern"] = [True] * 7
        with self.assertRaises(ModeleNonPrisEnCharge):
            G.lire_hyper(g)

    def test_refus(self):
        chemin = miniature()

        def refus(changer, attendu):
            g = ouvrir(chemin)
            changer(g)
            with self.assertRaises(ModeleNonPrisEnCharge) as e:
                A.ouvrir(g, REF)
            self.assertIn(attendu, str(e.exception))

        refus(lambda g: g.meta.pop("gemma3.block_count"), "gemma3.block_count absente")
        refus(lambda g: g.meta.__setitem__("gemma3.rope.scaling.type", "yarn"), "yarn")
        refus(lambda g: g.meta.__setitem__("gemma3.attention.head_count_kv", [2, 1, 2, 2, 2, 2, 2]), "varie")
        refus(lambda g: g.tenseurs.pop("blk.3.post_ffw_norm.weight"), "blk.3.post_ffw_norm.weight absent")
        refus(lambda g: g.tenseurs.__setitem__("blk.0.attn_k_norm.weight", dataclasses.replace(
            g.tenseurs["blk.0.attn_k_norm.weight"], dims=(48,))), "attendu (96,)")
        refus(lambda g: g.tenseurs.__setitem__("blk.0.attn_q.bias", dataclasses.replace(
            g.tenseurs["blk.0.attn_q_norm.weight"], nom="blk.0.attn_q.bias")), "tenseurs inattendus")
        refus(lambda g: g.meta.__setitem__("general.architecture", "gemma3n"), "gemma3")
        with self.assertRaises(ModeleNonPrisEnCharge):
            G.Gemma3().charger(ouvrir(chemin), None)
        self.assertIs(A.classe("gemma3"), G.Gemma3)

    def test_vision_ignoree(self):
        """Tenseurs de vision dans le fichier (GGUF d'Ollama pour Gemma 3 4B à 27B) : rien n'en est chargé, ils sont
        comptés dans ignores, et le texte ne change pas."""
        r = np.random.default_rng(5)
        extra = [fabrique.TenseurEcrit(nom, dims, "F32", r.standard_normal(int(np.prod(dims))).astype("<f4").tobytes())
                 for nom, dims in (("v.patch_embd.weight", (16, 3, 32)), ("v.blk.0.attn_q.weight", (32, 32)),
                                   ("mm.input_projection.weight", (32, 256)))]
        a, b = charger(miniature(extra=extra)), charger(miniature())
        self.assertEqual(a.ignores, {"vision": 3})
        ids = ids_aleatoires(b, 9)
        self.assertTrue(np.array_equal(a.avancer(ids, a.etat_neuf()), b.avancer(ids, b.etat_neuf())))


class TestCalcul(unittest.TestCase):
    def _contre_la_main(self, chemin, n=48, changer=None, tol=TOL_MAIN, **plan):
        arch = charger(chemin, changer=changer, **plan)
        g = ouvrir(chemin)
        if changer:
            changer(g)
        ids = ids_aleatoires(arch, n)
        obtenu = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
        self.assertEqual((obtenu.shape, obtenu.dtype), ((n, arch.vocabulaire), np.float32))
        self.assertLess(_ecart(obtenu, gemma3_a_la_main(g, ids, type_kv=plan.get("type_kv", "f32"))), tol)
        return arch, g, ids, obtenu

    def test_contre_numpy_a_la_main(self):
        self._contre_la_main(miniature())                                    # 48 jetons > fenêtre de 32
        self._contre_la_main(miniature("tous"))
        self._contre_la_main(miniature(echelle_rope=8))                      # interpolation linéaire, couches globales

    def test_softcap_et_27b(self):
        def softcaps(g):
            g.meta["gemma3.final_logit_softcapping"] = 5.0
            g.meta["gemma3.attn_logit_softcapping"] = 2.0
        arch, _, _, obtenu = self._contre_la_main(miniature(), changer=softcaps)
        self.assertLessEqual(float(np.abs(obtenu).max()), 5.0)
        petit = dict(plongement=64, ff=128, tetes=2, tetes_kv=1, dim_tete=64)
        self._contre_la_main(miniature("Q8_0", couches=62, **petit), n=8)

    def test_la_fenetre_compte(self):
        """Sans la fenêtre, la référence change au-delà de 32 jetons, et seulement là : le test voit la fenêtre."""
        arch, g, ids, obtenu = self._contre_la_main(miniature())
        sans = gemma3_a_la_main(g, ids, avec_fenetre=False)
        self.assertLess(_ecart(sans[:32], obtenu[:32]), TOL_MAIN)
        self.assertGreater(_ecart(sans[33:], obtenu[33:]), 1e-3)

    def test_un_appel_morceaux_jeton_par_jeton(self):
        """Morceaux de 8 : caches à fenêtre de 32 + 8 − 1 = 39 places, circulaires au-delà de 39 jetons."""
        ref = charger(miniature())
        ids = ids_aleatoires(ref, 70)
        un = ref.avancer(ids, ref.etat_neuf(), tous_les_logits=True)
        arch = charger(miniature(), morceau=8)
        self.assertEqual((arch.capacite_fenetre, arch._pas()), (39, 8))
        self.assertLess(_ecart(arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True), un), 1e-5)
        etat = arch.etat_neuf()
        bouts = [arch.avancer(ids[a:b], etat, tous_les_logits=True) for a, b in ((0, 13), (13, 14), (14, 70))]
        self.assertLess(_ecart(np.concatenate(bouts), un), 1e-5)
        self.assertEqual((arch.capacite(etat, fenetre=True), arch.capacite(etat)), (39, 256))
        etat = arch.etat_neuf()
        for i in ids:
            dernier = arch.avancer([i], etat)
        self.assertLess(_ecart(dernier, un[-1:]), 1e-5)
        self.assertEqual((etat.longueur, etat.ids), (70, ids))

    def test_jeton_de_generation_par_rejouable(self):
        """Un jeton de génération par F.rejouable : caches lus en entier, places et positions des caches à fenêtre en
        tenseurs ; mêmes logits que la passe ordinaire, cache circulaire compris (morceau 8 : 39 places)."""
        appels = []

        class Espion(type(REF)):
            def rejouable(self, fonction):
                def rejouee(*args):
                    appels.append((self.forme(args[3][0])[0], self.forme(args[3][10])[0]))   # couches 0 et 5
                    return fonction(*args)
                return rejouee

        chemin = miniature()
        with mock.patch.object(G, "PAS_CACHE", 16):
            a, b = charger(chemin, Espion(), morceau=8), charger(chemin, morceau=8)
            self.assertTrue(a.rejouer)
            self.assertFalse(b.rejouer)
            ids = ids_aleatoires(a, 60)
            ea, eb = a.etat_neuf(), b.etat_neuf()
            a.avancer(ids[:3], ea), b.avancer(ids[:3], eb)
            for i in ids[3:]:
                self.assertLess(_ecart(a.avancer([i], ea), b.avancer([i], eb)), 1e-6)
        self.assertEqual(len(appels), 57)
        self.assertEqual(sorted({c for c, _ in appels}), [16, 32, 39])     # caches à fenêtre : jusqu'à 39 places
        self.assertEqual(sorted({c for _, c in appels}), [16, 32, 48, 80])  # globaux : + moitié au moins

    def test_caches_f16_et_q8_0(self):
        chemin = miniature()
        r32 = charger(chemin)
        ids = ids_aleatoires(r32, 40)
        ref = r32.avancer(ids, r32.etat_neuf(), tous_les_logits=True)
        g = ouvrir(chemin)
        for type_kv, tol in (("f16", 3e-3), ("q8_0", 0.15)):
            arch = charger(chemin, type_kv=type_kv)
            etat = arch.etat_neuf()
            obtenu = arch.avancer(ids, etat, tous_les_logits=True)
            self.assertEqual(REF.type_de(etat.couches[0]["K"]), type_kv)
            self.assertLess(_ecart(obtenu, gemma3_a_la_main(g, ids, type_kv=type_kv)), 1e-4)
            self.assertLess(_ecart(obtenu, ref), tol)

    def test_refus_en_calcul(self):
        arch = charger(miniature(), contexte=20)
        for ids, images in (([1], [np.zeros((2, 2))]), ([arch.vocabulaire], None), ([], None)):
            with self.assertRaises(ValueError):
                arch.avancer(ids, arch.etat_neuf(), images=images)
        with self.assertRaises(ValueError) as e:
            arch.avancer(list(range(21)), arch.etat_neuf())
        self.assertIn("contexte dépassé", str(e.exception))


class TestEtat(unittest.TestCase):
    def test_copie_independante(self):
        arch = charger(miniature(), morceau=8)
        ids = ids_aleatoires(arch, 50)
        etat = arch.etat_neuf()
        arch.avancer(ids[:30], etat)
        instantane, autre = arch.copier_etat(etat), arch.copier_etat(etat)
        arch.avancer([1, 2, 3], autre)
        self.assertTrue(np.array_equal(arch.avancer(ids[30:], etat), arch.avancer(ids[30:], instantane)))
        self.assertEqual((instantane.longueur, autre.longueur), (50, 33))

    def test_tronquer(self):
        """Caches à fenêtre linéaires : toujours ; circulaires (39 places, fenêtre 32) : n − c ≤ 7."""
        arch = charger(miniature(), morceau=8)
        ids = ids_aleatoires(arch, 60)
        self.assertTrue(arch.tronquable(39, 1) and arch.tronquable(60, 53) and not arch.tronquable(60, 52))
        self.assertFalse(arch.tronquable(60, 61) or arch.tronquable(60, 0))
        for n, c in ((30, 12), (60, 54)):
            etat = arch.etat_neuf()
            direct = arch.avancer(ids[:n], etat, tous_les_logits=True)
            court = arch.tronquer(etat, c)
            self.assertEqual((court.longueur, court.ids, etat.longueur), (c, ids[:c], n))
            self.assertLess(_ecart(arch.avancer(ids[c:n], court, tous_les_logits=True), direct[c:]), 1e-5)
        with self.assertRaises(ValueError):
            arch.tronquer(etat, 40)
        large = charger(miniature())                                       # 543 > 256 places : jamais circulaire
        self.assertTrue(large.tronquable(250, 1))

    def test_instantanes_du_generateur(self):
        chemin = miniature()
        arch = charger(chemin, morceau=8)
        debut = list(ouvrir(chemin).meta["tokenizer.ggml.tokens"]).index("<start_of_turn>")
        r = np.random.default_rng(11)

        def bout(n):
            return [int(i) for i in r.integers(363, arch.vocabulaire - 3, n)]

        tour1 = [2, debut] + bout(12) + [debut] + bout(9) + [debut] + bout(3)
        silence = dict(journal=lambda *a: None)
        ech = Echantillonnage(temperature=0)
        gen = GenerateurLumen(arch, "mini", contexte=256, debut_reponse=debut, **silence)
        rep1 = list(gen.generer(tour1, 6, ech, set()))
        tour2 = tour1 + rep1 + [debut] + bout(7) + [debut] + bout(2)
        rep2 = list(gen.generer(tour2, 6, ech, set()))
        self.assertGreater(gen.reutilises, 0)
        neuf = GenerateurLumen(charger(chemin, morceau=8), "mini", contexte=256, debut_reponse=debut, **silence)
        self.assertEqual(list(neuf.generer(tour2, 6, ech, set())), rep2)

    def test_memoire_econome(self):
        arch = charger(miniature())
        self.assertEqual(arch.instantanes, 4)
        self.assertEqual(arch.changer_memoire("econome")["instantanes_max"], 2)
        with self.assertRaises(ValueError):
            arch.changer_memoire("turbo")


def _autres_backends() -> list:
    demande = os.environ.get("LUMEN_PARITE", "")
    noms = [n.strip() for n in demande.split(",") if n.strip()] or calcul.disponibles()
    sortie = []
    for nom in noms:
        if nom == "numpy" or calcul.BACKENDS.get(nom) is None or calcul.BACKENDS[nom].puce != "cpu":
            continue
        try:
            sortie.append(calcul.charger(nom))
        except Exception as e:
            print(f"\n[test_arch_gemma3] backend {nom} ignoré : {type(e).__name__} : {e}", file=sys.stderr)
    return sortie


class TestAutresBackends(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backends = _autres_backends()
        if not cls.backends:
            raise unittest.SkipTest("aucun autre backend processeur disponible")
        cls.chemin = miniature()
        a = charger(cls.chemin, contexte=128)
        cls.ids = ids_aleatoires(a, 70)
        cls.ref = a.avancer(cls.ids, a.etat_neuf(), tous_les_logits=True)

    def test_concordance(self):
        for F in self.backends:
            with self.subTest(backend=F.nom):
                a = charger(self.chemin, F, morceau=8, contexte=128)       # cache à fenêtre circulaire au-delà de 39
                un = np.asarray(a.avancer(self.ids, a.etat_neuf(), tous_les_logits=True), np.float64)
                self.assertTrue(np.isfinite(un).all())
                etat = a.etat_neuf()
                for i in self.ids:
                    dernier = np.asarray(a.avancer([i], etat))
                self.assertLess(_ecart(dernier, un[-1:]), 2e-2)
                etat = a.etat_neuf()
                bouts = [np.asarray(a.avancer(self.ids[x:y], etat, tous_les_logits=True)) for x, y in ((0, 30), (30, 70))]
                self.assertLess(_ecart(np.concatenate(bouts), un), 2e-2)
                r = self.ref
                cos = (un * r).sum(-1) / np.linalg.norm(un, axis=-1) / np.linalg.norm(r, axis=-1)
                self.assertGreater(float(cos.min()), 0.95)
                a.fermer()


class _TokMini:
    """Le strict nécessaire d'un tokeniseur pour l'analyseur (le SentencePiece de Gemma 3 : lot A7, tokeniseurs/spm.py)."""

    def __init__(self, meta):
        self.jetons = list(meta["tokenizer.ggml.tokens"])
        types = list(meta["tokenizer.ggml.token_type"])
        self.ids = {j: i for i, j in enumerate(self.jetons)}
        self.speciaux = {j: i for i, j in enumerate(self.jetons) if types[i] in (3, 4)}
        self.types = types

    def octets(self, ids):
        sortie = b""
        for i in ids:
            j = self.jetons[i]
            sortie += bytes([int(j[3:5], 16)]) if self.types[i] == 6 else j.replace("▁", " ").encode()
        return sortie

    def encoder_morceaux(self, texte: str) -> list[int]:
        """Assez pour les tests : jetons spéciaux entiers, sinon octet par octet (<0xNN>)."""
        sortie, k = [], 0
        while k < len(texte):
            special = next((j for j in self.speciaux if texte.startswith(j, k)), None)
            if special:
                sortie.append(self.ids[special])
                k += len(special)
                continue
            sortie += [self.ids[f"<0x{o:02X}>"] for o in texte[k].encode()]
            k += 1
        return sortie


class TestAnalyseur(unittest.TestCase):
    def setUp(self):
        self.meta = {c: v.valeur for c, v in fabrique.planifier("gemma3", "Q8_0", gabarit="maison").meta.items()}
        self.tok = _TokMini(self.meta)

    def _lire(self, texte, outils=None):
        a = outils_appel.analyseur(self.meta, self.tok)
        d = a.decoupeur("<start_of_turn>model\n", outils)
        ev = []
        for i in self.tok.encoder_morceaux(texte):
            ev += d.ajouter(i)
        return ev + d.finir()

    def test_famille(self):
        a = outils_appel.analyseur(self.meta, self.tok)
        self.assertEqual(a.famille, "gemma3")
        self.assertEqual(a.debut_reponse, self.tok.ids["<start_of_turn>"])
        self.assertLessEqual({self.tok.ids[j] for j in ("<end_of_turn>", "<eos>")}, a.arrets)
        self.assertEqual(a.reglages_reflexion(True, None), (None, None))      # pas de réflexion chez Gemma 3
        self.assertEqual(outils_appel.famille({"general.architecture": "gemma3"}), "gemma3")
        self.assertEqual(outils_appel.famille({"tokenizer.ggml.tokens": ["<start_of_turn>", "<end_of_turn>"]}),
                         "gemma3")

    def test_texte_et_appel(self):
        ev = self._lire("Bonjour, ça va ?<end_of_turn>")
        self.assertEqual(({g for g, _ in ev}, "".join(t for _, t in ev)), ({"texte"}, "Bonjour, ça va ?"))
        outils = [{"type": "function", "function": {"name": "list_dir"}}]
        ev = self._lire('{"name": "list_dir", "parameters": {"path": "~"}}', outils)
        self.assertEqual(ev, [("outil", {"name": "list_dir", "arguments": {"path": "~"}})])
        ev = self._lire('Voici {"name": "list_dir"}', outils)                # du texte d'abord : pas un appel
        self.assertEqual("".join(t for _, t in ev), 'Voici {"name": "list_dir"}')
        ev = self._lire('{"name": "list_dir", "parameters": {}}')            # sans outils proposés : du texte
        self.assertEqual({g for g, _ in ev}, {"texte"})


@unittest.skipUnless(os.environ.get("LUMEN_LLAMACPP") == "1", "LUMEN_LLAMACPP=1 pour lancer le llama-server d'Ollama "
                                                               "sur la miniature (processeur)")
class TestContreLlamaCpp(unittest.TestCase):
    def test_miniature_f32(self):
        """La miniature (poids F32, 7 couches dont 6 à fenêtre de 32) relevée par llama.cpp sur le processeur :
        prompt d'environ 60 jetons et 40 mots produits ; nos choix sont les siens et les log-probabilités à moins de
        2e-3 en moyenne, sur numpy (avec et sans cache circulaire) et sur ggml-cpu."""
        gguf = miniature("F32")
        g = ouvrir(gguf)
        messages = [{"role": "user", "content": "Écris une fonction Python qui vérifie si une chaîne est un "
                                                "palindrome, en ignorant les espaces et les accents."}]
        with R.Serveur(R.trouver_serveur(), gguf, puce=False, kv="f16", fils=2, contexte=1024) as s:
            prompt, _ = R.rendre(s.url, messages, g.meta)
            # /apply-template rend le gabarit sans le <bos> de tête (llama.cpp le remet en tokenisant)
            self.assertTrue(prompt.removeprefix("<bos>").startswith("<start_of_turn>user\n"), prompt[:40])
            ids = R.jetons_prompt(s.url, prompt, R._bos(g.meta))
            self.assertEqual((ids[0], ids.count(2)), (2, 1))                 # un seul <bos>, en tête
            r = R.completer(s.url, ids, 40)
        lps = R.logprobs_r0(r["completion_probabilities"], r["tokens"], R.octets_des_jetons(g.meta))
        cas = [("numpy", REF, None), ("numpy circulaire", REF, 8)]
        cas += [(F.nom, F, 8) for F in _autres_backends() if F.nom == "ggml-cpu"]
        for nom, F, morceau in cas:
            with self.subTest(nom):
                arch = charger(gguf, F, morceau=morceau, contexte=1024, type_kv="f16")
                etat, ecarts = arch.etat_neuf(), []
                z = arch.avancer(ids, etat)
                for e in lps:
                    lp = np.asarray(z, np.float64).reshape(-1)
                    lp = lp - lp.max() - math.log(np.exp(lp - lp.max()).sum())
                    self.assertEqual(int(np.argmax(lp)), e["id"])
                    if e["logprob"] is not None:
                        ecarts.append(abs(lp[e["id"]] - e["logprob"]))
                    z = arch.avancer([e["id"]], etat)
                self.assertLess(float(np.mean(ecarts)), 2e-3)


if __name__ == "__main__":
    unittest.main()
