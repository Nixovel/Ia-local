# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie qwen3 et qwen3moe écrites contre F (lumen_moteur/architectures/qwen3.py, lot A4) sur des GGUF miniatures à
poids aléatoires (tests/fabrique.py), sans MLX sur la puce, sans les vrais modèles. Et l'outil de référence
outils/reference_llamacpp.py (relevé par llama.cpp au format R0).

  TestHyper            dimensions lues dans l'en-tête ; refus propres (clé ou tenseur absent, forme fausse, YaRN,
                       experts partagés, tenseur inattendu, qwen3 à experts, qwen3moe sans experts, format non décodé)
  TestCalcul           logits contre une implémentation « à la main » en NumPy pur écrite ici (normes q et k par tête,
                       RoPE rotate_half, GQA par répétition, routeur softmax + top-k + renormalisation, experts SwiGLU) ;
                       en un appel, par morceaux et jeton par jeton ; jeton de génération par F.rejouable ; plongements
                       liés ; D ≠ E / H ; caches f16 et q8_0
  TestEtat             copie d'état, tronquer, cache qui grandit, instantanés du générateur, mémoire économe
  TestAutresBackends   ggml-cpu et mlx-cpu (LUMEN_PARITE=… pour imposer la liste ; jamais la puce graphique) : un
                       appel, morceaux et jeton par jeton concordent, et restent proches de numpy
  TestAnalyseur        qwen3 et qwen3moe : analyseur qwen2 (ChatML, <tool_call> JSON, <think>) ; Qwen3-Coder (gabarit à
                       « <function= ») : qwen35 ; tokeniseur qwen2
  TestReferenceLlamaCpp  outils/reference_llamacpp.py : règle UTF-8 de llama-server, réalignement des jetons retenus,
                       ligne de commande (processeur seul), recherche du binaire ; avec LUMEN_LLAMACPP=1 (et le
                       llama-server d'Ollama), l'essai à blanc complet : miniatures qwen3 et qwen3moe relevées par
                       llama.cpp sur le processeur, puis rejouées sur numpy et ggml-cpu

Lancer : cd moteur && nice -n 19 .venv/bin/python -m unittest tests.test_arch_qwen3 -v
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
from lumen_moteur.architectures import qwen3 as Q  # noqa: E402
from lumen_moteur.catalogue import ModeleNonPrisEnCharge  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402
from lumen_moteur.serveur import Echantillonnage  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur, pris_en_charge  # noqa: E402

_spec = importlib.util.spec_from_file_location("reference_llamacpp", ICI.parent / "outils" / "reference_llamacpp.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

REF = calcul.charger("numpy")
FORMATS = ("Q8_0", "Q4_K", "Q6_K", "Q5_0")           # ceux des GGUF Qwen3 courants (Q4_K_M, Q8_0)
TOL_MAIN = 2e-5                                     # numpy_ref arrondit au float32 après chaque opération


def _ecart(obtenu, attendu) -> float:
    o, a = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    if o.shape != a.shape:
        return math.inf
    return float(np.abs(o - a).max() / max(float(np.abs(a).max()), 1e-30))


# ---------------------------------------------------------------------------------------------------------------
# Qwen3 « à la main », en NumPy pur (float64), tout le prompt d'un coup, sans F ni qwen3.py

def _w(g, nom: str) -> np.ndarray:
    t = g.tenseurs[nom]
    return decoder(t.nom_type, g.octets(nom)).astype(np.float64).reshape(tuple(reversed(t.dims)))


def _rms(x, w, eps):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w


def _rope(x, pos, dims, base):
    """rotate_half de transformers sur les `dims` premières composantes de chaque tête (paires (i, i + dims/2))."""
    n = dims // 2
    inv = base ** (-np.arange(0, dims, 2, dtype=np.float64) / dims)
    angle = np.outer(np.asarray(pos, np.float64), inv)
    cos = np.cos(np.concatenate([angle, angle], -1))[:, None, :]
    sin = np.sin(np.concatenate([angle, angle], -1))[:, None, :]
    y = np.array(x, dtype=np.float64)
    r = x[..., :dims]
    y[..., :dims] = r * cos + np.concatenate([-r[..., n:], r[..., :n]], axis=-1) * sin
    return y


def _q8_0(x: np.ndarray) -> np.ndarray:
    """Valeurs relues d'un cache Q8_0 (blocs de 32 du dernier axe, comme ggml)."""
    b = np.asarray(x, np.float32).reshape(-1, 32)
    d = (np.abs(b).max(axis=1) / np.float32(127)).astype(np.float32)
    inv = np.zeros_like(d)
    np.divide(np.float32(1), d, out=inv, where=d != 0)
    u = b * inv[:, None]
    q = np.sign(u) * np.floor(np.abs(u) + np.float32(0.5))
    return (q * d.astype(np.float16).astype(np.float32)[:, None]).reshape(np.shape(x)).astype(np.float64)


def _cache(x: np.ndarray, type_kv: str) -> np.ndarray:
    T = x.shape[0]
    if type_kv == "f16":
        return x.astype(np.float32).astype(np.float16).astype(np.float64)
    if type_kv == "q8_0":
        return _q8_0(x.astype(np.float32).reshape(T, -1)).reshape(x.shape)
    return x


def qwen3_a_la_main(g, ids, type_kv="f32", renormaliser=True):
    """Logits de tous les jetons `ids` d'un GGUF qwen3 / qwen3moe ; k (après la RoPE) et v passent par un cache de
    type `type_kv` ; renormaliser=False : poids des experts sans renormalisation (pour voir qu'elle compte)."""
    m = g.meta
    a = m["general.architecture"]
    E, H, L = m[f"{a}.embedding_length"], m[f"{a}.attention.head_count"], m[f"{a}.block_count"]
    Hkv = m.get(f"{a}.attention.head_count_kv", H)
    D = m.get(f"{a}.attention.key_length", E // H)
    eps, base = m[f"{a}.attention.layer_norm_rms_epsilon"], m.get(f"{a}.rope.freq_base", 10000.0)
    N, k_act = m.get(f"{a}.expert_count", 0), m.get(f"{a}.expert_used_count", 0)
    ids = np.asarray(ids)
    T = len(ids)
    pos = np.arange(T)
    emb = _w(g, "token_embd.weight")
    x = emb[ids]
    futur = np.triu(np.ones((T, T), dtype=bool), 1)
    for l in range(L):
        b = f"blk.{l}."
        h = _rms(x, _w(g, b + "attn_norm.weight"), eps)
        q = _rms((h @ _w(g, b + "attn_q.weight").T).reshape(T, H, D), _w(g, b + "attn_q_norm.weight"), eps)
        k = _rms((h @ _w(g, b + "attn_k.weight").T).reshape(T, Hkv, D), _w(g, b + "attn_k_norm.weight"), eps)
        v = (h @ _w(g, b + "attn_v.weight").T).reshape(T, Hkv, -1)
        q, k = _rope(q, pos, D, base), _rope(k, pos, D, base)
        k, v = _cache(k, type_kv), _cache(v, type_kv)
        k, v = np.repeat(k, H // Hkv, axis=1), np.repeat(v, H // Hkv, axis=1)   # tête q h → tête kv h // (H/Hkv)
        s = np.einsum("qhd,khd->hqk", q, k) / math.sqrt(D)
        s[:, futur] = -np.inf
        p = np.exp(s - s.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        x = x + np.einsum("hqk,khd->qhd", p, v).reshape(T, -1) @ _w(g, b + "attn_output.weight").T
        h = _rms(x, _w(g, b + "ffn_norm.weight"), eps)
        if N:
            z = h @ _w(g, b + "ffn_gate_inp.weight").T
            pr = np.exp(z - z.max(-1, keepdims=True))
            pr /= pr.sum(-1, keepdims=True)
            portes, hauts, bas = (_w(g, b + n + ".weight") for n in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))
            y = np.zeros_like(h)
            for t in range(T):
                choisis = np.argsort(-pr[t], kind="stable")[:k_act]
                poids = pr[t, choisis] / (pr[t, choisis].sum() if renormaliser else 1.0)
                for e, pe in zip(choisis, poids):
                    porte = portes[e] @ h[t]
                    y[t] += pe * (bas[e] @ (porte / (1 + np.exp(-porte)) * (hauts[e] @ h[t])))
            x = x + y
        else:
            porte = h @ _w(g, b + "ffn_gate.weight").T
            x = x + (porte / (1 + np.exp(-porte)) * (h @ _w(g, b + "ffn_up.weight").T)) @ _w(g, b + "ffn_down.weight").T
    sortie = _w(g, "output.weight") if "output.weight" in g.tenseurs else emb
    return _rms(x, _w(g, "output_norm.weight"), eps) @ sortie.T


# ---------------------------------------------------------------------------------------------------------------
# Miniatures

_DOSSIER = tempfile.TemporaryDirectory(prefix="lumen-a4-qwen3-")
DOSSIER = Path(_DOSSIER.name)


def tearDownModule():
    fabrique.ranger(_DOSSIER)                # miniatures encore projetées : sous Windows, elles ne s'effacent pas


def miniature(architecture: str, formats="Q8_0", **tailles) -> Path:
    return fabrique.fabriquer(architecture, formats, DOSSIER, gabarit="maison", **tailles)


def variante(architecture: str, nom: str, formats="Q8_0", sans=()) -> Path:
    plan = fabrique.planifier(architecture, formats, gabarit="maison")
    return fabrique.ecrire(DOSSIER / f"{nom}.gguf", plan.meta, [t for t in plan.tenseurs if t.nom not in sans])


def charger(chemin, F=REF, **plan) -> Q.Qwen3:
    return A.ouvrir(ouvrir(chemin), F, A.Plan(**plan))


def ids_aleatoires(arch, n: int, graine: int = 7) -> list[int]:
    return np.random.default_rng(graine).integers(0, arch.vocabulaire, n).tolist()


# ---------------------------------------------------------------------------------------------------------------

class TestHyper(unittest.TestCase):
    def test_dimensions_des_miniatures(self):
        h = Q.lire_hyper(ouvrir(miniature("qwen3")))
        self.assertEqual((h.arch, h.couches, h.plongement, h.ff, h.tetes, h.tetes_kv, h.dim_k, h.dim_v, h.experts),
                         ("qwen3", 2, 256, 512, 4, 2, 64, 64, 0))
        self.assertEqual((h.rope_dims, h.rope_base, h.rope_echelle, h.lies), (64, 1e6, 1.0, False))
        self.assertAlmostEqual(h.echelle_attention, 1 / 8)
        h = Q.lire_hyper(ouvrir(miniature("qwen3moe")))
        self.assertEqual((h.arch, h.ff, h.experts, h.experts_actifs, h.ff_expert), ("qwen3moe", 0, 4, 2, 256))
        h = Q.lire_hyper(ouvrir(miniature("qwen3", dim_tete=128)))          # H·D ≠ E (comme Qwen3 0,6B : 16 × 128)
        self.assertEqual((h.dim_k, h.tetes * h.dim_k, h.plongement), (128, 512, 256))
        self.assertAlmostEqual(h.echelle_attention, 128 ** -0.5)

    def _refus(self, chemin, changer, attendu: str):
        g = ouvrir(chemin)
        changer(g)
        with self.assertRaises(ModeleNonPrisEnCharge) as e:
            A.ouvrir(g, REF)
        self.assertIn(attendu, str(e.exception))

    def test_refus_propres(self):
        q3, moe = miniature("qwen3"), miniature("qwen3moe")

        def sans_cle(cle):
            return lambda g: g.meta.pop(cle)

        def cle(cle, v):
            return lambda g: g.meta.__setitem__(cle, v)

        def ajouter(nom, modele):
            return lambda g: g.tenseurs.__setitem__(nom, dataclasses.replace(g.tenseurs[modele], nom=nom))

        def tenseur(nom, **champs):
            return lambda g: g.tenseurs.__setitem__(nom, dataclasses.replace(g.tenseurs[nom], **champs))

        self._refus(q3, sans_cle("qwen3.block_count"), "qwen3.block_count absente")
        self._refus(q3, sans_cle("qwen3.attention.layer_norm_rms_epsilon"), "layer_norm_rms_epsilon")
        self._refus(q3, cle("qwen3.rope.scaling.type", "yarn"), "yarn")
        self._refus(q3, cle("qwen3.expert_count", 8), "qwen3moe attendu")
        self._refus(moe, sans_cle("qwen3moe.expert_count"), "sans experts")
        self._refus(moe, cle("qwen3moe.expert_used_count", 9), "9 experts actifs pour 4")
        self._refus(q3, cle("qwen3.attention.head_count_kv", 3), "GQA")
        self._refus(q3, cle("qwen3.attention.head_count_kv", [2, 1]), "varie d'une couche à l'autre")
        self._refus(q3, lambda g: g.tenseurs.pop("blk.1.attn_k_norm.weight"), "blk.1.attn_k_norm.weight absent")
        self._refus(q3, tenseur("blk.0.attn_q_norm.weight", dims=(32,)), "attendu (64,)")
        self._refus(q3, tenseur("blk.1.attn_q.weight", type=34), "TQ1_0")       # format que quants.py ne décode pas
        self._refus(q3, ajouter("blk.0.attn_q.bias", "blk.0.attn_q_norm.weight"), "tenseurs inattendus")
        self._refus(moe, ajouter("blk.0.ffn_gate_shexp.weight", "blk.0.ffn_gate_inp.weight"), "experts partagés")
        self._refus(moe, cle("qwen3moe.expert_feed_forward_length", 128), "expert_feed_forward_length")
        with self.assertRaises(A.ArchitectureInconnue):
            Q.lire_hyper(type("G", (), {"meta": {"general.architecture": "qwen2"}, "tenseurs": {}})())
        with self.assertRaises(ModeleNonPrisEnCharge):
            Q.Qwen3().charger(ouvrir(q3), None)
        with mock.patch.object(Q, "NUMPY_MAX_OCTETS", 1000), self.assertRaises(ModeleNonPrisEnCharge) as e:
            Q.Qwen3().charger(ouvrir(q3), REF)                               # « vrai » modèle sur la référence numpy
        self.assertIn("réservée aux miniatures", str(e.exception))

    def test_registre(self):
        self.assertIs(A.classe("qwen3"), Q.Qwen3)
        self.assertIs(A.classe("qwen3moe"), Q.Qwen3)
        self.assertEqual(A.MODULES["qwen3"], "qwen3")
        self.assertIsInstance(charger(miniature("qwen3moe")), Q.Qwen3)


class TestCalcul(unittest.TestCase):
    def _contre_la_main(self, chemin, tol=TOL_MAIN, n=24, **plan):
        g = ouvrir(chemin)
        arch = A.ouvrir(g, REF, A.Plan(**({"type_kv": "f32"} | plan)))
        ids = ids_aleatoires(arch, n)
        obtenu = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
        attendu = qwen3_a_la_main(g, ids, plan.get("type_kv", "f32"))
        self.assertEqual(obtenu.shape, (n, arch.vocabulaire))
        self.assertEqual(obtenu.dtype, np.float32)
        self.assertLess(_ecart(obtenu, attendu), tol)
        return arch, g, ids, obtenu

    def test_qwen3_contre_numpy_a_la_main(self):
        self._contre_la_main(miniature("qwen3", "tous"))
        self._contre_la_main(miniature("qwen3", FORMATS, dim_tete=128))      # H·D ≠ E

    def test_qwen3moe_contre_numpy_a_la_main(self):
        arch, g, ids, obtenu = self._contre_la_main(miniature("qwen3moe", FORMATS))
        # la renormalisation des poids des experts choisis compte (norm_topk_prob)
        self.assertGreater(_ecart(obtenu, qwen3_a_la_main(g, ids, renormaliser=False)), 1e-3)

    def test_plongements_lies(self):
        arch, _, _, _ = self._contre_la_main(variante("qwen3", "qwen3-lies", sans=("output.weight",)))
        self.assertTrue(arch.h.lies)
        self.assertIs(arch.sortie, arch.emb)

    def test_un_appel_par_morceaux_jeton_par_jeton(self):
        for chemin in (miniature("qwen3", FORMATS), miniature("qwen3moe", FORMATS)):
            arch = charger(chemin, contexte=256)
            ids = ids_aleatoires(arch, 30)
            un = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
            etat = arch.etat_neuf()
            bouts = [arch.avancer(ids[a:b], etat, tous_les_logits=True) for a, b in ((0, 11), (11, 12), (12, 30))]
            self.assertLess(_ecart(np.concatenate(bouts), un), 1e-5)
            etat = arch.etat_neuf()
            for i in ids:
                dernier = arch.avancer([i], etat)
            self.assertEqual(dernier.shape, (1, arch.vocabulaire))
            self.assertLess(_ecart(dernier, un[-1:]), 1e-5)
            arch.morceau = 4                                                # passes internes de 4 jetons
            self.assertLess(_ecart(arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True), un), 1e-5)
            self.assertEqual((etat.longueur, etat.ids), (30, ids))

    def test_jeton_de_generation_par_rejouable(self):
        """Un jeton de génération passe par F.rejouable (vue de capacité fixe, pos_q = position) : mêmes logits que la
        passe ordinaire, y compris quand la capacité change, et routeur compris."""
        appels = []

        class Espion(type(REF)):
            def rejouable(self, fonction):
                def rejouee(*args):
                    appels.append(self.forme(args[2][0])[0])
                    return fonction(*args)
                return rejouee

        for nom in ("qwen3", "qwen3moe"):
            appels.clear()
            g = ouvrir(miniature(nom, FORMATS))
            with mock.patch.object(Q, "PAS_CACHE", 8):
                a, b = A.ouvrir(g, Espion(), A.Plan(type_kv="f16")), A.ouvrir(g, REF, A.Plan(type_kv="f16"))
                self.assertTrue(a.rejouer)
                self.assertFalse(b.rejouer)                                 # numpy ne rejoue pas : passe ordinaire
                ids = ids_aleatoires(a, 20)
                ea, eb = a.etat_neuf(), b.etat_neuf()
                a.avancer(ids[:3], ea), b.avancer(ids[:3], eb)
                for i in ids[3:]:
                    self.assertLess(_ecart(a.avancer([i], ea), b.avancer([i], eb)), 1e-6)
            self.assertEqual(len(appels), 17, nom)
            self.assertEqual(sorted(set(appels)), [8, 16, 24], nom)       # capacité par paliers : 8, puis 16, 24

    def test_caches_f16_et_q8_0(self):
        chemin = miniature("qwen3", FORMATS)
        g = ouvrir(chemin)
        ref = charger(chemin, type_kv="f32")
        ids = ids_aleatoires(ref, 20)
        r32 = ref.avancer(ids, ref.etat_neuf(), tous_les_logits=True)
        for type_kv, tol in (("f16", 3e-3), ("q8_0", 0.15)):
            arch = charger(chemin, type_kv=type_kv)
            etat = arch.etat_neuf()
            obtenu = arch.avancer(ids, etat, tous_les_logits=True)
            self.assertEqual(REF.type_de(etat.couches[0]["K"]), type_kv)
            self.assertLess(_ecart(obtenu, qwen3_a_la_main(g, ids, type_kv)), 1e-4)
            self.assertLess(_ecart(obtenu, r32), tol)

    def test_refuse_images_et_jetons_hors_vocabulaire(self):
        arch = charger(miniature("qwen3"))
        for ids, images in (([1], [np.zeros((2, 2))]), ([arch.vocabulaire], None), ([], None)):
            with self.assertRaises(ValueError):
                arch.avancer(ids, arch.etat_neuf(), images=images)


class TestEtat(unittest.TestCase):
    def test_copie_d_etat_independante(self):
        arch = charger(miniature("qwen3moe", FORMATS))
        ids = ids_aleatoires(arch, 20)
        etat = arch.etat_neuf()
        arch.avancer(ids[:10], etat)
        instantane, autre = arch.copier_etat(etat), arch.copier_etat(etat)
        arch.avancer([1, 2, 3], autre)                                      # branche abandonnée
        self.assertTrue(np.array_equal(arch.avancer(ids[10:], etat), arch.avancer(ids[10:], instantane)))
        self.assertEqual((instantane.longueur, autre.longueur, etat.longueur), (20, 13, 20))
        self.assertIsNot(instantane.couches[0]["K"], etat.couches[0]["K"])

    def test_tronquer(self):
        arch = charger(miniature("qwen3", FORMATS))
        ids = ids_aleatoires(arch, 20)
        etat = arch.etat_neuf()
        direct = arch.avancer(ids, etat, tous_les_logits=True)
        self.assertTrue(arch.tronquable(20, 12) and not arch.tronquable(20, 21) and not arch.tronquable(20, 0))
        court = arch.tronquer(etat, 12)
        self.assertEqual((court.longueur, court.ids, etat.longueur), (12, ids[:12], 20))
        self.assertLess(_ecart(arch.avancer(ids[12:], court, tous_les_logits=True), direct[12:]), 1e-5)

    def test_le_cache_grandit_sans_recharger(self):
        with mock.patch.object(Q, "PAS_CACHE", 8):
            arch = charger(miniature("qwen3"), contexte=40, type_kv="f16")
            ids = ids_aleatoires(arch, 40)
            un = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
            etat = arch.etat_neuf()
            self.assertEqual(arch.capacite(etat), 0)
            arch.avancer(ids[:5], etat)
            capacites, logits = [arch.capacite(etat)], []
            for i in ids[5:]:
                logits.append(arch.avancer([i], etat))
                capacites.append(arch.capacite(etat))
            self.assertEqual(sorted(set(capacites)), [8, 16, 24, 40])
            self.assertLess(_ecart(logits[-1], un[-1:]), 1e-5)
            with self.assertRaises(ValueError) as e:
                arch.avancer([1], etat)
            self.assertIn("contexte dépassé", str(e.exception))

    def test_instantanes_du_generateur(self):
        """GenerateurLumen garde l'état avant chaque « <|im_start|> » et reprend la conversation de là : même réponse
        qu'un générateur neuf qui relit tout."""
        chemin = miniature("qwen3moe", FORMATS)
        arch = charger(chemin, contexte=256)
        debut = list(ouvrir(chemin).meta["tokenizer.ggml.tokens"]).index("<|im_start|>")
        r = np.random.default_rng(11)

        def bout(n):
            return [int(i) for i in r.integers(0, debut, n)]

        tour1 = [debut] + bout(12) + [debut] + bout(9) + [debut] + bout(3)
        silence = dict(journal=lambda *a: None)
        ech = Echantillonnage(temperature=0)
        gen = GenerateurLumen(arch, "mini", contexte=256, debut_reponse=debut, **silence)
        rep1 = list(gen.generer(tour1, 6, ech, set()))
        tour2 = tour1 + rep1 + [debut] + bout(7) + [debut] + bout(2)
        rep2 = list(gen.generer(tour2, 6, ech, set()))
        self.assertEqual(gen.reutilises, len(tour1) - 4)                    # repris du dernier <|im_start|> du tour 1
        neuf = GenerateurLumen(charger(chemin, contexte=256), "mini", contexte=256, debut_reponse=debut, **silence)
        self.assertEqual(list(neuf.generer(tour2, 6, ech, set())), rep2)

    def test_memoire_econome(self):
        arch = charger(miniature("qwen3"))
        self.assertEqual(arch.instantanes, 4)
        self.assertEqual(arch.changer_memoire("econome")["instantanes_max"], 2)
        self.assertEqual(arch.instantanes, 2)
        with self.assertRaises(ValueError):
            arch.changer_memoire("turbo")


def _autres_backends() -> list:
    demande = os.environ.get("LUMEN_PARITE", "")
    noms = [n.strip() for n in demande.split(",") if n.strip()] or calcul.disponibles()
    sortie = []
    for nom in noms:
        if nom == "numpy" or calcul.BACKENDS.get(nom) is None or calcul.BACKENDS[nom].puce != "cpu":
            continue                                                        # jamais la puce graphique ici
        try:
            sortie.append(calcul.charger(nom))
        except Exception as e:                      # backend absent ou encore en chantier
            print(f"\n[test_arch_qwen3] backend {nom} ignoré : {type(e).__name__} : {e}", file=sys.stderr)
    return sortie


class TestAutresBackends(unittest.TestCase):
    """F-ggml quantifie les activations en 8 bits devant les poids quantifiés (comme llama.cpp sur processeur) : la
    proximité avec numpy se juge au cosinus, et le routeur d'une miniature à poids aléatoires change parfois d'experts
    (qwen3moe : seulement la cohérence interne)."""

    @classmethod
    def setUpClass(cls):
        cls.backends = _autres_backends()
        if not cls.backends:
            raise unittest.SkipTest("aucun autre backend processeur disponible")
        cls.chemins = {"qwen3": miniature("qwen3", FORMATS), "qwen3moe": miniature("qwen3moe", FORMATS)}
        cls.ids = np.random.default_rng(11).integers(5, 480, 23).tolist()
        cls.ref = {}
        for nom, chemin in cls.chemins.items():
            a = charger(chemin, contexte=128, type_kv="f32")
            cls.ref[nom] = a.avancer(cls.ids, a.etat_neuf(), tous_les_logits=True)

    def test_concordance(self):
        for F in self.backends:
            for nom, chemin in self.chemins.items():
                with self.subTest(backend=F.nom, modele=nom):
                    a = charger(chemin, F, contexte=128, type_kv="f32")
                    un = np.asarray(a.avancer(self.ids, a.etat_neuf(), tous_les_logits=True), np.float64)
                    self.assertEqual(un.shape, self.ref[nom].shape)
                    self.assertTrue(np.isfinite(un).all())
                    etat = a.etat_neuf()
                    for i in self.ids:
                        dernier = np.asarray(a.avancer([i], etat))
                    self.assertLess(_ecart(dernier, un[-1:]), 2e-2)
                    a.morceau = 5
                    self.assertLess(_ecart(a.avancer(self.ids, a.etat_neuf(), tous_les_logits=True), un), 2e-2)
                    if nom == "qwen3":
                        r = self.ref[nom]
                        cos = (un * r).sum(-1) / np.linalg.norm(un, axis=-1) / np.linalg.norm(r, axis=-1)
                        self.assertGreater(float(cos.min()), 0.95)
                    a.fermer()


class TestAnalyseur(unittest.TestCase):
    def test_familles(self):
        """qwen3 et qwen3moe : ChatML, appels <tool_call> JSON et <think> (analyseur qwen2) ; Qwen3-Coder, dont le
        gabarit demande les appels en XML (« <function= ») : analyseur qwen35."""
        for arch in ("qwen3", "qwen3moe"):
            meta = {c: v.valeur for c, v in fabrique.planifier(arch, "Q8_0", gabarit="maison").meta.items()}
            self.assertEqual(outils_appel.famille(meta), "qwen2")
            self.assertEqual(meta["tokenizer.ggml.pre"], "qwen2")
            self.assertIsNone(pris_en_charge(meta))                         # tokeniseur qwen2 : connu
            meta["tokenizer.chat_template"] += "\n{# <function=nom> #}"
            self.assertEqual(outils_appel.famille(meta), "qwen35")

    def test_reflexion_et_appel(self):
        meta = ouvrir(miniature("qwen3")).meta
        tok = Tokeniseur(meta)
        a = outils_appel.analyseur(meta, tok)
        self.assertEqual((a.famille, a.debut_reponse), ("qwen2", tok.ids["<|im_start|>"]))
        self.assertLessEqual({tok.ids["<|im_end|>"], tok.ids["<|endoftext|>"]}, a.arrets)
        texte = ('<think>\nJe regarde.\n</think>\n\nVoici.\n<tool_call>\n{"name": "list_dir", "arguments": '
                 '{"path": "~"}}\n</tool_call>')
        d = a.decoupeur("<|im_start|>assistant\n", [{"type": "function", "function": {"name": "list_dir"}}])
        evenements = []
        for i in tok.encoder(texte):
            evenements += d.ajouter(i)
        evenements += d.finir()
        reflexion = "".join(t for g, t in evenements if g == "reflexion")
        self.assertEqual(reflexion, "Je regarde.")
        self.assertEqual("".join(t for g, t in evenements if g == "texte"), "Voici.")
        self.assertEqual([t for g, t in evenements if g == "outil"], [{"name": "list_dir", "arguments": {"path": "~"}}])


class TestReferenceLlamaCpp(unittest.TestCase):
    def test_utf8_coupe(self):
        self.assertFalse(R.utf8_coupe(b""))
        self.assertFalse(R.utf8_coupe("été".encode()))
        self.assertTrue(R.utf8_coupe(b"a\xc3"))                             # « é » coupé après son premier octet
        self.assertTrue(R.utf8_coupe("😀".encode()[:3]))
        self.assertFalse(R.utf8_coupe(b"\xa8"))                             # octet de suite seul : pas « coupé »
        self.assertTrue(R.utf8_coupe(b"ur\xf5\x11\x98"))                    # tête de 4 octets parmi les 3 derniers
        self.assertFalse(R.utf8_coupe(b"\xf5\x11\x98ur"))                    # … plus de 4 octets après : complet

    def test_realignement_des_jetons_retenus(self):
        """llama-server ne donne pas d'entrée de probabilités aux jetons qui laissent un caractère coupé, et colle
        leur texte à l'entrée suivante : relevé à blanc (jeton 159 = octet 0xE3, puis 385 = « GGUF »)."""
        pieces = {10: b"ce", 159: b"\xe3", 385: b"GGUF", 7: b""}
        entree = lambda i, texte, lp: {"id": i, "token": texte, "bytes": list(texte.encode("utf-8", "surrogateescape")),  # noqa: E731
                                       "logprob": lp, "top_logprobs": [{"id": i, "token": pieces[i].decode(),
                                                                        "bytes": list(pieces[i]), "logprob": lp}]}
        probas = [entree(10, "ce", -1.0), {**entree(385, "GGUF", -2.0), "token": "�GGUF",
                                           "bytes": [227, 71, 71, 85, 70]}, entree(7, "", -0.5)]
        sortie = R.logprobs_r0(probas, [10, 159, 385, 7], pieces.__getitem__)
        self.assertEqual([e["id"] for e in sortie], [10, 159, 385, 7])
        self.assertEqual([e["logprob"] for e in sortie], [-1.0, None, -2.0, -0.5])
        self.assertEqual(sortie[1]["octets"], [0xE3])
        self.assertTrue(sortie[1]["retenu"])
        self.assertEqual((sortie[2]["jeton"], sortie[2]["octets"]), ("GGUF", [71, 71, 85, 70]))   # pas « \xe3GGUF »
        with self.assertRaises(R.ErreurServeur):
            R.logprobs_r0(probas, [10, 7], pieces.__getitem__)            # identifiants qui ne concordent pas
        self.assertEqual(len(R.logprobs_r0(probas)), 3)                    # sans la liste des jetons : telles quelles

    def test_octets_des_jetons(self):
        meta = {c: v.valeur for c, v in fabrique.planifier("qwen3", "Q8_0", gabarit="maison").meta.items()}
        octets, jetons = R.octets_des_jetons(meta), meta["tokenizer.ggml.tokens"]
        self.assertEqual(octets(jetons.index("<|im_end|>")), b"")          # contrôle : rendu vide par llama.cpp
        self.assertEqual(octets(jetons.index("<tool_call>")), b"<tool_call>")   # défini par l'utilisateur : rendu
        meta = {"tokenizer.ggml.model": "inconnu", "tokenizer.ggml.tokens": ["<eos>", "<0xE3>", "▁mot"],
                "tokenizer.ggml.token_type": [3, 6, 1]}
        octets = R.octets_des_jetons(meta)
        self.assertEqual([octets(i) for i in range(3)], [b"", b"\xe3", b" mot"])   # règle de SentencePiece

    def test_commande_processeur_et_puce(self):
        c = R.commande(Path("/x/llama-server"), Path("/m.gguf"), 1234, puce=False, kv="f16", fils=4, contexte=8192)
        self.assertIn("--device", c)
        self.assertEqual(c[c.index("--device") + 1], "none")
        self.assertEqual(c[c.index("-ngl") + 1], "0")
        self.assertNotIn("-fa", c)
        c = R.commande(Path("/x/llama-server"), Path("/m.gguf"), 1234, puce=True, kv="q8_0", fils=4, contexte=8192)
        self.assertNotIn("--device", c)
        self.assertEqual((c[c.index("-ngl") + 1], c[c.index("-fa") + 1]), ("999", "on"))

    def test_binaire_et_verrou(self):
        with tempfile.TemporaryDirectory() as d:
            faux = Path(d) / "llama-server"
            faux.write_text("")
            with mock.patch.dict(os.environ, {"LUMEN_LLAMA_SERVER": str(faux)}):
                self.assertEqual(R.trouver_serveur(), faux)
            with self.assertRaises(SystemExit):
                R.trouver_serveur(str(Path(d) / "absent"))
            verrou = Path(d) / "creneau-puce.verrou"
            verrou.write_text("autre agent")
            with mock.patch.object(R, "VERROU", verrou):
                with self.assertRaises(SystemExit):                         # puce : jamais pendant un autre créneau
                    with R.creneau(True, True, "essai"):
                        pass
                with R.creneau(False, True, "essai"):                       # processeur, petit modèle : permis
                    pass
                with self.assertRaises(SystemExit):
                    with R.creneau(False, False, "essai"):
                        pass
                verrou.unlink()
                with R.creneau(True, False, "essai"):                       # puce libre : verrou posé, puis retiré
                    self.assertIn("essai", verrou.read_text())
                self.assertFalse(verrou.exists())

    @unittest.skipUnless(os.environ.get("LUMEN_LLAMACPP") == "1", "LUMEN_LLAMACPP=1 pour lancer le llama-server "
                                                                   "d'Ollama sur des miniatures (processeur)")
    def test_contre_llama_cpp(self):
        """qwen3 et qwen3moe (poids F32) relevés par llama.cpp sur le processeur : nos choix sont les siens, mot à mot,
        et les log-probabilités à moins de 1e-3 en moyenne, sur numpy comme sur ggml-cpu."""
        binaire = R.trouver_serveur()
        for nom in ("qwen3", "qwen3moe"):
            gguf = miniature(nom, "F32")
            g = ouvrir(gguf)
            with R.Serveur(binaire, gguf, puce=False, kv="f16", fils=2, contexte=1024) as s:
                prompt, _ = R.rendre(s.url, fabrique_messages(), g.meta)
                ids = R.jetons_prompt(s.url, prompt, None)
                r = R.completer(s.url, ids, 32)
            lps = R.logprobs_r0(r["completion_probabilities"], r["tokens"], R.octets_des_jetons(g.meta))
            for F in [REF] + [F for F in _autres_backends() if F.nom == "ggml-cpu"]:
                with self.subTest(modele=nom, backend=F.nom):
                    arch = A.ouvrir(g, F, A.Plan(contexte=1024, type_kv="f16"))
                    etat, ecarts = arch.etat_neuf(), []
                    z = arch.avancer(ids, etat)
                    for e in lps:
                        lp = np.asarray(z, np.float64).reshape(-1)
                        lp = lp - lp.max() - math.log(np.exp(lp - lp.max()).sum())
                        self.assertEqual(int(np.argmax(lp)), e["id"])
                        if e["logprob"] is not None:
                            ecarts.append(abs(lp[e["id"]] - e["logprob"]))
                        z = arch.avancer([e["id"]], etat)
                    self.assertLess(float(np.mean(ecarts)), 1e-3)


def fabrique_messages() -> list[dict]:
    return [{"role": "user", "content": "Explique en 5 phrases simples comment fonctionne un moteur à combustion."}]


if __name__ == "__main__":
    unittest.main()
