# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie l'architecture llama / qwen2 / mistral écrite contre F (lumen_moteur/architectures/llama.py, lot A1), sur des
GGUF miniatures à poids aléatoires (tests/fabrique.py) et le backend de référence numpy : sans MLX, sans puce
graphique, sans les vrais modèles (dont seuls les en-têtes sont lus, s'ils sont sur la machine).

  TestHyper        dimensions lues dans l'en-tête, et refus propres (clé ou tenseur absent, forme fausse, MoE, YaRN,
                   format non décodé, architecture inconnue, pas de backend)
  TestCalcul       logits contre une implémentation « à la main » en NumPy pur écrite ici (RoPE par les nombres
                   complexes ou rotate_half, attention par softmax explicite, GQA par répétition des têtes kv) ; en un
                   appel, par morceaux et jeton par jeton ; plongements liés ; clés « mistral.* » ; RoPE partielle et
                   interpolation linéaire ; cache KV f16 et q8_0
  TestEtat         copie d'état indépendante, cache qui grandit sans recharger, contexte dépassé, instantanés du
                   générateur (reprise d'une conversation)
  TestVerifierR0   outils/verifier_r0.py sur une référence fabriquée ici à partir de nos propres sorties, et ses
                   garde-fous (puce graphique, vrai modèle sur numpy)

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_arch_llama -v
"""
from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI.parent))

import fabrique  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul  # noqa: E402
from lumen_moteur.architectures import llama as L  # noqa: E402
from lumen_moteur.catalogue import ModeleNonPrisEnCharge  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402
from lumen_moteur.serveur import Echantillonnage  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402

_spec = importlib.util.spec_from_file_location("verifier_r0", ICI.parent / "outils" / "verifier_r0.py")
verifier_r0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verifier_r0)

REF = calcul.charger("numpy")
FORMATS_QWEN2 = ("Q4_K", "Q6_K", "Q4_0", "F16")          # ceux des vrais Qwen2.5 7B (§ 8)
BLOBS = fabrique.BLOBS
VRAI_LLAMA = BLOBS / "sha256-a83740b3417dcc247e31437fb3982a0424221d7656b9a5d5fb74276cc0729d38"     # BaronLLM 8B
VRAI_QWEN2 = BLOBS / "sha256-3f77a775700ba9f211e46a69538e15ab9324609e02c7bd395a994c5d1c4139f6"     # Qwen2.5-Coder 7B


def _ecart(obtenu, attendu) -> float:
    o, a = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    if o.shape != a.shape:
        return math.inf
    return float(np.abs(o - a).max() / max(float(np.abs(a).max()), 1e-30))


# ---------------------------------------------------------------------------------------------------------------
# Le transformeur « à la main », en NumPy pur (float64), sans F ni llama.py

def _w(g, nom: str) -> np.ndarray:
    t = g.tenseurs[nom]
    return decoder(t.nom_type, g.octets(nom)).astype(np.float64).reshape(tuple(reversed(t.dims)))


def _rms(x, w, eps):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w


def rope_a_la_main(x, pos, dims, base, mode, facteurs=None, echelle=1.0):
    """x (T, têtes, D). normal : chaque paire adjacente (2i, 2i+1) est un nombre complexe multiplié par e^(i·angle) ;
    neox : formule rotate_half de transformers sur les `dims` premières dimensions."""
    n = dims // 2
    inv = base ** (-np.arange(0, dims, 2, dtype=np.float64) / dims)
    if facteurs is not None:
        inv = inv / np.asarray(facteurs, np.float64)[:n]
    angle = np.outer(np.asarray(pos, np.float64) * echelle, inv)                  # (T, n)
    y = np.array(x, dtype=np.float64)
    if mode == "normal":
        z = (x[..., 0:dims:2] + 1j * x[..., 1:dims:2]) * np.exp(1j * angle)[:, None, :]
        y[..., 0:dims:2], y[..., 1:dims:2] = z.real, z.imag
    else:
        cos = np.cos(np.concatenate([angle, angle], -1))[:, None, :]
        sin = np.sin(np.concatenate([angle, angle], -1))[:, None, :]
        r = x[..., :dims]
        moitie = np.concatenate([-r[..., n:], r[..., :n]], axis=-1)
        y[..., :dims] = r * cos + moitie * sin
    return y


def q8_0_a_la_main(x: np.ndarray) -> np.ndarray:
    """Valeurs relues d'un cache Q8_0 (ggml, quantize_row_q8_0_ref), par blocs de 32 du dernier axe, en float32 comme
    ggml : d = max|x| / 127, q = arrondi(x / d) (moitié loin de zéro), relu q · d avec d gardé en f16."""
    b = np.asarray(x, np.float32).reshape(-1, 32)
    d = (np.abs(b).max(axis=1) / np.float32(127)).astype(np.float32)
    inv = np.zeros_like(d)
    np.divide(np.float32(1), d, out=inv, where=d != 0)
    u = b * inv[:, None]
    q = np.sign(u) * np.floor(np.abs(u) + np.float32(0.5))
    return (q * d.astype(np.float16).astype(np.float32)[:, None]).reshape(np.shape(x)).astype(np.float64)


def _cache(x: np.ndarray, type_kv: str) -> np.ndarray:
    """Ce qu'un cache KV de type `type_kv` rend de x (T, têtes, D) : arrondi f16, Q8_0 par lignes, ou tel quel."""
    T = x.shape[0]
    if type_kv == "f16":
        return x.astype(np.float32).astype(np.float16).astype(np.float64)
    if type_kv == "q8_0":
        return q8_0_a_la_main(x.astype(np.float32).reshape(T, -1)).reshape(x.shape)
    return x


def avant_a_la_main(g, ids, echelle_rope=1.0, type_kv="f32"):
    """Logits de tous les jetons `ids` (lus d'un coup depuis le début) d'un GGUF llama / qwen2 / mistral ; k (après
    la RoPE) et v passent par un cache de type `type_kv`."""
    m = g.meta
    a = m["general.architecture"]
    E, H, nb = m[f"{a}.embedding_length"], m[f"{a}.attention.head_count"], m[f"{a}.block_count"]
    Hkv = m.get(f"{a}.attention.head_count_kv", H)
    D = m.get(f"{a}.attention.key_length", E // H)
    dims = m.get(f"{a}.rope.dimension_count", D)
    eps, base = m[f"{a}.attention.layer_norm_rms_epsilon"], m.get(f"{a}.rope.freq_base", 10000.0)
    mode = "neox" if a == "qwen2" else "normal"
    ff = _w(g, "rope_freqs.weight") if "rope_freqs.weight" in g.tenseurs else None
    ids = np.asarray(ids)
    T = len(ids)
    pos = np.arange(T)
    emb = _w(g, "token_embd.weight")
    x = emb[ids]

    def proj(h, nom):
        y = h @ _w(g, nom + ".weight").T
        return y + _w(g, nom + ".bias") if nom + ".bias" in g.tenseurs else y

    futur = np.triu(np.ones((T, T), dtype=bool), 1)
    for l in range(nb):
        b = f"blk.{l}."
        h = _rms(x, _w(g, b + "attn_norm.weight"), eps)
        q = rope_a_la_main(proj(h, b + "attn_q").reshape(T, H, D), pos, dims, base, mode, ff, echelle_rope)
        k = rope_a_la_main(proj(h, b + "attn_k").reshape(T, Hkv, D), pos, dims, base, mode, ff, echelle_rope)
        k, v = _cache(k, type_kv), _cache(proj(h, b + "attn_v").reshape(T, Hkv, -1), type_kv)
        k, v = np.repeat(k, H // Hkv, axis=1), np.repeat(v, H // Hkv, axis=1)   # tête q h → tête kv h // (H/Hkv)
        s = np.einsum("qhd,khd->hqk", q, k) / math.sqrt(D)
        s[:, futur] = -np.inf
        p = np.exp(s - s.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        o = np.einsum("hqk,khd->qhd", p, v).reshape(T, -1)
        x = x + proj(o, b + "attn_output")
        h = _rms(x, _w(g, b + "ffn_norm.weight"), eps)
        porte = proj(h, b + "ffn_gate")
        x = x + proj(porte / (1 + np.exp(-porte)) * proj(h, b + "ffn_up"), b + "ffn_down")
    sortie = _w(g, "output.weight") if "output.weight" in g.tenseurs else emb
    return _rms(x, _w(g, "output_norm.weight"), eps) @ sortie.T


# ---------------------------------------------------------------------------------------------------------------
# Miniatures

_DOSSIER = tempfile.TemporaryDirectory(prefix="lumen-a1-")
DOSSIER = Path(_DOSSIER.name)


def tearDownModule():
    fabrique.ranger(_DOSSIER)                # miniatures encore projetées : sous Windows, elles ne s'effacent pas


def miniature(architecture: str, formats="Q8_0", **tailles) -> Path:
    return fabrique.fabriquer(architecture, formats, DOSSIER, gabarit="maison", **tailles)


def variante(architecture: str, nom: str, formats="Q8_0", sans=(), renommer: str | None = None) -> Path:
    """Une miniature modifiée : tenseurs `sans` retirés, clés « {arch}.* » renommées en « {renommer}.* »."""
    plan = fabrique.planifier(architecture, formats, gabarit="maison")
    meta = dict(plan.meta)
    if renommer:
        meta = {(renommer + k[len(architecture):] if k.startswith(architecture + ".") else k): v
                for k, v in meta.items()}
        meta["general.architecture"] = fabrique.Valeur(fabrique.CHAINE, renommer)
    tenseurs = [t for t in plan.tenseurs if t.nom not in sans]
    return fabrique.ecrire(DOSSIER / f"{nom}.gguf", meta, tenseurs)


def charger(chemin, **plan) -> L.Llama:
    return A.ouvrir(ouvrir(chemin), REF, A.Plan(**plan))


def ids_aleatoires(arch, n: int, graine: int = 7) -> list[int]:
    return np.random.default_rng(graine).integers(0, arch.vocabulaire, n).tolist()


# ---------------------------------------------------------------------------------------------------------------

class TestHyper(unittest.TestCase):
    def test_dimensions_des_miniatures(self):
        h = L.lire_hyper(ouvrir(miniature("llama")))
        self.assertEqual((h.arch, h.couches, h.plongement, h.ff, h.tetes, h.tetes_kv, h.dim_k, h.dim_v),
                         ("llama", 2, 256, 512, 4, 2, 64, 64))
        self.assertEqual((h.rope_mode, h.rope_dims, h.rope_base, h.facteurs_rope, h.lies, h.biais),
                         ("normal", 64, 500000.0, True, False, ()))
        self.assertAlmostEqual(h.echelle_attention, 1 / 8)
        h = L.lire_hyper(ouvrir(miniature("qwen2", FORMATS_QWEN2)))
        self.assertEqual((h.arch, h.rope_mode, h.rope_base, h.facteurs_rope, h.biais),
                         ("qwen2", "neox", 1e6, False, ("attn_q", "attn_k", "attn_v")))
        h = L.lire_hyper(ouvrir(miniature("llama", dim_tete=32)))       # key_length ≠ E / H (comme Mistral-Nemo)
        self.assertEqual((h.dim_k, h.rope_dims, h.echelle_attention), (32, 32, 32 ** -0.5))

    @unittest.skipUnless(VRAI_LLAMA.exists() and VRAI_QWEN2.exists(), "vrais modèles absents de cette machine")
    def test_en_tetes_des_vrais_modeles(self):
        """BaronLLM 8B et Qwen2.5-Coder 7B : en-têtes seulement (lecture légère), jamais les poids."""
        h = L.lire_hyper(ouvrir(VRAI_LLAMA, leger=True))
        self.assertEqual((h.couches, h.plongement, h.ff, h.tetes, h.tetes_kv, h.dim_k, h.vocabulaire, h.contexte),
                         (32, 4096, 14336, 32, 8, 128, 128256, 131072))
        self.assertEqual((h.rope_mode, h.rope_base, h.facteurs_rope, h.lies, h.biais), ("normal", 5e5, True, False, ()))
        h = L.lire_hyper(ouvrir(VRAI_QWEN2, leger=True))
        self.assertEqual((h.couches, h.plongement, h.ff, h.tetes, h.tetes_kv, h.dim_k, h.vocabulaire, h.contexte),
                         (28, 3584, 18944, 28, 4, 128, 152064, 32768))
        self.assertEqual((h.rope_mode, h.rope_base, h.biais), ("neox", 1e6, ("attn_q", "attn_k", "attn_v")))

    def _refus(self, chemin, changer, attendu: str):
        g = ouvrir(chemin)
        changer(g)
        with self.assertRaises(ModeleNonPrisEnCharge) as e:
            A.ouvrir(g, REF)
        self.assertIn(attendu, str(e.exception))

    def test_refus_propres(self):
        lm, qw = miniature("llama"), miniature("qwen2")

        def sans_cle(cle):
            return lambda g: g.meta.pop(cle)

        def cle(cle, v):
            return lambda g: g.meta.__setitem__(cle, v)

        def tenseur(nom, **champs):
            return lambda g: g.tenseurs.__setitem__(nom, dataclasses.replace(g.tenseurs[nom], **champs))

        self._refus(lm, sans_cle("llama.block_count"), "llama.block_count absente")
        self._refus(lm, sans_cle("llama.attention.layer_norm_rms_epsilon"), "layer_norm_rms_epsilon")
        self._refus(lm, cle("llama.expert_count", 8), "experts")
        self._refus(qw, cle("qwen2.rope.scaling.type", "yarn"), "yarn")
        self._refus(lm, cle("llama.attention.head_count_kv", 3), "GQA")
        self._refus(lm, cle("llama.attention.head_count_kv", [2, 1]), "varie d'une couche à l'autre")
        self._refus(lm, cle("llama.vocab_size", 99), "vocab_size")
        self._refus(lm, lambda g: g.tenseurs.pop("blk.1.ffn_up.weight"), "blk.1.ffn_up.weight absent")
        self._refus(qw, lambda g: g.tenseurs.pop("blk.1.attn_k.bias"), "blk.1.attn_k.bias absent")
        self._refus(lm, tenseur("blk.0.attn_k.weight", dims=(256, 64)), "attendu (128, 256)")
        self._refus(lm, tenseur("blk.1.attn_q.weight", type=34), "TQ1_0")         # format que quants.py ne décode pas
        self._refus(lm, tenseur("rope_freqs.weight", dims=(16,)), "rope_freqs.weight")
        with self.assertRaises(A.ArchitectureInconnue):
            L.lire_hyper(type("G", (), {"meta": {"general.architecture": "gpt2"}, "tenseurs": {}})())
        with self.assertRaises(ModeleNonPrisEnCharge):
            L.Llama().charger(ouvrir(lm), None)
        with mock.patch.object(L, "NUMPY_MAX_OCTETS", 1000), self.assertRaises(ModeleNonPrisEnCharge) as e:
            L.Llama().charger(ouvrir(lm), REF)                               # « vrai » modèle sur la référence numpy
        self.assertIn("réservée aux miniatures", str(e.exception))
        with self.assertRaises(ModeleNonPrisEnCharge):                         # q8_0 : largeur multiple de 32
            g = ouvrir(lm)
            g.meta["llama.attention.key_length"] = g.meta["llama.attention.value_length"] = 8
            g.meta["llama.attention.head_count_kv"] = 1
            g.meta["llama.rope.dimension_count"] = 8
            L.Llama().charger(g, REF, A.Plan(type_kv="q8_0"))

    def test_registre(self):
        for nom in ("llama", "qwen2", "mistral"):
            self.assertIs(A.classe(nom), L.Llama)
        self.assertIsInstance(charger(miniature("qwen2")), L.Llama)


class TestCalcul(unittest.TestCase):
    def _contre_la_main(self, chemin, tol=2e-5, echelle_rope=1.0, changer=None, **plan):
        g = ouvrir(chemin)
        if changer:
            changer(g)
        arch = A.ouvrir(g, REF, A.Plan(**({"type_kv": "f32"} | plan)))
        ids = ids_aleatoires(arch, 24)
        obtenu = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
        attendu = avant_a_la_main(g, ids, echelle_rope)
        self.assertEqual(obtenu.shape, (24, arch.vocabulaire))
        self.assertEqual(obtenu.dtype, np.float32)
        self.assertLess(_ecart(obtenu, attendu), tol)
        return arch, ids, obtenu

    def test_llama_contre_numpy_a_la_main(self):
        self._contre_la_main(miniature("llama", "tous"))                      # RoPE normal + rope_freqs (llama3)
        self._contre_la_main(miniature("llama", dim_tete=32))                 # key_length ≠ E / H

    def test_qwen2_contre_numpy_a_la_main(self):
        self._contre_la_main(miniature("qwen2", FORMATS_QWEN2))               # RoPE neox + biais q, k, v

    def test_plongements_lies(self):
        chemin = variante("qwen2", "qwen2-lies", sans=("output.weight",))
        arch, _, _ = self._contre_la_main(chemin)
        self.assertTrue(arch.h.lies)
        self.assertIs(arch.sortie, arch.emb)

    def test_rope_partielle_et_interpolation_lineaire(self):
        def partielle(g):
            g.meta["qwen2.rope.dimension_count"] = 32
        self._contre_la_main(miniature("qwen2"), changer=partielle)

        def lineaire(g):
            g.meta["qwen2.rope.scaling.type"] = "linear"
            g.meta["qwen2.rope.scaling.factor"] = 4.0
        arch, _, _ = self._contre_la_main(miniature("qwen2"), echelle_rope=0.25, changer=lineaire)
        self.assertEqual(arch.h.rope_echelle, 0.25)

    def test_mistral_comme_llama(self):
        """Clés « mistral.* » et mêmes poids : mêmes logits que la miniature llama."""
        a, b = charger(variante("llama", "llama-q8"), type_kv="f32"), charger(
            variante("llama", "mistral-q8", renommer="mistral"), type_kv="f32")
        self.assertEqual(b.h.arch, "mistral")
        ids = ids_aleatoires(a, 12)
        self.assertTrue(np.array_equal(a.avancer(ids, a.etat_neuf()), b.avancer(ids, b.etat_neuf())))

    def test_un_appel_par_morceaux_jeton_par_jeton(self):
        """Lire en un appel, par morceaux (appels et passes internes de `morceau` jetons) ou jeton par jeton donne les
        mêmes logits : le générateur lit les longs prompts par morceaux."""
        for chemin in (miniature("llama", "tous"), miniature("qwen2", FORMATS_QWEN2)):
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
            self.assertLess(_ecart(arch.avancer(ids, arch.etat_neuf()), un[-1:]), 1e-5)
            self.assertEqual((etat.longueur, etat.ids), (30, ids))

    def test_jeton_de_generation_par_rejouable(self):
        """Un jeton de génération passe par F.rejouable (vue de capacité fixe, pos_q = position) : mêmes logits que la
        passe ordinaire qui lit les n premières places, y compris quand la capacité change."""
        appels = []

        class Espion(type(REF)):
            def rejouable(self, fonction):
                def rejouee(*args):
                    appels.append(self.forme(args[2][0])[0])
                    return fonction(*args)
                return rejouee

        g = ouvrir(miniature("qwen2", FORMATS_QWEN2))
        with mock.patch.object(L, "PAS_CACHE", 8):
            a, b = A.ouvrir(g, Espion(), A.Plan(type_kv="f16")), A.ouvrir(g, REF, A.Plan(type_kv="f16"))
            b.rejouer = False
            ids = ids_aleatoires(a, 20)
            ea, eb = a.etat_neuf(), b.etat_neuf()
            a.avancer(ids[:3], ea), b.avancer(ids[:3], eb)
            for i in ids[3:]:
                self.assertLess(_ecart(a.avancer([i], ea), b.avancer([i], eb)), 1e-6)
        self.assertEqual(len(appels), 17)
        self.assertEqual(sorted(set(appels)), [8, 16, 24])                  # capacité par paliers : 8, puis 16, 24

    def test_caches_f16_et_q8_0(self):
        """Caches KV f16 et q8_0 (celui d'Ollama dans R0) : contre la référence à la main qui arrondit k et v de même,
        et proches du cache f32 (une miniature à poids aléatoires amplifie les écarts : q8_0 à quelques %)."""
        chemin = miniature("qwen2", FORMATS_QWEN2)
        arch32 = charger(chemin, type_kv="f32")
        ids = ids_aleatoires(arch32, 20)
        ref = arch32.avancer(ids, arch32.etat_neuf(), tous_les_logits=True)
        g = ouvrir(chemin)
        for type_kv, tol in (("f16", 3e-3), ("q8_0", 0.15)):
            arch = charger(chemin, type_kv=type_kv)
            etat = arch.etat_neuf()
            obtenu = arch.avancer(ids, etat, tous_les_logits=True)
            self.assertEqual(REF.type_de(etat.couches[0]["K"]), type_kv)
            self.assertLess(_ecart(obtenu, avant_a_la_main(g, ids, type_kv=type_kv)), 1e-4)
            self.assertLess(_ecart(obtenu, ref), tol)

    def test_refuse_images_et_jetons_hors_vocabulaire(self):
        arch = charger(miniature("llama"))
        with self.assertRaises(ValueError):
            arch.avancer([1], arch.etat_neuf(), images=[np.zeros((2, 2))])
        with self.assertRaises(ValueError):
            arch.avancer([arch.vocabulaire], arch.etat_neuf())
        with self.assertRaises(ValueError):
            arch.avancer([], arch.etat_neuf())


class TestEtat(unittest.TestCase):
    def test_copie_d_etat_independante(self):
        arch = charger(miniature("qwen2", FORMATS_QWEN2))
        ids = ids_aleatoires(arch, 20)
        etat = arch.etat_neuf()
        arch.avancer(ids[:10], etat)
        instantane = arch.copier_etat(etat)
        autre = arch.copier_etat(etat)
        arch.avancer([1, 2, 3], autre)                                      # branche abandonnée
        suite = arch.avancer(ids[10:], etat)
        reprise = arch.avancer(ids[10:], instantane)
        self.assertTrue(np.array_equal(suite, reprise))
        self.assertEqual((instantane.longueur, autre.longueur, etat.longueur), (20, 13, 20))
        self.assertEqual(instantane.ids, ids)
        self.assertIsNot(instantane.couches[0]["K"], etat.couches[0]["K"])

    def test_tronquer(self):
        """Instantané pris après coup (generateur.py) : l'état de 20 jetons tronqué à 12, puis les 8 suivants relus,
        donne les logits d'une lecture directe ; l'état d'origine n'est pas touché."""
        arch = charger(miniature("qwen2", FORMATS_QWEN2))
        ids = ids_aleatoires(arch, 20)
        etat = arch.etat_neuf()
        direct = arch.avancer(ids, etat, tous_les_logits=True)
        self.assertTrue(arch.tronquable(20, 12) and not arch.tronquable(20, 21))
        court = arch.tronquer(etat, 12)
        self.assertEqual((court.longueur, court.ids, etat.longueur), (12, ids[:12], 20))
        suite = arch.avancer(ids[12:], court, tous_les_logits=True)
        self.assertLess(_ecart(suite, direct[12:]), 1e-5)
        self.assertLess(_ecart(arch.avancer([5], etat), arch.avancer([5], arch.tronquer(etat, 20))), 1e-6)

    def test_le_cache_grandit_sans_recharger(self):
        for type_kv in ("f16", "q8_0"):
            with mock.patch.object(L, "PAS_CACHE", 8):
                arch = charger(miniature("llama"), contexte=40, type_kv=type_kv)
                ids = ids_aleatoires(arch, 40)
                un = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
                etat = arch.etat_neuf()
                self.assertEqual(arch.capacite(etat), 0)
                arch.avancer(ids[:5], etat)
                self.assertEqual(arch.capacite(etat), 8)
                avant = REF.vers_numpy(REF.vue(etat.couches[1]["V"], 0, 0, 5))
                capacites, logits = [], []
                for i in ids[5:]:
                    logits.append(arch.avancer([i], etat))
                    capacites.append(arch.capacite(etat))
                self.assertEqual(sorted(set(capacites)), [8, 16, 24, 40])     # au moins de moitié, jusqu'au contexte
                # positions déjà écrites recopiées à l'identique (q8_0 : requantifier une valeur Q8_0 la redonne)
                self.assertTrue(np.array_equal(REF.vers_numpy(REF.vue(etat.couches[1]["V"], 0, 0, 5)), avant))
                self.assertLess(_ecart(logits[-1], un[-1:]), 1e-5)
                with self.assertRaises(ValueError) as e:                     # contexte dépassé : état inchangé
                    arch.avancer([1], etat)
                self.assertIn("contexte dépassé", str(e.exception))
                self.assertEqual(etat.longueur, 40)

    def test_instantanes_du_generateur(self):
        """GenerateurLumen garde l'état avant chaque « <|im_start|> » (copier_etat) et reprend une conversation à
        partir de là : même réponse qu'un générateur neuf qui relit tout."""
        chemin = miniature("qwen2", FORMATS_QWEN2)
        arch = charger(chemin, contexte=256)
        debut = Tokeniseur(ouvrir(chemin).meta).encoder("<|im_start|>")[0]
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
        self.assertEqual(neuf.reutilises, 0)

    def test_memoire_econome(self):
        arch = charger(miniature("llama"))
        self.assertEqual(arch.instantanes, 4)
        self.assertEqual(arch.changer_memoire("econome")["instantanes_max"], 2)
        self.assertEqual(arch.instantanes, 2)
        with self.assertRaises(ValueError):
            arch.changer_memoire("turbo")


class TestVerifierR0(unittest.TestCase):
    PROMPT = "<|im_start|>user\nBonjour, écris un poème.<|im_end|>\n<|im_start|>assistant\n"

    @classmethod
    def _reference(cls, chemin: Path, mots: int = 10, force: dict[int, int] | None = None) -> tuple[Path, dict]:
        """Une fausse référence R0 relevée sur nos propres sorties pour la miniature `chemin` : à chaque mot le plus
        probable, sauf aux mots i de `force`, où elle prend le (force[i] + 1)-ième (une « référence » qui a tranché
        autrement une quasi-égalité), puis continue de là."""
        force = force or {}
        g = ouvrir(chemin)
        arch, tok = A.ouvrir(g, REF, A.Plan(type_kv="f32")), Tokeniseur(g.meta)
        ids = tok.encoder_prompt(cls.PROMPT)
        etat = arch.etat_neuf()
        logits, jetons = arch.avancer(ids, etat), []
        for k in range(mots):
            lp = verifier_r0.log_softmax(logits[-1])
            i = int(np.argsort(-lp)[force.get(k, 0)])
            jetons.append({"jeton": tok.decoder([i]), "logprob": float(lp[i]), "octets": list(tok.octets([i])),
                           "top": [[tok.decoder([int(j)]), float(lp[j])] for j in np.argsort(-lp)[:5]]})
            logits = arch.avancer([i], etat)
        ref = {"modele": "miniature:qwen2", "famille": "qwen2", "architecture": "qwen2",
               "reglages": {"OLLAMA_KV_CACHE_TYPE": "q8_0"},
               "configs": {"gpu": {"chargement": {"fichiers": {"modele": str(chemin)}}}},
               "tests": [{"id": "court", "prompt_rendu": cls.PROMPT, "jetons_prompt": len(ids), "logprobs": jetons,
                          "texte": "".join(j["jeton"] for j in jetons)}]}
        sortie = DOSSIER / f"ollama-miniature-qwen2-{len(force)}.json"
        sortie.write_text(json.dumps(ref, ensure_ascii=False), encoding="utf-8")
        return sortie, ref

    def test_rejeu_d_une_reference(self):
        chemin = miniature("qwen2", FORMATS_QWEN2)
        fichier, _ = self._reference(chemin)
        with contextlib.redirect_stdout(io.StringIO()) as sortie:
            code = verifier_r0.main(["--reference", str(fichier), "--backend", "numpy", "--tests", "court",
                                     "--mots", "10", "--kv", "f32", "--sans-fichier"])
        self.assertEqual(code, 0, sortie.getvalue())
        self.assertIn("10/10 mots identiques", sortie.getvalue())
        self.assertIn("→ JUSTE", sortie.getvalue())

    def test_ecart_puis_chemin_de_la_reference(self):
        """La référence a pris un autre mot au mot 3 : un seul écart (on suit ensuite son chemin), quasi-égalité si
        notre mot est dans son top avec moins de 0,3 d'écart ; hors de son top, c'est un vrai écart."""
        chemin = miniature("qwen2", FORMATS_QWEN2)
        _, ref = self._reference(chemin, force={3: 1})
        g = ouvrir(chemin)
        arch, tok = A.ouvrir(g, REF, A.Plan(type_kv="f32")), Tokeniseur(g.meta)
        vocab = verifier_r0.Vocabulaire(tok, len(tok.jetons))
        t = ref["tests"][0]
        ids, note = verifier_r0.ids_du_prompt(tok, t["prompt_rendu"], t["jetons_prompt"])
        self.assertEqual(note, "")
        r = verifier_r0.rejouer(arch, tok, vocab, ids, t["logprobs"], 10)
        self.assertEqual((r["mots"], r["identiques"], [e["i"] for e in r["ecarts"]]), (10, 9, [3]))
        self.assertTrue(r["ecarts"][0]["quasi_egalite"])
        self.assertLess(r["ecart_moyen"], 1e-5)
        attendus = json.loads(json.dumps(t["logprobs"]))
        attendus[3]["top"] = attendus[3]["top"][1:]                          # notre mot absent du top de la référence
        r = verifier_r0.rejouer(arch, tok, vocab, ids, attendus, 10)
        self.assertFalse(r["ecarts"][0]["quasi_egalite"])
        self.assertFalse(verifier_r0.verdict([r])["juste"])

    def test_garde_fous(self):
        petit = miniature("llama")
        with self.assertRaises(SystemExit):
            verifier_r0._garde_fous("mlx", False, petit)                     # puce graphique sans --puce
        verifier_r0._garde_fous("numpy", False, petit)                       # miniature : permis
        if VRAI_QWEN2.exists():
            with self.assertRaises(SystemExit) as e:
                verifier_r0._garde_fous("numpy", False, VRAI_QWEN2)           # vrai 7B sur numpy : jamais
            self.assertIn("jamais un vrai modèle", str(e.exception))

    def test_verdict(self):
        v = verifier_r0.verdict([{"mots": 32, "identiques": 31, "ecart_moyen": 0.01,
                                  "ecarts": [{"quasi_egalite": True}]}] * 3)
        self.assertEqual((v["mots"], v["identiques"], v["juste"]), (96, 93, True))
        v = verifier_r0.verdict([{"mots": 32, "identiques": 31, "ecart_moyen": 0.01,
                                  "ecarts": [{"quasi_egalite": False}]}] * 3)
        self.assertFalse(v["juste"])
        v = verifier_r0.verdict([{"mots": 32, "identiques": 29, "ecart_moyen": 0.01,
                                  "ecarts": [{"quasi_egalite": True}] * 3}] * 3)
        self.assertFalse(v["juste"])                                         # 87/96 < 90/96


if __name__ == "__main__":
    unittest.main()
