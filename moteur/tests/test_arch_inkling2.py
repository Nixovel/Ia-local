# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie l'architecture inkling2_loop écrite contre F (lumen_moteur/architectures/inkling2.py, lot A5) sur des GGUF
miniatures à poids aléatoires (tests/fabrique.py) et le backend de référence numpy : sans MLX, sans puce graphique.

  TestHyper        dimensions lues dans l'en-tête (miniature, et le vrai Inkling-2-Mini s'il est là : en-tête seul),
                   ordre des visites de la boucle, refus propres, registre
  TestCalcul       logits contre une implémentation « à la main » en NumPy pur écrite ici (boucles, contrôleurs,
                   requêtes de résidu, convolutions et leurs prises, attention relative à fenêtre et à puits par
                   requête, écrêtages, τ, experts situ, plafonnement doux) ; en un appel, par morceaux (caches
                   circulaires qui tournent) et jeton par jeton ; caches f16 et q8_0
  TestEtat         copie d'état indépendante, contexte dépassé, instantanés du générateur
  TestOps          opérations proposées pour F (architectures/inkling2_ops.py) : référence NumPy = repli F
  TestVraiModele   (sur demande : LUMEN_A5_VRAI=1) le vrai modèle contre la référence R0 d'Ollama, sur un backend
                   rapide (LUMEN_CALCUL, ggml-cpu par défaut), jamais sur numpy ni sur la puce graphique

Lancer : cd moteur && nice -n 19 .venv/bin/python -m unittest tests.test_arch_inkling2 -v
"""
from __future__ import annotations

import importlib.util
import json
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

import fabrique  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul  # noqa: E402
from lumen_moteur.architectures import inkling2 as I  # noqa: E402
from lumen_moteur.architectures import inkling2_ops as O  # noqa: E402
from lumen_moteur.catalogue import ModeleNonPrisEnCharge  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402
from lumen_moteur.serveur import Echantillonnage  # noqa: E402

REF = calcul.charger("numpy")
ARCH = "inkling2_loop"
VRAI = fabrique.VRAIS[ARCH][0]                       # Inkling-2-Mini Q4_K_M (Ollama, manifests-v2 seulement)
FORMATS_VRAIS = ("Q8_0", "Q4_K", "Q5_0")             # ceux du vrai modèle (§ 8)


def _ecart(obtenu, attendu) -> float:
    o, a = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    if o.shape != a.shape:
        return math.inf
    return float(np.abs(o - a).max() / max(float(np.abs(a).max()), 1e-30))


# ---------------------------------------------------------------------------------------------------------------
# Inkling 2 « à la main », en NumPy pur (float64), sans F ni inkling2.py : toute la séquence d'un coup, masques et
# biais explicites, une boucle Python par jeton pour les experts.

def _w(g, nom: str) -> np.ndarray:
    t = g.tenseurs[nom]
    return decoder(t.nom_type, g.octets(nom)).astype(np.float64).reshape(tuple(reversed(t.dims)))


def _rms(x, w=None, eps=1e-6):
    y = x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return y if w is None else y * w


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _cache(x: np.ndarray, type_kv: str) -> np.ndarray:
    """Ce qu'un cache KV rend de x (T, têtes, D) : arrondi f16, Q8_0 par lignes, ou tel quel."""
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


def avant_a_la_main(g, ids, type_kv: str = "f32") -> np.ndarray:
    """Logits de tous les jetons `ids`, lus d'un coup depuis le début, d'un GGUF inkling2_loop."""
    m = g.meta
    a = ARCH + "."

    def un(v):
        return v[0] if isinstance(v, list) else v

    L, E = m[a + "block_count"], m[a + "embedding_length"]
    H, Hkv, D = un(m[a + "attention.head_count"]), un(m[a + "attention.head_count_kv"]), m[a + "attention.key_length"]
    eps, W, Kc, B = m[a + "attention.layer_norm_rms_epsilon"], m[a + "attention.sliding_window"], \
        m[a + "shortconv.l_cache"], m[a + "attn_res.block_size"]
    fenetre_c = m[a + "attention.sliding_window_pattern"]
    debut, fin, tours = m[a + "loop.start"], m[a + "loop.end"], m[a + "loop.count"]
    k_actifs, Vu = m[a + "expert_used_count"], m[a + "vocab_size_unpadded"]
    ext_complete = m[a + "attention.relative_extent"]
    qk, rc = m[a + "attention.qk_clip"], m[a + "attention.relative_clip"]
    plancher, alpha = m[a + "attention.log_scale_floor"], m[a + "attention.log_scale_alpha"]
    beta, beta_l = m[a + "activation.situ_beta"], m[a + "activation.situ_linear_beta"]
    ech_exp, cap = m.get(a + "expert_weights_scale", 1.0), m.get(a + "final_logit_softcapping", 0.0)
    ids = np.asarray(ids)
    T = len(ids)
    p = np.arange(T)
    dist = p[:, None] - p[None, :]                                    # d = i − j
    tau = 1 + alpha * np.log(np.maximum(1.0, (p + 1.0) / plancher))

    def ecreter(x, s, t):
        x = x if s is None else x * s
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        return np.where(n > t, x * t / np.where(n > 0, n, 1), x)

    def conv(y, w, prises=None):
        """Convolution causale en profondeur sur toute la séquence (zéros avant le début), avec le résidu."""
        X = np.concatenate([np.zeros((Kc - 1, y.shape[1])), y])
        z = sum(w[:, j] * X[j : j + T] for j in range(Kc))
        if prises is not None:
            nh = prises.shape[1] // Kc
            pr = prises.reshape(T, nh, Kc)
            for lag in range(Kc):
                passe = X[Kc - 1 - lag : Kc - 1 - lag + T].reshape(T, nh, -1)        # y_{t − lag}
                z = z + (passe * pr[:, :, lag : lag + 1]).reshape(T, -1)
        return (y + z) / math.sqrt(Kc * (2 if prises is not None else 1) + 1)

    def melange(blocs, x, Q):
        S = np.stack([_rms(b) for b in blocs] + [_rms(x)], axis=1)                  # (T, ns, E)
        s = np.einsum("qe,tse->tqs", Q.reshape(-1, E), S) / math.sqrt(E)
        s = np.exp(s - s.max(axis=-1, keepdims=True))
        return np.einsum("tqs,tse->tqe", s / s.sum(axis=-1, keepdims=True), S)

    def controle(e, msg, b, nom):
        porte = np.concatenate([_rms(e), _rms(msg)], axis=-1) @ _w(g, f"{b}loop_{nom}_ctrl_down.weight").T
        oubli = np.tanh(porte @ _w(g, f"{b}loop_{nom}_ctrl_forget.weight").T)
        gain = np.tanh(porte @ _w(g, f"{b}loop_{nom}_ctrl_gain.weight").T)
        return (1 - oubli) * e + gain * msg

    def experts(f, b):
        gu, dn = _w(g, b + "ffn_gate_up_exps.weight"), _w(g, b + "ffn_down_exps.weight")
        prob = _sig(f @ _w(g, b + "ffn_gate_inp.weight").T)
        biais = _w(g, b + "exp_probs_b.bias") if b + "exp_probs_b.bias" in g.tenseurs else 0.0
        Fh = gu.shape[1] // 2
        y = np.zeros_like(f)
        for t in range(T):
            choix = np.argsort(-(prob[t] + biais), kind="stable")[:k_actifs]
            poids = prob[t, choix] / prob[t, choix].sum() * ech_exp
            for e, w in zip(choix, poids):
                h = gu[e] @ f[t]
                porte, haut = h[:Fh], h[Fh:]
                act = beta * np.tanh(porte / beta) * _sig(porte) * beta_l * np.tanh(haut / beta_l)
                y[t] += w * (dn[e] @ act)
        return y

    def couche(c, x, blocs, messages=None):
        b = f"blk.{c}."
        glissante = bool(fenetre_c[c])
        if c:
            mel = melange(blocs, x, _w(g, b + "attn_res_query.weight"))
            entrees = [mel[:, 0 if glissante else j] for j in range(3)]
        else:
            entrees = [x, x, x]
        if messages is not None:
            entrees = [controle(e, messages[:, j], b, n) for j, (e, n) in enumerate(zip(entrees, "qkv"))]
        if glissante:
            entrees = [_rms(e, _w(g, b + "attn_norm.weight"), eps) for e in entrees]
        else:
            entrees = [_rms(e, _w(g, b + f"attn_{n}_inp_norm.weight"), eps) for e, n in zip(entrees, "qkv")]
        eq, ek, ev = entrees
        prises = (None, None) if glissante else (ek @ _w(g, b + "attn_k_conv_proj.weight").T,
                                                 ev @ _w(g, b + "attn_v_conv_proj.weight").T)
        q = ecreter((eq @ _w(g, b + "attn_q.weight").T).reshape(T, H, D), _w(g, b + "attn_q_clip.weight"), qk)
        k = conv(ek @ _w(g, b + "attn_k.weight").T, _w(g, b + "attn_k_conv.weight"), prises[0])
        k = _cache(ecreter(k.reshape(T, Hkv, D), None, qk), type_kv)
        v = conv(ev @ _w(g, b + "attn_v.weight").T, _w(g, b + "attn_v_conv.weight"), prises[1])
        v = _cache(_rms(v.reshape(T, Hkv, D), None, eps), type_kv)
        r = ecreter((eq @ _w(g, b + "attn_rel.weight").T).reshape(T, H, -1), _w(g, b + "attn_rel_clip.weight"), rc)
        if not glissante:
            q, r = q * tau[:, None, None], r * tau[:, None, None]
        biais = _w(g, b + "attn_rel_bias.weight")                                      # (étendue, R)
        ext = W if glissante else ext_complete
        puits = eq @ _w(g, b + "attn_sink_proj.weight").T                             # (T, H)
        kk, vv = np.repeat(k, H // Hkv, axis=1), np.repeat(v, H // Hkv, axis=1)
        o = np.zeros((T, H, D))
        for hd in range(H):
            s = q[:, hd] @ kk[:, hd].T / math.sqrt(D)
            rel = r[:, hd] @ biais.T                                                    # (T, étendue)
            dans = (dist >= 0) & (dist < ext)
            s = s + np.where(dans, np.take_along_axis(rel, np.clip(dist, 0, ext - 1), axis=1), 0.0)
            visible = dist >= 0
            if glissante:
                visible &= dist < W
            s = np.where(visible, s, -np.inf)
            mx = np.maximum(s.max(axis=1), puits[:, hd])
            e = np.exp(s - mx[:, None])
            o[:, hd] = (e @ vv[:, hd]) / (e.sum(axis=1) + np.exp(puits[:, hd] - mx))[:, None]
        o = o.reshape(T, -1) * _sig(eq @ _w(g, b + "attn_gate.weight").T)
        att = conv(o @ _w(g, b + "attn_output.weight").T, _w(g, b + "attn_post_conv.weight"))
        if c % B == 0:
            blocs.append(x)
            x = att
        else:
            x = x + att
        f = melange(blocs, x, _w(g, b + "ffn_res_query.weight"))[:, 0]
        if messages is not None:
            f = controle(f, messages[:, 3], b, "ffn")
        f = experts(_rms(f, _w(g, b + "ffn_norm.weight"), eps), b)
        return x + conv(f, _w(g, b + "ffn_post_conv.weight"))

    x = _rms(_w(g, "token_embd.weight")[ids], _w(g, "token_embd_norm.weight"), eps)
    blocs: list = []
    for c in range(debut):
        x = couche(c, x, blocs)
    prelude, blocs_prelude = x, list(blocs)
    for tour in range(tours):
        if tour == 0:
            for c in range(debut, fin):
                x = couche(c, x, blocs)
            continue
        banque, sortie = blocs[len(blocs_prelude) + 1 :], x                          # le tour précédent
        x, blocs = prelude, list(blocs_prelude)
        for c in range(debut, fin):
            msgs = melange(banque, sortie, _w(g, f"blk.{c}.loop_msg_query.weight"))     # (T, 4, E)
            x = couche(c, x, blocs, msgs)
    for c in range(fin, L):
        x = couche(c, x, blocs)
    y = _rms(melange(blocs, x, _w(g, "output_res_query.weight"))[:, 0], _w(g, "output_norm.weight"), eps)
    z = y @ _w(g, "output.weight").T
    if cap:
        z = cap * np.tanh(z / cap)
    return z[:, :Vu]


# ---------------------------------------------------------------------------------------------------------------
# Miniatures

_DOSSIER = tempfile.TemporaryDirectory(prefix="lumen-a5-")
DOSSIER = Path(_DOSSIER.name)


def tearDownModule():
    fabrique.ranger(_DOSSIER)                # miniatures encore projetées : sous Windows, elles ne s'effacent pas


def miniature(formats="Q8_0", **tailles) -> Path:
    return fabrique.fabriquer(ARCH, formats, DOSSIER, gabarit="maison", **tailles)


def variante(nom: str, formats="Q8_0", cles: dict | None = None, sans=(), **tailles) -> Path:
    """Une miniature modifiée : clés « inkling2_loop.* » changées (valeur None : retirée), tenseurs `sans` retirés."""
    plan = fabrique.planifier(ARCH, formats, gabarit="maison", **tailles)
    meta = dict(plan.meta)
    for c, v in (cles or {}).items():
        cle = ARCH + "." + c
        if v is None:
            meta.pop(cle, None)
        elif isinstance(v, fabrique.Valeur):
            meta[cle] = v
        else:
            meta[cle] = fabrique.Valeur(meta[cle].type, v, getattr(meta[cle], "elements", None)) \
                if cle in meta else fabrique.Valeur(fabrique.F32, float(v))
    return fabrique.ecrire(DOSSIER / f"{nom}.gguf", meta, [t for t in plan.tenseurs if t.nom not in sans])


def charger(chemin, morceau: int | None = None, **plan) -> I.Inkling2:
    arch = I.Inkling2()
    if morceau:
        arch.morceau = morceau
    arch.charger(ouvrir(chemin), REF, A.Plan(**plan))
    return arch


def ids_aleatoires(arch, n: int, graine: int = 7) -> list[int]:
    return np.random.default_rng(graine).integers(0, arch.vocabulaire, n).tolist()


# ---------------------------------------------------------------------------------------------------------------

class TestHyper(unittest.TestCase):

    def test_dimensions_de_la_miniature(self):
        h = I.lire_hyper(ouvrir(miniature(), leger=True))
        t = fabrique.DEFAUTS[ARCH]
        self.assertEqual((h.couches, h.plongement, h.tetes, h.tetes_kv, h.dim_tete),
                         (t["couches"], t["plongement"], t["tetes"], t["tetes_kv"], t["dim_tete"]))
        self.assertEqual((h.debut, h.fin, h.tours, h.bloc, h.noyau), (3, 6, 3, 3, 4))
        self.assertEqual(h.glissantes, tuple((c + 1) % 3 != 0 for c in range(9)))
        self.assertEqual(h.cases, 9 + 2 * 3)
        self.assertLessEqual(h.vocabulaire, h.vocab_bourre)

    def test_ordre_des_visites(self):
        h = I.lire_hyper(ouvrir(miniature(), leger=True))
        v = h.visites()
        self.assertEqual(len(v), h.cases)
        self.assertEqual(sorted(c for c, _, _ in v), list(range(h.cases)))         # chaque case une fois
        self.assertEqual([c for _, c, _ in v], [0, 1, 2] + [3, 4, 5] * 3 + [6, 7, 8])
        self.assertEqual([t for _, _, t in v], [0] * 3 + [0] * 3 + [1] * 3 + [2] * 3 + [0] * 3)
        self.assertEqual([h.physique(c) for c, _, _ in v], [c for _, c, _ in v])

    @unittest.skipUnless(VRAI.exists(), "Inkling-2-Mini absent de cette machine")
    def test_en_tete_du_vrai_modele(self):
        """En-tête seul (lecture légère), jamais les poids."""
        h = I.lire_hyper(ouvrir(VRAI, leger=True))
        self.assertEqual((h.couches, h.plongement, h.tetes, h.tetes_kv, h.dim_tete), (24, 2304, 24, 8, 128))
        self.assertEqual((h.experts, h.experts_actifs, h.ff_expert), (128, 8, 1152))
        self.assertEqual((h.debut, h.fin, h.tours, h.rang, h.bloc, h.noyau), (6, 18, 3, 64, 6, 4))
        self.assertEqual((h.vocabulaire, h.vocab_bourre, h.contexte), (200058, 201024, 1048576))
        self.assertEqual((h.fenetre, h.etendue, h.relatif), (1024, 1024, 16))
        self.assertEqual([c for c in range(24) if not h.glissantes[c]], [5, 11, 17, 23])
        self.assertEqual(h.cases, 48)
        self.assertEqual((h.plafond, h.echelle_experts, h.situ_beta, h.situ_lineaire), (30.0, 8.0, 4.0, 25.0))

    def _refus(self, chemin, attendu: str):
        with self.assertRaises(ModeleNonPrisEnCharge) as ctx:
            I.lire_hyper(ouvrir(chemin, leger=True))
        self.assertIn(attendu, str(ctx.exception))

    def test_refus_propres(self):
        self._refus(variante("sans_debut", cles={"loop.start": None}), "loop.start absente")
        self._refus(variante("coeur_hors_bloc", cles={"loop.start": 2}), "boucle [2, 6)")
        self._refus(variante("un_tour", cles={"loop.count": 1}), "en 1 tours")
        self._refus(variante("noyau_1", cles={"shortconv.l_cache": 1}), "l_cache = 1")
        self._refus(variante("sans_gain", sans=("blk.4.loop_k_ctrl_gain.weight",)),
                    "blk.4.loop_k_ctrl_gain.weight absent")
        self._refus(variante("sans_res", sans=("blk.2.attn_res_query.weight",)), "blk.2.attn_res_query.weight absent")
        tetes = fabrique.Valeur(fabrique.TABLEAU, [4] * 8 + [2], fabrique.I32)
        self._refus(variante("tetes_variables", cles={"attention.head_count": tetes}), "varie d'une couche")
        self._refus(variante("motif_court", cles={"attention.sliding_window_pattern": fabrique.Valeur(
            fabrique.TABLEAU, [True] * 4, fabrique.BOOL)}), "sliding_window_pattern")
        self._refus(variante("vocab", cles={"vocab_size_unpadded": 100000}), "vocab_size_unpadded = 100000")

    def test_autres_refus(self):
        with self.assertRaises(A.ArchitectureInconnue):
            I.lire_hyper(ouvrir(fabrique.fabriquer("llama", "Q8_0", DOSSIER, gabarit="maison"), leger=True))
        with self.assertRaises(ModeleNonPrisEnCharge):
            I.Inkling2().charger(ouvrir(miniature()), None)
        with mock.patch.object(I, "NUMPY_MAX_OCTETS", 1000):
            with self.assertRaises(ModeleNonPrisEnCharge):
                charger(miniature())

    def test_tenseurs_de_vision_ignores(self):
        """Un projecteur fusionné dans le fichier (tenseurs « v.* », « mm.* ») ne gêne pas le texte (lot V3)."""
        plan = fabrique.planifier(ARCH, "Q8_0", gabarit="maison")
        vision = [fabrique.TenseurEcrit(nom, (32, 8), "F32", np.zeros(32 * 8, np.float32).tobytes())
                  for nom in ("v.patch_embd.weight", "v.blk.0.attn_q.weight", "mm.0.weight")]
        avec = fabrique.ecrire(DOSSIER / "avec_vision.gguf", plan.meta, plan.tenseurs + vision)
        sans = miniature()
        ids = ids_aleatoires(charger(sans), 10)
        a, b = charger(avec), charger(sans)
        self.assertLess(_ecart(a.avancer(ids, a.etat_neuf()), b.avancer(ids, b.etat_neuf())), 1e-7)

    def test_registre(self):
        self.assertIs(A.classe(ARCH), I.Inkling2)
        self.assertIn(ARCH, A.connues())
        arch = A.ouvrir(ouvrir(miniature()), REF)
        self.assertIsInstance(arch, I.Inkling2)
        self.assertFalse(arch.vision)


class TestCalcul(unittest.TestCase):

    def _contre_la_main(self, chemin, n=100, tol=5e-5, **plan):
        """tol : écart relatif au plus grand logit ; en f32, ~1e-5 d'arrondis accumulés sur 15 visites de couches."""
        g = ouvrir(chemin)
        arch = charger(chemin, **dict(dict(type_kv="f32"), **plan))
        ids = ids_aleatoires(arch, n)
        obtenu = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
        attendu = avant_a_la_main(g, ids, plan.get("type_kv", "f32"))
        self.assertEqual(obtenu.shape, (n, arch.vocabulaire))
        self.assertLess(_ecart(obtenu, attendu), tol)
        return arch, ids, obtenu

    def test_contre_numpy_a_la_main(self):
        """100 jetons : plus que la fenêtre (64) et l'étendue du biais relatif (64)."""
        self._contre_la_main(miniature())

    def test_banque_non_vide(self):
        """Cœur de deux blocs ([3, 9), blocs de 3), comme le vrai modèle ([6, 18), blocs de 6) : la banque des messages
        des tours suivants contient le premier bloc du cœur (dans la miniature par défaut, elle est vide)."""
        chemin = miniature(couches=12, boucle_debut=3, boucle_fin=9)
        arch, _, _ = self._contre_la_main(chemin, n=70, tol=2e-4)                    # 24 visites : plus d'arrondis
        self.assertEqual(arch.h.cases, 12 + 2 * 6)

    def test_formats_du_vrai_modele(self):
        self._contre_la_main(miniature(FORMATS_VRAIS), n=40)

    def test_ecretages_et_tau_actifs(self):
        """Seuils d'écrêtage bas (toujours atteints) et plancher de τ à 16 positions (τ > 1 dès la 16e)."""
        chemin = variante("ecretages", cles={"attention.qk_clip": 0.5, "attention.relative_clip": 0.25,
                                             "attention.log_scale_floor": 16, "attention.log_scale_alpha": 0.5})
        arch, _, _ = self._contre_la_main(chemin, n=80)
        self.assertGreater(I.tau_np([79], arch.h.log_plancher, arch.h.log_alpha)[0], 1.5)

    def test_un_appel_par_morceaux_jeton_par_jeton(self):
        """Morceaux de 16 jetons : cache circulaire de 64 + 16 = 80 lignes, qui tourne sur 150 jetons."""
        chemin = miniature()
        un = charger(chemin, type_kv="f32")
        ids = ids_aleatoires(un, 150)
        ref = un.avancer(ids, un.etat_neuf(), tous_les_logits=True)
        petit = charger(chemin, morceau=16, type_kv="f32")
        self.assertEqual(petit.anneau, 80)
        e = petit.etat_neuf()
        morceaux = np.concatenate([petit.avancer(ids[a : a + 37], e, tous_les_logits=True) for a in range(0, 150, 37)])
        self.assertLess(_ecart(morceaux, ref), 1e-5)
        self.assertEqual(petit.F.forme(e.couches[0]["K"])[0], 80)                     # anneau à sa taille finale
        self.assertEqual(e.longueur, 150)
        self.assertEqual(e.ids, ids)
        e = petit.etat_neuf()
        un_a_un = np.concatenate([petit.avancer([i], e) for i in ids])
        self.assertLess(_ecart(un_a_un, ref), 1e-5)
        self.assertLess(_ecart(petit.avancer(ids, petit.etat_neuf()), ref[-1:]), 1e-5)

    def test_caches_f16_et_q8_0(self):
        """Contre la main sur 12 jetons seulement : avec des poids aléatoires, un écart d'un cran f16 sur une clé
        (arrondi f32 → f16 d'une valeur à la limite) est amplifié couche après couche et finit par changer le choix
        des experts (le seul arrondi f16 du cache déplace déjà les logits de 0,3 % au premier jeton) ; on vérifie
        donc la reproduction de l'arrondi sur un début de séquence, puis la cohérence par morceaux sur 60 jetons."""
        chemin = miniature()
        for type_kv in ("f16", "q8_0"):
            with self.subTest(type_kv=type_kv):
                self._contre_la_main(chemin, n=12, tol=2e-3, type_kv=type_kv)
                arch = charger(chemin, morceau=16, type_kv=type_kv)
                ids = ids_aleatoires(arch, 60)
                un = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
                e = arch.etat_neuf()
                pas = np.concatenate([arch.avancer(ids[a : a + 7], e, tous_les_logits=True) for a in range(0, 60, 7)])
                self.assertLess(_ecart(pas, un), 1e-4)

    def test_refuse_images_et_jetons_hors_vocabulaire(self):
        arch = charger(miniature())
        with self.assertRaises(ValueError):
            arch.avancer([1, 2], arch.etat_neuf(), images=[object()])
        with self.assertRaises(ValueError):
            arch.avancer([arch.vocabulaire], arch.etat_neuf())                          # rangée de bourrage
        with self.assertRaises(ValueError):
            arch.avancer([], arch.etat_neuf())


class TestEtat(unittest.TestCase):

    def test_copie_d_etat_independante(self):
        arch = charger(miniature())
        ids = ids_aleatoires(arch, 30)
        e = arch.etat_neuf()
        arch.avancer(ids[:20], e)
        copie = arch.copier_etat(e)
        a = arch.avancer(ids[20:], e)
        b = arch.avancer(ids[20:], copie)
        self.assertLess(_ecart(b, a), 1e-6)
        self.assertEqual(copie.ids, e.ids)
        self.assertIsNot(copie.couches[0]["cK"], e.couches[0]["cK"])

    def test_contexte_depasse(self):
        arch = charger(miniature(), contexte=32)
        e = arch.etat_neuf()
        arch.avancer(ids_aleatoires(arch, 30), e)
        with self.assertRaises(ValueError):
            arch.avancer([1, 2, 3], e)

    def test_instantanes_du_generateur(self):
        """Une conversation reprise depuis un instantané donne les mêmes mots qu'une lecture complète."""
        arch = charger(miniature(), morceau=16)
        rng = np.random.default_rng(3)
        bord = arch.vocabulaire - 1                                                    # frontière de message factice
        prompt = rng.integers(0, bord, 40).tolist() + [bord] + rng.integers(0, bord, 10).tolist()
        ech = Echantillonnage(temperature=0.0)
        gen = GenerateurLumen(arch, "mini", debut_reponse=bord, journal=lambda *_: None)
        premiers = list(gen.generer(prompt, 6, ech, set()))
        suite = prompt + premiers + [bord] + rng.integers(0, bord, 5).tolist()
        repris = list(gen.generer(suite, 6, ech, set()))
        self.assertGreater(gen.reutilises, 0)
        neuf = GenerateurLumen(arch, "mini", journal=lambda *_: None)
        self.assertEqual(repris, list(neuf.generer(suite, 6, ech, set())))

    def test_memoire_econome(self):
        arch = charger(miniature())
        self.assertEqual(arch.instantanes, 4)
        self.assertTrue(arch.changer_memoire("econome")["pris_en_compte"])
        self.assertEqual(arch.instantanes, 2)


class TestOps(unittest.TestCase):
    """Les opérations proposées pour F : la référence NumPy et le repli écrit avec F donnent le même résultat."""

    def test_situ(self):
        rng = np.random.default_rng(0)
        g, u = rng.normal(0, 8, (5, 7)), rng.normal(0, 40, (5, 7))
        attendu = O.situ_np(g, u, 4.0, 25.0)
        self.assertLess(_ecart(REF.vers_numpy(O.situ(REF, REF.entree(g, "f32"), REF.entree(u, "f32"), 4.0, 25.0)),
                               attendu), 1e-6)
        self.assertLess(np.abs(attendu).max(), 4.0 * 25.0)                             # borné par β·βl
        self.assertLess(_ecart(O.situ_np(g, u, 4.0, 0.0), 4 * np.tanh(g / 4) / (1 + np.exp(-g)) * u), 1e-6)

    def test_moe_situ(self):
        rng = np.random.default_rng(1)
        T, D, Fh, E, k = 6, 32, 16, 5, 2
        x, gu, dn = rng.normal(size=(T, D)), rng.normal(size=(E, 2 * Fh, D)), rng.normal(size=(E, D, Fh))
        ids = np.argsort(rng.normal(size=(T, E)), axis=1)[:, :k].astype(np.int32)
        poids = rng.random((T, k))
        attendu = O.moe_situ_np(x, gu, dn, ids, poids, 4.0, 25.0)
        e = REF.entree
        obtenu = O.moe_situ(REF, e(x, "f32"), e(gu, "f32"), e(dn, "f32"), e(ids), e(poids, "f32"), 4.0, 25.0)
        self.assertLess(_ecart(REF.vers_numpy(obtenu), attendu), 1e-5)

    def test_attention_biais_indexe(self):
        rng = np.random.default_rng(2)
        Tq, Tk, Hq, Hkv, D, N = 9, 30, 4, 2, 8, 7
        q, k, v = rng.normal(size=(Tq, Hq, D)), rng.normal(size=(Tk, Hkv, D)), rng.normal(size=(Tk, Hkv, D))
        table = rng.normal(size=(Tq, Hq, N))
        pos_q, pos_k = np.arange(Tk - Tq, Tk), rng.permutation(Tk)                    # clés dans le désordre
        indices = O.indices_relatifs(pos_q, pos_k, N - 1)
        puits = rng.normal(size=Hq)
        e = REF.entree
        for fenetre in (None, 5):
            for budget in (1 << 24, Hq * Tk * 2):                                        # un paquet, ou des paquets de 2
                with self.subTest(fenetre=fenetre, budget=budget), mock.patch.object(O, "ELEMENTS_MASQUE", budget):
                    attendu = O.attention_biais_indexe_np(q, k, v, table, indices, echelle=0.3, fenetre=fenetre,
                                                          puits=puits, pos_q=pos_q, pos_k=pos_k)
                    obtenu = O.attention_biais_indexe(REF, e(q, "f32"), e(k, "f32"), e(v, "f32"), e(table, "f32"),
                                                      e(indices), echelle=0.3, fenetre=fenetre, puits=e(puits, "f32"),
                                                      pos_q=e(pos_q.astype(np.int32)),
                                                      pos_k=e(pos_k.astype(np.int32)))
                    self.assertLess(_ecart(REF.vers_numpy(obtenu), attendu), 1e-5)

    def test_indices_relatifs(self):
        i = O.indices_relatifs([5, 6], [0, 3, 6, O.VIDE], 4)
        self.assertEqual(i.tolist(), [[4, 2, 4, 4], [4, 3, 0, 4]])

    def test_puits_par_requete_par_la_table(self):
        """Le puits par requête t d'Inkling = la table moins t, avec un puits nul : e^s / (e^t + Σ e^s)."""
        rng = np.random.default_rng(4)
        Tq, Hq, D, N = 5, 2, 4, 6
        q, k, v = rng.normal(size=(Tq, Hq, D)), rng.normal(size=(Tq, Hq, D)), rng.normal(size=(Tq, Hq, D))
        table, t = rng.normal(size=(Tq, Hq, N)), rng.normal(size=(Tq, Hq))
        ind = O.indices_relatifs(np.arange(Tq), np.arange(Tq), N - 1)
        o = O.attention_biais_indexe_np(q, k, v, table - t[..., None], ind, echelle=1.0, puits=np.zeros(Hq))
        for i in range(Tq):
            for h in range(Hq):
                s = q[i, h] @ k[: i + 1, h].T + table[i, h, ind[i, : i + 1]]
                attendu = np.exp(s) @ v[: i + 1, h] / (np.exp(t[i, h]) + np.exp(s).sum())
                self.assertLess(np.abs(o[i, h] - attendu).max(), 1e-5)


class TestBackends(unittest.TestCase):
    """Les backends rapides du processeur (ggml-cpu, mlx-cpu) contre la référence numpy, sur une miniature à poids
    F32 : avec des poids quantifiés, ggml quantifie aussi les activations en Q8 (comme llama.cpp et Ollama), un écart
    d'environ 5e-3 par produit que les poids aléatoires amplifient jusqu'à changer le choix des experts."""

    def test_parite_poids_f32(self):
        rapides = [n for n in calcul.disponibles(puce=False) if n != "numpy"]
        if not rapides:
            self.skipTest("aucun backend rapide sur le processeur")
        chemin = miniature("F32", couches=12, boucle_debut=3, boucle_fin=9)
        ref = charger(chemin, morceau=16, type_kv="f16")
        ids = ids_aleatoires(ref, 90)
        attendu = ref.avancer(ids, ref.etat_neuf(), tous_les_logits=True)
        for nom in rapides:
            with self.subTest(backend=nom):
                try:
                    F = calcul.charger(nom)
                except calcul.CalculIndisponible as e:
                    self.skipTest(str(e))
                arch = I.Inkling2()
                arch.morceau = 16
                arch.charger(ouvrir(chemin), F, A.Plan(type_kv="f16"))
                tol = 1e-3 if nom.startswith("ggml") else 5e-3               # F-mlx : projections en float16
                e = arch.etat_neuf()
                z = np.concatenate([np.asarray(arch.avancer(ids[a : a + 23], e, tous_les_logits=True))
                                    for a in range(0, 90, 23)])
                self.assertLess(_ecart(z, attendu), tol)
                e = arch.etat_neuf()
                arch.avancer(ids[:80], e)
                z = np.concatenate([np.asarray(arch.avancer([i], e)) for i in ids[80:]])
                self.assertLess(_ecart(z, attendu[80:]), tol)


# ---------------------------------------------------------------------------------------------------------------
# Le vrai modèle contre R0 (sur demande seulement)

_VRAI_DEMANDE = os.environ.get("LUMEN_A5_VRAI") == "1"
_BACKEND = os.environ.get("LUMEN_CALCUL", "ggml-cpu")


@unittest.skipUnless(_VRAI_DEMANDE, "vrai modèle : LUMEN_A5_VRAI=1 (un seul gros modèle chargé à la fois)")
class TestVraiModele(unittest.TestCase):
    """Justesse commune contre R0 (docs/multiplateforme.md § 11) : 3 questions × 32 mots, au moins 90/96 identiques.
    Le prompt rendu par Ollama finit par « <|end_message|> » : le llama-server génère d'abord deux jetons de contrôle,
    « <|message_model|> » puis « <|content_thinking|> », que ses log-probabilités ne montrent pas (62 relevées pour
    64 jetons demandés). On vérifie que notre modèle les choisit lui-même, on les ajoute au prompt, puis on compare à
    partir du premier mot visible."""

    CACHES = ("<|message_model|>", "<|content_thinking|>")

    @classmethod
    def setUpClass(cls):
        b = calcul.BACKENDS.get(_BACKEND)
        if b is None or b.puce != "cpu" or _BACKEND == "numpy":
            raise unittest.SkipTest(f"backend {_BACKEND} : un backend rapide sur le processeur est exigé")
        if not VRAI.exists():
            raise unittest.SkipTest("Inkling-2-Mini absent de cette machine")
        try:
            F = calcul.charger(_BACKEND)
        except calcul.CalculIndisponible as e:
            raise unittest.SkipTest(str(e))
        spec = importlib.util.spec_from_file_location("verifier_r0", ICI.parent / "outils" / "verifier_r0.py")
        cls.v = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.v)
        from lumen_moteur.tokeniseur import Tokeniseur
        cls.ref = json.loads(cls.v.trouver("inkling-2-mini-uncensored:q4_k").read_text(encoding="utf-8"))
        g = ouvrir(VRAI)
        cls.tok = Tokeniseur(g.meta)
        cls.arch = A.ouvrir(g, F, A.Plan(contexte=4096, type_kv="q8_0"))           # cache q8_0 comme Ollama dans R0
        cls.vocab = cls.v.Vocabulaire(cls.tok, cls.arch.vocabulaire)

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "arch", None) is not None:
            cls.arch.fermer()

    def test_justesse_commune(self):
        caches = [self.tok.encoder(j) for j in self.CACHES]
        self.assertTrue(all(len(c) == 1 for c in caches), caches)
        caches = [c[0] for c in caches]
        resultats = []
        # LUMEN_A5_TESTS="court histoire code long suite" : les prompts longs (≈ 2 300 jetons, au-delà de la fenêtre de
        # 1 024) en plus, rapportés mais hors du critère (qui porte sur court, histoire et code)
        voulus = os.environ.get("LUMEN_A5_TESTS", " ".join(self.v.TESTS)).split()
        for t in [t for t in self.ref["tests"] if t["id"] in voulus]:
            ids, note = self.v.ids_du_prompt(self.tok, t["prompt_rendu"], t["jetons_prompt"])
            self.assertFalse(note.startswith("ATTENTION"), note)
            etat = self.arch.etat_neuf()
            choisis = [int(np.argmax(np.asarray(self.arch.avancer(ids, etat))[-1]))]
            choisis.append(int(np.argmax(np.asarray(self.arch.avancer(choisis[:1], etat))[-1])))
            self.assertEqual(choisis, caches, f"{t['id']} : {[self.tok.decoder([i]) for i in choisis]}")
            r = self.v.rejouer(self.arch, self.tok, self.vocab, ids + caches, t["logprobs"], self.v.MOTS)
            r["id"] = t["id"]
            resultats.append(r)
            print(f"\n{t['id']} : {r['identiques']}/{r['mots']}, écart moyen {r['ecart_moyen']}, "
                  f"{r['jetons_par_s']} jetons/s — {r['texte']!r}", flush=True)
            for ligne in r["ecarts"]:
                print("   écart :", {c: ligne.get(c) for c in ("i", "nous", "ref", "ecart_ref", "quasi_egalite")})
        verdict = self.v.verdict([r for r in resultats if r["id"] in self.v.TESTS])
        print("\nverdict :", verdict, flush=True)
        sortie = os.environ.get("LUMEN_A5_SORTIE")
        if sortie:
            Path(sortie).write_text(json.dumps({"backend": _BACKEND, "verdict": verdict, "resultats": resultats},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
        self.assertTrue(verdict["juste"], verdict)


if __name__ == "__main__":
    unittest.main()
