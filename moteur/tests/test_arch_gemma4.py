# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie l'architecture gemma4 (lumen_moteur/architectures/gemma4.py, lot A3 de docs/multiplateforme.md) sur des GGUF
miniatures à poids aléatoires (tests/fabrique.py), dense et à experts, avec le backend de référence numpy. Jamais un
vrai modèle sur ce backend : des vrais modèles, seuls les EN-TÊTES sont lus (s'ils sont sur cette machine).

  TestGemma4            protocole Architecture ; mêmes logits en un appel, par morceaux et jeton par jeton ; logits
                        égaux à ceux d'une implémentation NumPy écrite à la main dans ce fichier (d'après la
                        sémantique de Gemma 4, sans rien reprendre de gemma4.py) ; instantanés et générateur ; caches
                        f16 et q8_0 ; refus clairs (images, contexte, variantes non écrites, tenseurs inattendus) ;
                        tenseurs de vision et d'audio ignorés.
  TestFenetreGlissante  une miniature à fenêtre de 1 024 lue sur 1 300 jetons : le cache des couches à fenêtre est
                        borné (circulaire), et les logits restent ceux de la référence, par morceaux comme jeton par
                        jeton, au-delà de 1 024 et au-delà du tour complet du cache circulaire.
  TestVraisEntetes      les en-têtes des deux modèles de l'utilisateur (12B et 26B-A4B) : clés et formes de tous les
                        tenseurs acceptées, sans lire un seul poids.
  TestAutresBackends    les mêmes miniatures sur les autres backends processeur disponibles (mlx-cpu, ggml-cpu ;
                        LUMEN_PARITE=… pour imposer la liste, jamais la puce graphique sans elle) : un appel, morceaux
                        et jeton par jeton concordent, et les logits restent proches de numpy. F-ggml quantifie les
                        activations en 8 bits devant les poids quantifiés (comme llama.cpp sur processeur : ~0,5 %
                        par produit) et le routeur aléatoire d'une miniature change alors parfois d'experts : la
                        proximité se juge donc au cosinus, et sur la miniature dense.

Les miniatures reprennent les noms et clés des vrais modèles ; trois tenseurs y sont réécrits pour ressembler aux
vrais : rope_freqs (1 sur le premier quart, 1e30 ensuite : RoPE proportionnelle des couches globales),
layer_output_scale (entre 0,3 et 0,9) et attn_k_norm (autour de 0,1 : l'attention de Gemma 4 n'a pas d'échelle
1/√D, ce gain en tient lieu ; à ~1, les scores seraient énormes et le moindre arrondi changerait tout).

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_arch_gemma4 -v
"""
from __future__ import annotations

import math
import os
import platform
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI.parent))

import fabrique  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul  # noqa: E402
from lumen_moteur.architectures import gemma4 as G  # noqa: E402
from lumen_moteur.catalogue import ModeleNonPrisEnCharge  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402
from lumen_moteur.serveur import Echantillonnage  # noqa: E402

REF = calcul.charger("numpy")
BLOBS = Path.home() / ".ollama" / "models" / "blobs"
VRAIS = {"12B": BLOBS / "sha256-59656d7494d6376ca97e9e20b64ea2e16cd97f12ec6d47bfccba91cb785b5134",
         "26B-A4B": BLOBS / "sha256-3c13133469e431312fffb8b1d9c85ae42199e6bb5746ea1da84e8ddf2097d73c"}
FORMATS = ("Q8_0", "Q4_K", "Q6_K", "Q5_0")          # ceux des vrais modèles (§ 8)
# Écart toléré avec la référence à la main (numpy_ref arrondit au float32 après chaque opération ; mesuré : 2e-6).
# Assez serré pour voir une GELU exacte au lieu de « tanh » (3,5e-4) ; les autres erreurs plausibles (RoPE sans
# facteurs, normes « +1 », échelle 1/√D, v sans norme, porte et haut inversés…) donnent de 4e-2 à 2.
TOL_MAIN = 2e-5


def _ecart(obtenu, attendu) -> float:
    o, a = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    if o.shape != a.shape:
        return math.inf
    return float(np.abs(o - a).max() / max(float(np.abs(a).max()), 1e-30))


def miniature(dossier, nom: str, formats=FORMATS, extra=(), graine: int = 7, **tailles) -> Path:
    """Une miniature gemma4 écrite dans `dossier`, rope_freqs et layer_output_scale réalistes ; `extra` : tenseurs
    (TenseurEcrit) ajoutés à la fin (vision, audio…)."""
    plan = fabrique.planifier("gemma4", formats, graine=graine, **tailles)
    r = np.random.default_rng(graine)
    for t in plan.tenseurs:
        if t.nom == "rope_freqs.weight":
            v = np.full(t.dims[0], 1e30, np.float32)
            v[: t.dims[0] // 4] = 1.0
            t.octets = v.astype("<f4").tobytes()
        elif t.nom.endswith("layer_output_scale.weight"):
            t.octets = np.float32([r.uniform(0.3, 0.9)]).astype("<f4").tobytes()
        elif t.nom.endswith("attn_k_norm.weight"):                 # ~0,06 à 0,12 dans les vrais : scores modérés
            t.octets = r.uniform(0.08, 0.14, t.dims[0]).astype("<f4").tobytes()
    return fabrique.ecrire(Path(dossier) / f"{nom}.gguf", plan.meta, list(plan.tenseurs) + list(extra))


# ---------------------------------------------------------------------------------------------------------------
# Gemma 4 « à la main » : NumPy en float64, tout le prompt d'un coup, sans cache ; d'après la sémantique de Gemma 4
# (normes à gain direct, v normé sans gain, k = v sur les couches globales, échelle 1, RoPE moitié-moitié et
# proportionnelle, fenêtre glissante, GeGLU tanh, experts ajoutés au FFN dense, routeur softmax renormalisé, échelle
# de sortie par couche, plafonnement doux des logits).

def _poids(g, nom: str) -> np.ndarray | None:
    t = g.tenseurs.get(nom)
    if t is None:
        return None
    brut = np.frombuffer(bytes(g.octets(nom)), np.uint8)
    return decoder(t.nom_type, brut).reshape(tuple(reversed(t.dims))).astype(np.float64)


def _rms(x, w=None, eps=1e-6):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return y if w is None else y * w


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def _rope(x, pos, dims, base, facteurs=None):
    """Rotation « moitié-moitié » de transformers (rotate_half) sur les `dims` premières composantes de chaque tête."""
    moitie = dims // 2
    inv = 1.0 / base ** (np.arange(0, dims, 2, dtype=np.float64) / dims)
    if facteurs is not None:
        inv = inv / facteurs[:moitie]
    angle = pos[:, None].astype(np.float64) * inv[None, :]
    cos = np.concatenate([np.cos(angle)] * 2, -1)[:, None, :]
    sin = np.concatenate([np.sin(angle)] * 2, -1)[:, None, :]
    xr = x[..., :dims]
    tourne = np.concatenate([-xr[..., moitie:], xr[..., :moitie]], -1)
    y = x.copy()
    y[..., :dims] = xr * cos + tourne * sin
    return y


def gemma4_a_la_main(g, ids, avec_fenetre: bool = True) -> np.ndarray:
    m = g.meta
    L, E, H = m["gemma4.block_count"], m["gemma4.embedding_length"], m["gemma4.attention.head_count"]
    eps, W = m["gemma4.attention.layer_norm_rms_epsilon"], m["gemma4.attention.sliding_window"]
    cap = m.get("gemma4.final_logit_softcapping")
    N, k_act = m.get("gemma4.expert_count", 0), m.get("gemma4.expert_used_count", 0)
    ids = np.asarray(ids)
    T = ids.size
    pos = np.arange(T)
    emb = _poids(g, "token_embd.weight")
    x = emb[ids] * math.sqrt(E)
    facteurs = _poids(g, "rope_freqs.weight")
    for l in range(L):
        b = f"blk.{l}."
        w = lambda s: _poids(g, b + s)                                         # noqa: E731
        fen = m["gemma4.attention.sliding_window_pattern"][l]
        Hkv = m["gemma4.attention.head_count_kv"][l]
        D = m["gemma4.attention.key_length_swa"] if fen else m["gemma4.attention.key_length"]
        dims = m["gemma4.rope.dimension_count_swa"] if fen else m["gemma4.rope.dimension_count"]
        base = m["gemma4.rope.freq_base_swa"] if fen else m["gemma4.rope.freq_base"]
        # attention
        r = x
        h = _rms(x, w("attn_norm.weight"), eps)
        q = _rms((h @ w("attn_q.weight").T).reshape(T, H, D), w("attn_q_norm.weight"), eps)
        k_brut = (h @ w("attn_k.weight").T).reshape(T, Hkv, D)
        v_brut = k_brut if w("attn_v.weight") is None else (h @ w("attn_v.weight").T).reshape(T, Hkv, D)
        k = _rms(k_brut, w("attn_k_norm.weight"), eps)
        v = _rms(v_brut, None, eps)
        q = _rope(q, pos, dims, base, None if fen else facteurs)
        k = _rope(k, pos, dims, base, None if fen else facteurs)
        k, v = np.repeat(k, H // Hkv, axis=1), np.repeat(v, H // Hkv, axis=1)
        s = np.einsum("ihd,jhd->hij", q, k)                                    # échelle 1
        i, j = np.meshgrid(pos, pos, indexing="ij")
        visible = (j <= i) & ((i - j < W) if (fen and avec_fenetre) else True)
        s = np.where(visible[None], s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("hij,jhd->ihd", s, v).reshape(T, H * D)
        x = r + _rms(o @ w("attn_output.weight").T, w("post_attention_norm.weight"), eps)
        # FFN dense, puis experts
        r = x
        h = _rms(r, w("ffn_norm.weight"), eps)
        y = (_gelu(h @ w("ffn_gate.weight").T) * (h @ w("ffn_up.weight").T)) @ w("ffn_down.weight").T
        if N:
            y = _rms(y, w("post_ffw_norm_1.weight"), eps)
            echelle = w("ffn_gate_inp.scale")
            z = _rms(r, None, eps) * echelle * E ** -0.5
            logits_r = z @ w("ffn_gate_inp.weight").T
            p = np.exp(logits_r - logits_r.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            xe = _rms(r, w("pre_ffw_norm_2.weight"), eps)
            gu, bas, par_expert = w("ffn_gate_up_exps.weight"), w("ffn_down_exps.weight"), w("ffn_down_exps.scale")
            Fe = gu.shape[1] // 2
            ye = np.zeros_like(xe)
            for t in range(T):
                choisis = np.argsort(-p[t], kind="stable")[:k_act]
                poids = p[t, choisis] / p[t, choisis].sum() * par_expert[choisis]
                for e, pe in zip(choisis, poids):
                    a = gu[e] @ xe[t]
                    ye[t] += pe * (bas[e] @ (_gelu(a[:Fe]) * a[Fe:]))
            y = y + _rms(ye, w("post_ffw_norm_2.weight"), eps)
        x = r + _rms(y, w("post_ffw_norm.weight"), eps)
        x = x * w("layer_output_scale.weight")[0]
    logits = _rms(x, _poids(g, "output_norm.weight"), eps) @ emb.T
    return cap * np.tanh(logits / cap) if cap else logits


# ---------------------------------------------------------------------------------------------------------------

class TestGemma4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        d = cls._tmp.name
        cls.chemins = {"dense": miniature(d, "dense"), "moe": miniature(d, "moe", experts=4)}
        cls.g = {nom: ouvrir(ch) for nom, ch in cls.chemins.items()}
        cls.ids = np.random.default_rng(11).integers(5, 600, 23).tolist()

    @classmethod
    def tearDownClass(cls):
        fabrique.ranger(cls._tmp, *cls.g.values())

    def arch(self, nom="dense", **plan):
        return A.ouvrir(self.g[nom], REF, A.Plan(**({"contexte": 128, "type_kv": "f32"} | plan)))

    def test_registre_et_entete(self):
        self.assertIs(A.classe("gemma4"), G.Gemma4)
        for nom, moe in (("dense", False), ("moe", True)):
            a = self.arch(nom)
            cfg = a.config
            self.assertEqual(cfg.a_fenetre, (True,) * 5 + (False,))
            self.assertEqual(cfg.tetes_kv, (2,) * 5 + (1,))
            self.assertEqual((cfg.dim_tete, cfg.dim_tete_fen, cfg.fenetre, cfg.softcap_final), (256, 128, 64, 30.0))
            self.assertEqual((cfg.experts, cfg.experts_actifs), (4, 2) if moe else (0, 0))
            self.assertEqual([c.attn_v is None for c in a.couches], [False] * 5 + [True])   # k = v sur la globale
            self.assertEqual([c.experts is not None for c in a.couches], [moe] * 6)
            self.assertTrue(all(0.3 <= c.echelle <= 0.9 for c in a.couches))
            self.assertIs(a.sortie, a.plongements)                                          # sortie liée
            self.assertEqual((a.mtp, a.vision, a.ignores, a.contexte_max), (None, False, {}, 4096))

    def test_protocole(self):
        a = self.arch()
        etat = a.etat_neuf()
        self.assertIsInstance(etat, A.Etat)
        logits = a.avancer(self.ids[:5], etat)
        self.assertEqual(logits.shape, (1, a.vocabulaire))
        self.assertTrue(np.isfinite(logits).all())
        self.assertLessEqual(float(np.abs(logits).max()), 30.0)                          # plafonnement doux
        self.assertEqual((etat.longueur, etat.ids), (5, self.ids[:5]))
        self.assertEqual(a.avancer(self.ids[5:8], etat, tous_les_logits=True).shape, (3, a.vocabulaire))
        self.assertEqual(a.changer_memoire("econome"), {"memoire": "econome", "pris_en_compte": True})
        self.assertEqual(a.instantanes, 2)

    def test_un_appel_morceaux_jeton_par_jeton(self):
        """Un appel, plusieurs appels, des passes internes de 4 jetons, jeton par jeton : mêmes logits."""
        for nom in ("dense", "moe"):
            with self.subTest(nom):
                a = self.arch(nom)
                un = a.avancer(self.ids, a.etat_neuf(), tous_les_logits=True)
                etat = a.etat_neuf()
                morceaux = [a.avancer(self.ids[i:j], etat, tous_les_logits=True) for i, j in ((0, 9), (9, 10), (10, 23))]
                self.assertLess(_ecart(np.concatenate(morceaux), un), 1e-5)
                etat = a.etat_neuf()
                for i in self.ids:
                    dernier = a.avancer([i], etat)
                self.assertLess(_ecart(dernier, un[-1:]), 1e-5)
                a.morceau = 4
                self.assertLess(_ecart(a.avancer(self.ids, a.etat_neuf(), tous_les_logits=True), un), 1e-5)
                self.assertLess(_ecart(a.avancer(self.ids, a.etat_neuf()), un[-1:]), 1e-5)

    def test_reference_a_la_main(self):
        for nom in ("dense", "moe"):
            with self.subTest(nom):
                a = self.arch(nom)
                nous = a.avancer(self.ids, a.etat_neuf(), tous_les_logits=True)
                main = gemma4_a_la_main(self.g[nom], self.ids)
                self.assertLess(_ecart(nous, main), TOL_MAIN)
                self.assertGreater(float(np.std(main)), 0.5)                              # pas des logits plats

    def test_experts_porte_et_haut_fusionnes(self):
        """moe_porte_haut (un lin_id pour la porte et le haut empilés) = F.moe avec porte et haut séparés."""
        r = np.random.default_rng(3)
        N, Fe, E, T, k = 5, 32, 48, 7, 2
        ph, bas = r.standard_normal((N, 2 * Fe, E)) * 0.1, r.standard_normal((N, E, Fe)) * 0.1
        x = REF.entree(r.standard_normal((T, E)).astype(np.float32))
        ids = REF.entree(np.stack([r.permutation(N)[:k] for _ in range(T)]).astype(np.int32))
        w = REF.entree(r.uniform(0.1, 1, (T, k)).astype(np.float32))
        fusion = G.moe_porte_haut(REF, x, REF.entree(ph.astype(np.float32)), REF.entree(bas.astype(np.float32)), ids, w)
        separes = REF.moe(x, tuple(REF.entree(a.astype(np.float32)) for a in (ph[:, :Fe], ph[:, Fe:], bas)), ids, w,
                          activation="gelu")
        self.assertLess(_ecart(fusion, separes), 1e-6)

    def test_instantanes_et_generateur(self):
        a = self.arch("moe")
        etat = a.etat_neuf()
        a.avancer(self.ids[:12], etat)
        instantane, autre = a.copier_etat(etat), a.copier_etat(etat)
        a.avancer([7, 8, 9], autre)                                                       # branche abandonnée
        suite = a.avancer(self.ids[12:], etat)
        self.assertTrue(np.array_equal(suite, a.avancer(self.ids[12:], instantane)))
        self.assertEqual((instantane.longueur, autre.longueur), (23, 15))
        # Générateur : une deuxième requête qui reprend la conversation donne la même suite qu'un départ à neuf
        tour = self.g["moe"].meta["tokenizer.ggml.tokens"].index("<|turn>")
        prompt = [2, tour] + self.ids[:8] + [tour] + self.ids[8:14]
        ech = Echantillonnage(temperature=0)
        gen = GenerateurLumen(a, "mini", contexte=128, debut_reponse=tour, journal=lambda *_: None)
        premier = list(gen.generer(prompt, 6, ech, set()))
        repris = list(gen.generer(prompt + premier + [tour, 9, 10], 6, ech, set()))
        self.assertGreater(gen.reutilises, 0)
        neuf = GenerateurLumen(self.arch("moe"), "mini", contexte=128, journal=lambda *_: None)
        self.assertEqual(repris, list(neuf.generer(prompt + premier + [tour, 9, 10], 6, ech, set())))
        self.assertEqual(len(premier), 6)

    def test_caches_f16_et_q8_0(self):
        f32 = self.arch("moe").avancer(self.ids, self.arch("moe").etat_neuf())
        for type_kv, tol in (("f16", 1e-2), ("q8_0", 5e-2)):
            with self.subTest(type_kv):
                a = self.arch("moe", type_kv=type_kv)
                etat = a.etat_neuf()
                self.assertEqual(REF.type_de(etat.couches[0]["K"]), type_kv)
                self.assertLess(_ecart(a.avancer(self.ids, etat), f32), tol)

    def test_refus(self):
        a = self.arch()
        with self.assertRaises(ValueError) as e:
            a.avancer(self.ids, a.etat_neuf(), images=[object()])
        self.assertIn("V2", str(e.exception))
        with self.assertRaises(ValueError) as e:
            a.avancer(list(range(129)), a.etat_neuf())
        self.assertIn("contexte de 128", str(e.exception))
        with self.assertRaises(ValueError):
            a.avancer([a.vocabulaire], a.etat_neuf())
        meta = self.g["dense"].meta
        for cle, valeur, mot in (("gemma4.attention.shared_kv_layers", 4, "clés partagées"),
                                 ("gemma4.embedding_length_per_layer_input", 256, "plongements par couche"),
                                 ("general.architecture", "gemma3", "gemma3")):
            with self.assertRaises(ModeleNonPrisEnCharge) as e:
                G.lire_config(dict(meta, **{cle: valeur}))
            self.assertIn(mot, str(e.exception))
        sans = {k: v for k, v in meta.items() if k != "gemma4.attention.sliding_window"}
        with self.assertRaises(ModeleNonPrisEnCharge) as e:
            G.lire_config(sans)
        self.assertIn("gemma4.attention.sliding_window", str(e.exception))
        cfg = G.lire_config(meta)
        tenseurs = dict(self.g["dense"].tenseurs)
        del tenseurs["blk.3.ffn_up.weight"]
        with self.assertRaises(ModeleNonPrisEnCharge) as e:
            G.formes_attendues(cfg, tenseurs)
        self.assertIn("blk.3.ffn_up.weight manquant", str(e.exception))
        tenseurs = dict(self.g["dense"].tenseurs, **{"blk.0.altup_proj.weight": self.g["dense"].tenseurs["blk.0.ffn_up.weight"]})
        with self.assertRaises(ModeleNonPrisEnCharge) as e:
            G.formes_attendues(cfg, tenseurs)
        self.assertIn("inattendu blk.0.altup_proj.weight", str(e.exception))

    def test_vision_et_audio_ignorees(self):
        """Des tenseurs de vision (v.*, mm.*), d'audio (a.*) et MTP (mtp.*) dans le fichier : chargés nulle part,
        comptés dans ignores ; le calcul du texte ne change pas."""
        r = np.random.default_rng(5)
        extra = [fabrique.TenseurEcrit(nom, dims, "F32", r.standard_normal(int(np.prod(dims))).astype("<f4").tobytes())
                 for nom, dims in (("v.patch_embd.weight", (16, 3, 32)), ("v.blk.0.attn_q.weight", (32, 32)),
                                   ("mm.input_projection.weight", (32, 256)), ("a.conv1d.0.weight", (8, 8)),
                                   ("mtp.blk.0.attn_q.weight", (256, 32)))]
        dossier = tempfile.TemporaryDirectory()
        g = ouvrir(miniature(dossier.name, "avec-vision", extra=extra))
        self.addCleanup(fabrique.ranger, dossier, g)     # après le test : plus aucune architecture ne lit g
        a = A.ouvrir(g, REF, A.Plan(contexte=64, type_kv="f32"))
        self.assertEqual(a.ignores, {"vision": 3, "audio": 1, "mtp": 1})
        sans = self.arch()
        self.assertTrue(np.array_equal(a.avancer(self.ids, a.etat_neuf()), sans.avancer(self.ids, sans.etat_neuf())))

    def test_positions_circulaires(self):
        self.assertEqual(G.positions_circulaires(5, 7).tolist(), [5, 6, 2, 3, 4])
        self.assertEqual(G.positions_circulaires(4, 12).tolist(), [8, 9, 10, 11])


class TestFenetreGlissante(unittest.TestCase):
    """Fenêtre de 1 024 jetons, 1 300 jetons lus : caches à fenêtre de 1 024 + 256 − 1 places (passes de 256)."""

    N, PREFIXE, MORCEAU = 1300, 1200, 256

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.g = ouvrir(miniature(cls._tmp.name, "fenetre-1024", formats=("Q8_0",), experts=4, fenetre=1024))
        cls.ids = np.random.default_rng(13).integers(5, 600, cls.N).tolist()
        cls.main = gemma4_a_la_main(cls.g, cls.ids)

    @classmethod
    def tearDownClass(cls):
        fabrique.ranger(cls._tmp, cls.g)

    def arch(self):
        a = A.ouvrir(self.g, REF, A.Plan(contexte=2048, type_kv="f32"))
        a.morceau = self.MORCEAU
        return a

    def test_cache_borne(self):
        a = self.arch()
        etat = a.etat_neuf()
        capacites = [REF.forme(c["K"])[0] for c in etat.couches]
        self.assertEqual(capacites, [1024 + self.MORCEAU - 1] * 5 + [2048])

    def test_au_dela_de_1024_par_morceaux(self):
        """1 300 jetons en un appel (passes de 256 : la passe 1 024–1 280 fait déjà le tour du cache circulaire)."""
        a = self.arch()
        nous = a.avancer(self.ids, a.etat_neuf(), tous_les_logits=True)
        self.assertLess(_ecart(nous, self.main), TOL_MAIN)

    def test_au_dela_de_1024_jeton_par_jeton(self):
        """1 200 jetons d'un coup, puis jeton par jeton jusqu'à 1 300 : le cache circulaire (1 279 places) fait le
        tour pendant la génération."""
        a = self.arch()
        etat = a.etat_neuf()
        debut = a.avancer(self.ids[: self.PREFIXE], etat, tous_les_logits=True)
        suite = [a.avancer([i], etat) for i in self.ids[self.PREFIXE :]]
        nous = np.concatenate([debut] + suite)
        self.assertLess(_ecart(nous, self.main), TOL_MAIN)

    def test_tronquer_cache_circulaire(self):
        """Instantané pris après coup sur 1 300 jetons (cache circulaire de 1 279 places) : tronquable à 1 290 (les
        places réécrites restent hors de la fenêtre), pas à 1 000 ; l'état tronqué relit les 10 derniers jetons comme
        la référence."""
        a = self.arch()
        etat = a.etat_neuf()
        a.avancer(self.ids, etat)
        self.assertTrue(a.tronquable(self.N, self.N - 10))
        self.assertFalse(a.tronquable(self.N, 1000))
        court = a.tronquer(etat, self.N - 10)
        nous = a.avancer(self.ids[self.N - 10 :], court, tous_les_logits=True)
        self.assertLess(_ecart(nous, self.main[self.N - 10 :]), TOL_MAIN)

    def test_la_fenetre_compte(self):
        """Sans la fenêtre, la référence change au-delà de 1 024 jetons, et seulement là : le test voit bien la fenêtre."""
        sans = gemma4_a_la_main(self.g, self.ids, avec_fenetre=False)
        self.assertLess(_ecart(sans[:1024], self.main[:1024]), 1e-9)
        self.assertGreater(_ecart(sans[1100:], self.main[1100:]), 1e-3)


def _autres_backends() -> list:
    demande = os.environ.get("LUMEN_PARITE", "")
    noms = [n.strip() for n in demande.split(",") if n.strip()] or calcul.disponibles()
    sortie = []
    for nom in noms:
        if nom == "numpy":
            continue
        try:
            sortie.append(calcul.charger(nom))
        except Exception as e:                      # backend absent ou encore en chantier (lots C1, C2)
            print(f"\n[test_arch_gemma4] backend {nom} ignoré : {type(e).__name__} : {e}", file=sys.stderr)
    return sortie


class TestAutresBackends(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backends = _autres_backends()
        if not cls.backends:
            raise unittest.SkipTest("aucun autre backend processeur disponible")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.g = {"dense": ouvrir(miniature(cls._tmp.name, "dense")),
                 "moe": ouvrir(miniature(cls._tmp.name, "moe", experts=4))}
        cls.ids = np.random.default_rng(11).integers(5, 600, 23).tolist()
        cls.ref = {}
        for nom, g in cls.g.items():
            a = A.ouvrir(g, REF, A.Plan(contexte=128, type_kv="f32"))
            cls.ref[nom] = a.avancer(cls.ids, a.etat_neuf(), tous_les_logits=True)

    @classmethod
    def tearDownClass(cls):
        fabrique.ranger(cls._tmp, *cls.g.values())

    def test_concordance(self):
        for F in self.backends:
            for nom in ("dense", "moe"):
                with self.subTest(backend=F.nom, modele=nom):
                    a = A.ouvrir(self.g[nom], F, A.Plan(contexte=128, type_kv="f32"))
                    un = np.asarray(a.avancer(self.ids, a.etat_neuf(), tous_les_logits=True), np.float64)
                    self.assertEqual(un.shape, self.ref[nom].shape)
                    self.assertTrue(np.isfinite(un).all())
                    etat = a.etat_neuf()
                    for i in self.ids:
                        dernier = a.avancer([i], etat)
                    # Sur la puce (mlx), la lecture d'un prompt de plus de NT_PAQUETS (16) jetons fait ses produits
                    # en float16 (activations ramenées par ligne, poids affines ou déquantifiés en float16 : la
                    # précision de kernel_mul_mm de ggml-metal), alors que 1 et 5 jetons passent par les GEMV exacts.
                    # Mesuré le 27/11/2026 sur cette miniature (dense) : 1,0e-2 entre l'appel de 23 jetons et les
                    # morceaux de 5, et 3e-6 quand tout passe par les GEMV exacts (projections.NT_PAQUETS très grand) :
                    # l'écart est celui du float16, pas une erreur. Les vrais modèles se jugent contre R0
                    # (outils/verifier_r0.py --puce). Sur le processeur : 5e-3 comme avant, sauf sur x86 : ggml-cpu y
                    # fait les produits K-quants (Q4_K, Q6_K… de la miniature) d'au moins 8 lignes par son chemin
                    # « tiled » (ggml/src/ggml-cpu/tiled, AVX2 / AVX-512), dont les sommes ne suivent pas l'ordre du
                    # vec_dot d'une ligne (~1e-7) : quelques activations Q8 basculent d'un cran entre l'appel de 23
                    # jetons et les morceaux. Mesuré le 04/12/2026 (Ryzen 9800X3D, Windows) : 2,2e-2 (dense) et
                    # 2,0e-2 (moe) ; 0 avec GGML_CPU_TILED_MM=0, qui coupe ce chemin.
                    x86 = platform.machine().lower() in ("amd64", "x86_64") and os.environ.get(
                        "GGML_CPU_TILED_MM", "1").strip() != "0"
                    tol = 2e-2 if F.nom == "mlx" else 5e-2 if F.nom == "ggml-cpu" and x86 else 5e-3
                    self.assertLess(_ecart(dernier, un[-1:]), tol)
                    a.morceau = 5
                    self.assertLess(_ecart(a.avancer(self.ids, a.etat_neuf(), tous_les_logits=True), un), tol)
                    if nom == "dense":
                        r = self.ref[nom]
                        cos = (un * r).sum(-1) / np.linalg.norm(un, axis=-1) / np.linalg.norm(r, axis=-1)
                        self.assertGreater(float(cos.min()), 0.95)


@unittest.skipUnless(all(p.exists() for p in VRAIS.values()), "modèles gemma4 de l'utilisateur absents")
class TestVraisEntetes(unittest.TestCase):
    """En-têtes seulement (gguf.ouvrir(leger=True)) : aucun poids lu, aucun modèle chargé."""

    def entete(self, nom):
        g = ouvrir(VRAIS[nom], leger=True)
        self.addCleanup(g.fermer)
        cfg = G.lire_config(g.meta)
        return cfg, *G.formes_attendues(cfg, g.tenseurs)

    def test_12b_dense(self):
        cfg, attendus, ignores = self.entete("12B")
        self.assertEqual((cfg.couches, cfg.plongement, cfg.tetes, cfg.experts, cfg.ff), (48, 3840, 16, 0, 15360))
        self.assertEqual(sum(not f for f in cfg.a_fenetre), 8)
        self.assertEqual(set(cfg.tetes_kv[l] for l in range(48) if not cfg.a_fenetre[l]), {1})
        self.assertEqual((cfg.dim_tete, cfg.dim_tete_fen, cfg.fenetre, cfg.rope_dims, cfg.rope_dims_fen),
                         (512, 256, 1024, 512, 256))
        self.assertEqual((cfg.rope_base, cfg.rope_base_fen, cfg.softcap_final), (1e6, 1e4, 30.0))
        self.assertNotIn("blk.5.attn_v.weight", attendus)                                  # couche globale : k = v
        self.assertEqual(attendus["blk.0.attn_v.weight"], (2048, 3840))
        self.assertEqual(attendus["rope_freqs.weight"], (256,))
        self.assertIsNone(attendus["output.weight"])                                        # sortie liée
        self.assertEqual(ignores, {})

    def test_26b_a_experts(self):
        cfg, attendus, ignores = self.entete("26B-A4B")
        self.assertEqual((cfg.couches, cfg.plongement, cfg.experts, cfg.experts_actifs, cfg.ff_expert, cfg.ff),
                         (30, 2816, 128, 8, 704, 2112))
        self.assertEqual(set(cfg.tetes_kv[l] for l in range(30) if not cfg.a_fenetre[l]), {2})
        self.assertEqual(attendus["blk.0.ffn_gate_up_exps.weight"], (128, 1408, 2816))
        self.assertEqual(attendus["blk.0.ffn_down_exps.weight"], (128, 2816, 704))
        self.assertEqual(attendus["blk.0.ffn_down_exps.scale"], (128,))
        self.assertEqual(attendus["blk.0.ffn_gate_inp.scale"], (2816,))
        self.assertEqual(ignores, {})


if __name__ == "__main__":
    unittest.main()
