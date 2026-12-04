# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie l'encodeur nomic-bert écrit contre F (lumen_moteur/architectures/nomic_bert.py, lot E1), sur la miniature à
poids aléatoires (tests/fabrique.py) et, s'il est sur la machine, sur le vrai nomic-embed-text, avec les backends du
processeur seulement (jamais la puce graphique).

  TestHyper    dimensions de la miniature et du vrai en-tête ; refus propres (clé ou tenseur absent, forme fausse,
               attention causale, regroupement « aucun » ou « rang », tenseur inconnu, format non décodé, YaRN, pas de
               backend, en-tête léger) ; registre et drapeau « embeddings »
  TestCalcul   vecteurs contre un encodeur « à la main » en NumPy pur (float64) écrit ici, sans F ni nomic_bert.py ;
               lots avec masque de remplissage = textes seuls (et sans le masque, le vecteur change) ; découpage en
               lots ; regroupements [CLS] et dernier jeton ; biais facultatifs ; troncature ; normalisation ; pas de
               génération
  TestOllama   les 20 vecteurs relevés chez Ollama pendant R0 (mesures/ollama-nomic-embed-text_latest-*.json) :
               mêmes nombres de jetons, cosinus de plus de 0,999, sur chaque backend du processeur qui se charge
               (numpy, et ggml-cpu ou mlx-cpu quand ils existent)

Lancer : cd moteur && nice -n 19 .venv/bin/python -m unittest tests.test_arch_nomic -v
"""
from __future__ import annotations

import dataclasses
import json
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
from lumen_moteur.architectures import nomic_bert as N  # noqa: E402
from lumen_moteur.catalogue import ModeleNonPrisEnCharge  # noqa: E402
from lumen_moteur.gguf import TableauSaute, ouvrir  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402

REF = calcul.charger("numpy")
VRAI = fabrique.BLOBS / "sha256-970aa74c0a90ef7482477cf803618e776e173c007bf957f635f1015bfcfef0e6"
MESURES = sorted((ICI.parent / "mesures").glob("ollama-nomic-embed-text_latest-*.json"))
BACKENDS_CPU = ("numpy", "ggml-cpu", "mlx-cpu")
TEXTES = ["Bonjour ! Je suis Lumen.", "Le moteur de Lumen lit les modèles GGUF sur Mac, Windows et Linux : il décode "
          "les poids, applique l'attention, puis choisit le mot suivant.", "a", "The quick brown fox jumps over the "
          "lazy dog.", "café", "Les tests tournent sur le processeur ; la puce graphique reste libre."]

_DOSSIER = tempfile.TemporaryDirectory(prefix="lumen-e1-")
DOSSIER = Path(_DOSSIER.name)


def tearDownModule():
    fabrique.ranger(_DOSSIER)                # miniatures encore projetées : sous Windows, elles ne s'effacent pas


def miniature(formats="F16", **tailles) -> Path:
    return fabrique.fabriquer("nomic-bert", formats, DOSSIER, **tailles)


def avec_biais(nom: str = "nomic-biais") -> Path:
    """La miniature avec des biais sur toutes les projections (le vrai modèle n'en a pas : nomic_bert.py les lit)."""
    plan = fabrique.planifier("nomic-bert", "F16")
    rng = np.random.default_rng(3)
    E, F_ = 256, 512
    sorties = {"attn_qkv": 3 * E, "attn_output": E, "ffn_gate": F_, "ffn_up": F_, "ffn_down": E}
    tenseurs = list(plan.tenseurs)
    for l in range(2):
        for p, n in sorties.items():
            tenseurs.append(fabrique.TenseurEcrit(f"blk.{l}.{p}.bias", (n,), "F32",
                                                  fabrique.poids_aleatoires("F32", (n,), rng)))
    return fabrique.ecrire(DOSSIER / f"{nom}.gguf", dict(plan.meta), tenseurs)


def charger(chemin, F=REF, **plan) -> N.NomicBert:
    return A.ouvrir(ouvrir(chemin), F, A.Plan(**plan))


def _ecart(obtenu, attendu) -> float:
    o, a = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    return float(np.abs(o - a).max() / max(float(np.abs(a).max()), 1e-30))


# ---------------------------------------------------------------------------------------------------------------
# L'encodeur « à la main », en NumPy pur (float64), sans F ni nomic_bert.py

def _w(g, nom: str) -> np.ndarray:
    t = g.tenseurs[nom]
    return decoder(t.nom_type, g.octets(nom)).astype(np.float64).reshape(tuple(reversed(t.dims)))


def _ln(x, w, b, eps):
    c = x - x.mean(axis=-1, keepdims=True)
    return c / np.sqrt((c * c).mean(axis=-1, keepdims=True) + eps) * w + b


def _rope_neox(x, base):
    """x (T, têtes, D) : formule rotate_half de transformers, positions 0 … T − 1."""
    T, _, D = x.shape
    inv = base ** (-np.arange(0, D, 2, dtype=np.float64) / D)
    angle = np.outer(np.arange(T, dtype=np.float64), inv)
    cos = np.cos(np.concatenate([angle, angle], -1))[:, None, :]
    sin = np.sin(np.concatenate([angle, angle], -1))[:, None, :]
    moitie = np.concatenate([-x[..., D // 2:], x[..., : D // 2]], axis=-1)
    return x * cos + moitie * sin


def encoder_a_la_main(g, ids, regroupement: str = "moyenne", normer: bool = True) -> np.ndarray:
    m, a = g.meta, "nomic-bert"
    E, H, nb = m[f"{a}.embedding_length"], m[f"{a}.attention.head_count"], m[f"{a}.block_count"]
    D, eps, base = E // H, m[f"{a}.attention.layer_norm_epsilon"], m.get(f"{a}.rope.freq_base", 10000.0)

    def lin(x, nom):
        y = x @ _w(g, nom + ".weight").T
        return y + _w(g, nom + ".bias") if nom + ".bias" in g.tenseurs else y

    ids = np.asarray(ids)
    T = len(ids)
    x = _w(g, "token_embd.weight")[ids] + _w(g, "token_types.weight")[0]
    x = _ln(x, _w(g, "token_embd_norm.weight"), _w(g, "token_embd_norm.bias"), eps)
    for l in range(nb):
        p = f"blk.{l}."
        qkv = lin(x, p + "attn_qkv")
        q, k, v = (qkv[:, i * E : (i + 1) * E].reshape(T, H, D) for i in range(3))
        q, k = _rope_neox(q, base), _rope_neox(k, base)
        s = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(D)
        e = np.exp(s - s.max(axis=-1, keepdims=True))
        o = np.einsum("hqk,khd->qhd", e / e.sum(axis=-1, keepdims=True), v).reshape(T, E)
        x = _ln(x + lin(o, p + "attn_output"), _w(g, p + "attn_output_norm.weight"),
                _w(g, p + "attn_output_norm.bias"), eps)
        porte = lin(x, p + "ffn_gate")
        f = lin(porte / (1 + np.exp(-porte)) * lin(x, p + "ffn_up"), p + "ffn_down")
        x = _ln(x + f, _w(g, p + "layer_output_norm.weight"), _w(g, p + "layer_output_norm.bias"), eps)
    z = {"moyenne": x.mean(axis=0), "cls": x[0], "dernier": x[-1]}[regroupement]
    return z / np.linalg.norm(z) if normer else z


# ---------------------------------------------------------------------------------------------------------------

class TestHyper(unittest.TestCase):
    def test_dimensions_de_la_miniature(self):
        h = N.lire_hyper(ouvrir(miniature()))
        self.assertEqual((h.couches, h.plongement, h.ff, h.tetes, h.dim_tete, h.contexte, h.rope_dims, h.rope_base,
                          h.regroupement, h.biais), (2, 256, 512, 4, 64, 512, 64, 1000.0, "moyenne", ()))
        self.assertAlmostEqual(h.eps, 1e-12)
        self.assertEqual(N.lire_hyper(ouvrir(avec_biais())).biais,
                         ("attn_qkv", "attn_output", "ffn_gate", "ffn_up", "ffn_down"))

    @unittest.skipUnless(VRAI.exists(), "nomic-embed-text absent de cette machine")
    def test_en_tete_du_vrai_modele(self):
        """nomic-embed-text v1.5 : en-tête seulement (lecture légère), jamais les poids."""
        h = N.lire_hyper(ouvrir(VRAI, leger=True))
        self.assertEqual((h.couches, h.plongement, h.ff, h.tetes, h.dim_tete, h.vocabulaire, h.contexte, h.rope_base,
                          h.regroupement, h.biais), (12, 768, 3072, 12, 64, 30522, 2048, 1000.0, "moyenne", ()))

    def _refus(self, changer, attendu: str, chemin=None):
        g = ouvrir(chemin or miniature())
        changer(g)
        with self.assertRaises(ModeleNonPrisEnCharge) as e:
            A.ouvrir(g, REF)
        self.assertIn(attendu, str(e.exception))

    def test_refus_propres(self):
        def sans_cle(cle):
            return lambda g: g.meta.pop(cle)

        def cle(cle, v):
            return lambda g: g.meta.__setitem__(cle, v)

        def tenseur(nom, **champs):
            return lambda g: g.tenseurs.__setitem__(nom, dataclasses.replace(g.tenseurs[nom], **champs))

        def en_plus(nom):
            return lambda g: g.tenseurs.__setitem__(nom, dataclasses.replace(g.tenseurs["token_embd_norm.bias"],
                                                                             nom=nom))

        self._refus(sans_cle("nomic-bert.block_count"), "nomic-bert.block_count absente")
        self._refus(sans_cle("nomic-bert.attention.layer_norm_epsilon"), "layer_norm_epsilon")
        self._refus(cle("nomic-bert.attention.causal", True), "causale")
        self._refus(cle("nomic-bert.pooling_type", 0), "pooling_type = 0")
        self._refus(cle("nomic-bert.pooling_type", 4), "pooling_type = 4")
        self._refus(cle("nomic-bert.attention.head_count_kv", 2), "GQA")
        self._refus(cle("nomic-bert.rope.scaling.type", "yarn"), "yarn")
        self._refus(cle("nomic-bert.feed_forward_length", 1024), "feed_forward_length")
        self._refus(lambda g: g.tenseurs.pop("blk.1.ffn_gate.weight"), "blk.1.ffn_gate.weight absent")
        self._refus(lambda g: g.tenseurs.pop("token_types.weight"), "token_types.weight absent")
        self._refus(tenseur("blk.0.attn_qkv.weight", dims=(256, 512)), "attendu (768, 256)")
        self._refus(tenseur("blk.1.ffn_up.weight", type=34), "TQ1_0")              # format que quants.py ne décode pas
        self._refus(en_plus("position_embd.weight"), "position_embd.weight")        # positions apprises de BERT
        self._refus(lambda g: g.tenseurs.pop("blk.1.attn_qkv.bias"), "blk.1.attn_qkv.bias", avec_biais("biais-1"))
        with self.assertRaises(A.ArchitectureInconnue):
            N.lire_hyper(type("G", (), {"meta": {"general.architecture": "bert"}, "tenseurs": {}})())
        with self.assertRaises(ModeleNonPrisEnCharge):
            N.NomicBert().charger(ouvrir(miniature()), None)                    # pas de backend
        g = ouvrir(miniature())
        g.meta["tokenizer.ggml.tokens"] = TableauSaute(len(g.meta["tokenizer.ggml.tokens"]))   # comme leger=True
        with self.assertRaises(ModeleNonPrisEnCharge) as e:                    # jetons non lus : pas de tokeniseur
            N.NomicBert().charger(g, REF)
        self.assertIn("léger", str(e.exception))

    def test_registre_et_drapeau(self):
        self.assertIs(A.classe("nomic-bert"), N.NomicBert)
        self.assertTrue(A.classe("nomic-bert").embeddings)
        self.assertFalse(A.Architecture.embeddings)
        self.assertFalse(A.classe("llama").embeddings)
        arch = charger(miniature())
        self.assertIsInstance(arch, N.NomicBert)
        self.assertEqual((arch.dimension, arch.capacite, arch.contexte_max, arch.instantanes), (256, 512, 512, 0))


class TestCalcul(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chemin = miniature()
        cls.g = ouvrir(cls.chemin)
        cls.arch = charger(cls.chemin)

    def test_contre_numpy_a_la_main(self):
        for formats in ("F16", "tous"):                                       # F16 : celui du vrai modèle
            g = ouvrir(miniature(formats))
            arch = A.ouvrir(g, REF)
            obtenu = arch.encoder(TEXTES)
            self.assertEqual((obtenu.shape, obtenu.dtype), ((len(TEXTES), 256), np.float32))
            for v, ids in zip(obtenu, arch.jetons(TEXTES)):
                self.assertEqual((ids[0], ids[-1]), (arch.tok.bos, arch.tok.sep))          # [CLS] … [SEP]
                self.assertLess(_ecart(v, encoder_a_la_main(g, ids)), 2e-5)

    def test_lot_egal_textes_seuls(self):
        """Le masque de remplissage : un lot rend, dans l'ordre demandé, les vecteurs de chaque texte seul ; découpé en
        petites passes aussi."""
        seuls = np.stack([self.arch.encoder([t], normaliser=False)[0] for t in TEXTES])
        self.assertLess(_ecart(self.arch.encoder(TEXTES, normaliser=False), seuls), 1e-5)
        with mock.patch.object(self.arch, "jetons_par_passe", 24):
            self.assertLess(_ecart(self.arch.encoder(TEXTES, normaliser=False), seuls), 1e-5)
        self.assertEqual(self.arch.encoder([]).shape, (0, 256))
        self.assertEqual(self.arch.encoder("café").shape, (1, 256))                # une chaîne seule

    def test_le_masque_compte(self):
        """Trois textes de 10, 8 et 3 jetons font une seule passe (L = 10) : sans le masque, les jetons [PAD] seraient
        vus par l'attention et changeraient les vecteurs des deux plus courts."""
        cls_, sep = self.arch.tok.bos, self.arch.tok.sep
        seqs = [[cls_] + list(range(120, 120 + n - 2)) + [sep] for n in (10, 8, 3)]
        self.assertEqual(self.arch.lots([len(s) for s in seqs]), [[0, 1, 2]])
        seuls = np.stack([self.arch.encoder_ids([s], normaliser=False)[0] for s in seqs])
        lot = self.arch.encoder_ids(seqs, normaliser=False)
        self.assertLess(_ecart(lot, seuls), 1e-5)
        attention = REF.attention

        def sans_masque(*a, **k):
            k["masque"] = None
            return attention(*a, **k)

        with mock.patch.object(REF, "attention", sans_masque):
            faux = self.arch.encoder_ids(seqs, normaliser=False)
        self.assertLess(_ecart(faux[0], seuls[0]), 1e-5)                         # le plus long n'a pas de remplissage
        self.assertGreater(_ecart(faux[2], seuls[2]), 1e-3)

    def test_decoupage_en_lots(self):
        a = self.arch
        self.assertEqual(a.lots([]), [])
        self.assertEqual(a.lots([5, 30, 20, 3]), [[1, 2], [0, 3]])          # 30 − 3 > 16 : le texte de 3 jetons part
        self.assertEqual(a.lots([578, 47, 34, 26, 3]), [[0], [1, 2], [3], [4]])     # R0 : 578 jetons seul
        with mock.patch.object(a, "jetons_par_passe", 64):
            self.assertEqual(a.lots([20, 20, 20, 20, 100]), [[4], [0, 1, 2], [3]])
        longueurs = [int(n) for n in np.random.default_rng(1).integers(1, 513, 300)]
        lots = a.lots(longueurs)
        self.assertEqual(sorted(i for lot in lots for i in lot), list(range(300)))  # chaque texte une fois
        for lot in lots:
            L = longueurs[lot[0]]
            self.assertEqual(L, max(longueurs[i] for i in lot))
            self.assertTrue(len(lot) == 1 or len(lot) * L <= a.jetons_par_passe)
            self.assertTrue(all(L - longueurs[i] <= max(N.REMPLISSAGE_ADMIS, L // 4) for i in lot))

    def test_regroupements_cls_et_dernier(self):
        for numero, nom in ((2, "cls"), (3, "dernier")):
            g = ouvrir(self.chemin)
            g.meta["nomic-bert.pooling_type"] = numero
            arch = A.ouvrir(g, REF)
            self.assertEqual(arch.h.regroupement, nom)
            for v, ids in zip(arch.encoder(TEXTES[:3]), arch.jetons(TEXTES[:3])):
                self.assertLess(_ecart(v, encoder_a_la_main(g, ids, nom)), 2e-5)

    def test_biais_facultatifs(self):
        g = ouvrir(avec_biais())
        arch = A.ouvrir(g, REF)
        for v, ids in zip(arch.encoder(TEXTES[:2]), arch.jetons(TEXTES[:2])):
            self.assertLess(_ecart(v, encoder_a_la_main(g, ids)), 2e-5)

    def test_troncature(self):
        arch = charger(self.chemin, contexte=8)
        long = TEXTES[1]
        self.assertGreater(len(arch.tok.encoder_prompt(long)), 8)
        ids = arch.jetons([long])[0]
        self.assertEqual(len(ids), 8)
        self.assertEqual(ids, arch.tok.encoder_prompt(long)[:7] + [arch.tok.sep])        # premiers jetons, puis [SEP]
        self.assertTrue(np.array_equal(arch.encoder([long]), arch.encoder_ids([ids])))
        with self.assertRaises(N.TexteTropLong) as e:
            arch.encoder(["a", long], tronquer=False)
        self.assertEqual((e.exception.indice, e.exception.contexte), (1, 8))
        self.assertIn("exceeds maximum context length", str(e.exception))
        with self.assertRaises(N.TexteTropLong):
            arch.encoder_ids([list(range(200, 209))])

    def test_normalisation(self):
        v = self.arch.encoder(TEXTES)
        self.assertTrue(np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-6))
        brut = self.arch.encoder(TEXTES, normaliser=False)
        ids = self.arch.jetons(TEXTES[:1])[0]
        self.assertLess(_ecart(brut[0], encoder_a_la_main(self.g, ids, normer=False)), 2e-5)
        self.assertTrue(np.array_equal(N.normer(np.zeros((2, 3))), np.zeros((2, 3), np.float32)))

    def test_entrees_refusees_et_pas_de_generation(self):
        a = self.arch
        with self.assertRaises(ValueError):
            a.encoder_ids([[]])
        with self.assertRaises(ValueError):
            a.encoder_ids([[a.vocabulaire]])
        with self.assertRaises(TypeError):
            a.encoder(["a", 3])
        with self.assertRaises(ModeleNonPrisEnCharge):
            a.etat_neuf()
        with self.assertRaises(ModeleNonPrisEnCharge):
            a.avancer([101], None)


@unittest.skipUnless(VRAI.exists() and MESURES, "nomic-embed-text ou ses vecteurs de référence (R0) absents")
class TestOllama(unittest.TestCase):
    """Les 20 phrases de R0 en un seul appel (un lot), contre les vecteurs d'Ollama 0.40.18 (llama-server, Metal)."""

    @classmethod
    def setUpClass(cls):
        ref = json.loads(MESURES[-1].read_text(encoding="utf-8"))
        cls.phrases = [v["phrase"] for v in ref["vecteurs"]]
        cls.jetons = [v["jetons"] for v in ref["vecteurs"]]
        cls.attendus = np.array([v["vecteur"] for v in ref["vecteurs"]], dtype=np.float64)

    def _backends(self):
        for nom in BACKENDS_CPU:
            try:
                F = calcul.charger(nom)
            except Exception:                        # pas encore écrit (lots C1, C2) ou absent de cette machine
                continue
            if F.puce == "cpu":
                yield nom, F

    def test_vingt_vecteurs_d_ollama(self):
        vus = []
        for nom, F in self._backends():
            with self.subTest(backend=nom):
                arch = A.ouvrir(ouvrir(VRAI), F)
                self.assertEqual([len(i) for i in arch.jetons(self.phrases)], self.jetons)   # prompt_eval_count
                v = arch.encoder(self.phrases)
                self.assertEqual(v.shape, (20, 768))
                cos = (v.astype(np.float64) * self.attendus).sum(axis=1) / np.linalg.norm(self.attendus, axis=1)
                self.assertGreater(float(cos.min()), 0.999, f"{nom} : cosinus {np.round(cos, 5)}")
                self.assertTrue(np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5))
                vus.append(nom)
                arch.fermer()
        self.assertIn("numpy", vus)


if __name__ == "__main__":
    unittest.main()
