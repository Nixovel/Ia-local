# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie la vision de qwen35 (lot V1 de docs/multiplateforme.md) : vision/commun.py, vision/qwen35.py et l'entrée des
images dans architectures/qwen35.py, sur des miniatures à poids aléatoires (tests/fabrique.py), avec la référence
NumPy de F. Jamais un vrai modèle sur ce backend.

  TestPng           notre décodeur contre des PNG écrits ici : toutes les couleurs et profondeurs, les 5 filtres
                    (Paeth compris), Adam7, tRNS, plusieurs IDAT ; blocs abîmés ou tronqués refusés
  TestEntrees       data URL, base64 nu, octets, Path ; adresses web et formats inconnus refusés ; l'image de R0 ;
                    JPEG par sips (macOS) quand Pillow manque ; fond blanc
  TestTailles       taille alignée (480 × 300 → 288 × 480 comme Ollama, bornes) ; redimensionnement contre une
                    version directe, pixel par pixel, écrite ici (et Pillow s'il est installé)
  TestProjecteur    en-tête du vrai mmproj du 9B (s'il est là) ; refus clairs ; ordre de fusion des pièces ;
                    plongements de l'encodeur contre une implémentation NumPy écrite ici en float64 (convolution des
                    pièces, positions bilinéaires, RoPE 2D par rotate_half, attention, GELU, fusion 2 × 2)
  TestTexte         deplier ; positions 3D contre get_rope_index (réécrit ici) ; logits de Qwen35 avec deux images
                    contre une implémentation NumPy (IMROPE de transformers) ; un appel, morceaux qui coupent les
                    images et jeton par jeton : mêmes logits ; instantané après l'image ; refus clairs
  TestBackendsRapides  ggml-cpu et mlx-cpu (s'ils sont là) : mêmes plongements et logits avec images que NumPy (F32)
  TestVraiModele    (LUMEN_VRAIS_MODELES=1, ggml-cpu ou mlx-cpu) le 9B et son projecteur : r0-image-test.png → « LUMEN
                    2026 » exactement, comme Ollama ; le critère complet est outils/verifier_r0.py --image

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_vision_qwen35 -v
"""
from __future__ import annotations

import base64
import gc
import hashlib
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fabrique  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul  # noqa: E402
from lumen_moteur.architectures import qwen35 as arch_qwen35  # noqa: E402
from lumen_moteur import outils_appel  # noqa: E402
from lumen_moteur.catalogue import ModeleNonPrisEnCharge  # noqa: E402
from lumen_moteur.gabarit import Gabarit  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen, signature_images  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402
from lumen_moteur.serveur import Serveur, images_des_messages, servir  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402
from lumen_moteur.vision import commun  # noqa: E402
from lumen_moteur.vision import qwen35 as V  # noqa: E402

MOTEUR = Path(__file__).resolve().parent.parent
REF = calcul.charger("numpy")
IMAGE_R0 = MOTEUR / "mesures" / "r0-image-test.png"
VRAI_9B = fabrique.BLOBS / "sha256-49d470957cebe56aee450cda02f5d0c46b9c48a8212481a9338ec668a1938bbc"
VRAI_MMPROJ_9B = fabrique.BLOBS / "sha256-2b662e79ae4ec2714c43fc8a9fb59b83114ea60891a599573b5d057c5f9fa47f"
TAILLES_TEXTE = dict(couches=8, rangs=6, tetes=6)          # comme test_arch_qwen35 : attention en 3 et 7


def _ecart(obtenu, attendu) -> float:
    """max |obtenu − attendu| / max |attendu|."""
    obtenu, attendu = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    return float(np.abs(obtenu - attendu).max() / max(np.abs(attendu).max(), 1e-30))


# ---------------------------------------------------------------------------------------------------------------
# PNG écrits ici, octet par octet (indépendants du décodeur)

ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))
CANAUX = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def _octets_lignes(e: np.ndarray, profondeur: int) -> np.ndarray:
    h, w, c = e.shape
    v = e.reshape(h, w * c).astype(np.uint32)
    if profondeur == 16:
        return np.stack([(v >> 8) & 255, v & 255], axis=2).reshape(h, w * c * 2).astype(np.uint8)
    if profondeur == 8:
        return v.astype(np.uint8)
    bits = ((v[:, :, None] >> np.arange(profondeur - 1, -1, -1)) & 1).reshape(h, -1).astype(np.uint8)
    return np.packbits(bits, axis=1)


def _filtrer(lignes: np.ndarray, bpp: int, types) -> bytes:
    """Filtres PNG d'après la norme, en Python pur : le type de la ligne y est types[y % len(types)]."""
    sortie, prec = [], [0] * lignes.shape[1]
    for y in range(lignes.shape[0]):
        f, brut, ligne = types[y % len(types)], [int(v) for v in lignes[y]], []
        for i, r in enumerate(brut):
            a = brut[i - bpp] if i >= bpp else 0
            b, c = prec[i], (prec[i - bpp] if i >= bpp else 0)
            if f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
            else:
                pred = (0, a, b, (a + b) // 2)[f]
            ligne.append((r - pred) % 256)
        sortie.append(bytes([f] + ligne))
        prec = brut
    return b"".join(sortie)


def ecrire_png(e: np.ndarray, couleur: int, profondeur: int, types=(0, 1, 2, 3, 4), entrelace=False, palette=None,
               trns: bytes | None = None, abimer: bool = False) -> bytes:
    h, w, c = e.shape
    bpp = max(1, c * profondeur // 8)
    if entrelace:
        flux = b"".join(_filtrer(_octets_lignes(e[y0::dy, x0::dx], profondeur), bpp, types)
                        for x0, y0, dx, dy in ADAM7 if e[y0::dy, x0::dx].size)
    else:
        flux = _filtrer(_octets_lignes(e, profondeur), bpp, types)
    z = zlib.compress(flux)
    blocs = [(b"IHDR", struct.pack(">IIBBBBB", w, h, profondeur, couleur, 0, 0, int(entrelace)))]
    if palette is not None:
        blocs.append((b"PLTE", np.asarray(palette, np.uint8).tobytes()))
    if trns is not None:
        blocs.append((b"tRNS", trns))
    blocs += [(b"tEXt", b"Comment\x00test"), (b"IDAT", z[: len(z) // 2]), (b"IDAT", z[len(z) // 2 :]), (b"IEND", b"")]
    sortie = commun.SIGNATURE_PNG
    for t, d in blocs:
        crc = zlib.crc32(t + d) & 0xFFFFFFFF
        sortie += struct.pack(">I", len(d)) + t + d + struct.pack(">I", crc ^ (1 if abimer and t == b"IDAT" else 0))
    return sortie


def attendu_rgba(e, couleur, profondeur, palette=None, alphas=None, cle=None) -> np.ndarray:
    def huit(v):
        v = v.astype(np.int64)
        return (v >> 8 if profondeur == 16 else v * 255 // (2**profondeur - 1)).astype(np.uint8)

    h, w = e.shape[:2]
    a = np.full((h, w), 255, np.uint8)
    if couleur == 3:
        rgb = np.asarray(palette, np.uint8)[e[:, :, 0]]
        if alphas is not None:
            table = np.full(len(palette), 255, np.uint8)
            table[: len(alphas)] = alphas
            a = table[e[:, :, 0]]
    else:
        rgb = np.repeat(huit(e[:, :, :1]), 3, axis=2) if couleur in (0, 4) else huit(e[:, :, :3])
        if couleur in (4, 6):
            a = huit(e[:, :, -1])
        elif cle is not None:
            a = np.where((e[:, :, : len(cle)] == np.asarray(cle)).all(axis=2), 0, 255).astype(np.uint8)
    return np.concatenate([rgb, a[:, :, None]], axis=2)


class TestPng(unittest.TestCase):
    CAS = [(0, 1), (0, 2), (0, 4), (0, 8), (0, 16), (2, 8), (2, 16), (3, 1), (3, 2), (3, 4), (3, 8), (4, 8), (4, 16),
           (6, 8), (6, 16)]

    def echantillons(self, couleur, profondeur, h=11, w=13, graine=0):
        rng = np.random.default_rng(graine)
        haut = 2**profondeur if couleur != 3 else min(2**profondeur, 7)
        return rng.integers(0, haut, (h, w, CANAUX[couleur])).astype(np.uint16 if profondeur == 16 else np.uint8)

    def test_couleurs_profondeurs_filtres(self):
        palette = np.random.default_rng(9).integers(0, 256, (7, 3))
        for couleur, profondeur in self.CAS:
            for types in ((0,), (0, 1, 2), (0, 1, 2, 3, 4), (4,), (3,)):
                for entrelace in (False, True):
                    with self.subTest(couleur=couleur, profondeur=profondeur, types=types, entrelace=entrelace):
                        e = self.echantillons(couleur, profondeur, graine=couleur * 31 + profondeur)
                        png = ecrire_png(e, couleur, profondeur, types, entrelace, palette if couleur == 3 else None)
                        obtenu = commun.decoder_png(png)
                        np.testing.assert_array_equal(obtenu, attendu_rgba(e, couleur, profondeur, palette))
                        np.testing.assert_array_equal(commun.decoder_png(png, alpha=False), obtenu[:, :, :3])

    def test_petites_tailles_entrelacees(self):
        """1 × 1, 1 × 9, 9 × 1, 3 × 2 : passes Adam7 vides."""
        for h, w in ((1, 1), (1, 9), (9, 1), (3, 2), (8, 8), (9, 17)):
            e = self.echantillons(2, 8, h, w, graine=h * w)
            for entrelace in (False, True):
                png = ecrire_png(e, 2, 8, (0, 1, 2, 3, 4), entrelace)
                np.testing.assert_array_equal(commun.decoder_png(png), attendu_rgba(e, 2, 8), f"{h}×{w}")

    def test_transparence_trns(self):
        palette = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [9, 9, 9]])
        e = self.echantillons(3, 8, graine=4) % 4
        png = ecrire_png(e, 3, 8, palette=palette, trns=bytes([0, 128]))
        np.testing.assert_array_equal(commun.decoder_png(png), attendu_rgba(e, 3, 8, palette, alphas=[0, 128]))
        g = self.echantillons(0, 16, graine=5) % 3
        png = ecrire_png(g, 0, 16, trns=struct.pack(">H", 1))
        np.testing.assert_array_equal(commun.decoder_png(png), attendu_rgba(g, 0, 16, cle=[1]))
        c = self.echantillons(2, 8, graine=6) % 2
        png = ecrire_png(c, 2, 8, trns=struct.pack(">3H", 1, 0, 1))
        np.testing.assert_array_equal(commun.decoder_png(png), attendu_rgba(c, 2, 8, cle=[1, 0, 1]))

    def test_grande_image_paeth(self):
        """Front d'onde sur une image plus grande, toutes lignes en Paeth ou en moyenne : rapide et juste."""
        e = (np.add.outer(np.arange(150), np.arange(220))[:, :, None] * np.array([1, 3, 7]) % 256).astype(np.uint8)
        e[40:60, 50:90] = 17
        lignes = _octets_lignes(e, 8)
        bpp = 3
        flux = bytearray()
        prec = np.zeros(lignes.shape[1], np.int64)
        for y in range(lignes.shape[0]):               # Paeth vectorisé ici, pour écrire vite une grande image
            brut = lignes[y].astype(np.int64)
            a = np.concatenate([np.zeros(bpp, np.int64), brut[:-bpp]])
            c = np.concatenate([np.zeros(bpp, np.int64), prec[:-bpp]])
            p = a + prec - c
            pa, pb, pc = np.abs(p - a), np.abs(p - prec), np.abs(p - c)
            pred = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, prec, c))
            flux += bytes([4]) + ((brut - pred) % 256).astype(np.uint8).tobytes()
            prec = brut
        z = zlib.compress(bytes(flux))
        png = commun.SIGNATURE_PNG + b"".join(
            struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
            for t, d in ((b"IHDR", struct.pack(">IIBBBBB", 220, 150, 8, 2, 0, 0, 0)), (b"IDAT", z), (b"IEND", b"")))
        np.testing.assert_array_equal(commun.decoder_png(png, alpha=False), e)

    def test_refus(self):
        e = self.echantillons(2, 8)
        bon = ecrire_png(e, 2, 8)
        for nom, octets in (("crc", ecrire_png(e, 2, 8, abimer=True)), ("tronqué", bon[: len(bon) // 2]),
                            ("signature", b"\x89PNX" + bon[4:]), ("vide", commun.SIGNATURE_PNG)):
            with self.subTest(nom), self.assertRaises(commun.ErreurImage):
                commun.decoder_png(octets)
        ihdr = struct.pack(">IIBBBBB", 4, 4, 3, 2, 0, 0, 0)                    # profondeur 3 : interdite
        faux = commun.SIGNATURE_PNG + struct.pack(">I", 13) + b"IHDR" + ihdr + struct.pack(
            ">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF)
        with self.assertRaises(commun.ErreurImage):
            commun.decoder_png(faux + bon[33:])
        geant = struct.pack(">IIBBBBB", 100_000, 100_000, 8, 2, 0, 0, 0)
        bombe = commun.SIGNATURE_PNG + struct.pack(">I", 13) + b"IHDR" + geant + struct.pack(
            ">I", zlib.crc32(b"IHDR" + geant) & 0xFFFFFFFF) + bon[33:]
        with self.assertRaises(commun.ErreurImage) as e_:
            commun.decoder_png(bombe)
        self.assertIn("millions", str(e_.exception))


class TestEntrees(unittest.TestCase):
    def test_image_r0(self):
        img = commun.decoder_image(IMAGE_R0)
        self.assertEqual((img.shape, img.dtype), ((300, 480, 3), np.uint8))
        self.assertEqual(img[0, 0].tolist(), [255, 255, 255])
        self.assertEqual(img[200, 150].tolist(), [220, 30, 30])         # centre du disque rouge
        self.assertEqual(img[200, 335].tolist(), [30, 60, 220])         # carré bleu
        self.assertEqual(img[30:79, 30:450].min(), 0)                   # texte noir

    def test_formes_d_entree(self):
        octets = IMAGE_R0.read_bytes()
        b64 = base64.b64encode(octets).decode()
        attendu = commun.decoder_image(IMAGE_R0)
        for source in (octets, bytearray(octets), memoryview(octets), b64, "data:image/png;base64," + b64,
                       " data:image/png;base64," + "\n".join(b64[i : i + 76] for i in range(0, len(b64), 76)),
                       b64.rstrip("=")):
            np.testing.assert_array_equal(commun.decoder_image(source), attendu)
        for mauvais in ("https://exemple.fr/chat.png", "data:image/png,brut", "data:image/png;base64", "???",
                        b"ceci n'est pas une image", 12, "", str(IMAGE_R0)):
            with self.subTest(mauvais=str(mauvais)[:30]), self.assertRaises(commun.ErreurImage):
                commun.decoder_image(mauvais)
        self.assertEqual([commun.format_image(o) for o in (octets, b"\xff\xd8\xff\xe0", b"RIFF\0\0\0\0WEBPVP8 ",
                                                           b"GIF89a", b"BM", b"??")],
                         ["png", "jpeg", "webp", "gif", "bmp", "inconnu"])

    def test_fond_blanc(self):
        rgba = np.array([[[10, 20, 30, 0], [10, 20, 30, 255], [0, 0, 0, 128]]], np.uint8)
        self.assertEqual(commun.sur_fond_blanc(rgba).tolist(), [[[255, 255, 255], [10, 20, 30], [127, 127, 127]]])
        e = np.zeros((2, 2, 4), np.uint8)
        png = ecrire_png(e, 6, 8)
        self.assertEqual(commun.decoder_image(png).tolist(), [[[255] * 3] * 2] * 2)

    @unittest.skipUnless(platform.system() == "Darwin" and shutil.which("sips"), "sips : macOS seulement")
    def test_jpeg_par_sips_ou_pillow(self):
        """JPEG : Pillow s'il est là, sinon sips (macOS) ; à peu près les pixels du PNG d'origine."""
        with tempfile.TemporaryDirectory() as d:
            jpeg = Path(d) / "r0.jpg"
            subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "best", str(IMAGE_R0), "--out",
                            str(jpeg)], capture_output=True, check=True, timeout=60)
            img = commun.decoder_image(jpeg.read_bytes())
        attendu = commun.decoder_image(IMAGE_R0)
        self.assertEqual(img.shape, attendu.shape)
        self.assertLess(np.abs(img.astype(int) - attendu).mean(), 4.0)

    def test_sans_pillow_ni_sips(self):
        """Hors macOS, sans Pillow : un JPEG est refusé par un message qui dit quoi installer."""
        import unittest.mock as m

        with m.patch.object(commun, "_par_pillow", return_value=None), m.patch.object(commun.platform, "system",
                                                                                     return_value="Linux"):
            with self.assertRaises(commun.ErreurImage) as e:
                commun.decoder_image(b"\xff\xd8\xff\xe0" + b"\0" * 64)
        self.assertIn("Pillow", str(e.exception))


# ---------------------------------------------------------------------------------------------------------------
# Tailles et redimensionnement

def _noyau(nom: str):
    if nom == "bilineaire":
        return 1.0, lambda x: max(0.0, 1.0 - abs(x))

    def cubique(x, a=-0.5):
        x = abs(x)
        if x < 1:
            return ((a + 2) * x - (a + 3)) * x * x + 1
        if x < 2:
            return (((x - 5) * x + 8) * x - 4) * a
        return 0.0

    return 2.0, cubique


def _ligne_a_la_main(valeurs: list[float], n: int, nom: str) -> list[int]:
    """Un axe rééchantillonné pixel par pixel, comme Pillow (noyau élargi en réduction, poids renormalisés)."""
    appui, k = _noyau(nom)
    echelle = len(valeurs) / n
    fs = max(echelle, 1.0)
    sortie = []
    for i in range(n):
        centre = (i + 0.5) * echelle
        a = max(int(centre - appui * fs + 0.5), 0)
        b = min(int(centre + appui * fs + 0.5), len(valeurs))
        poids = [k((x - centre + 0.5) / fs) for x in range(a, b)]
        total = 0.0
        for p in poids:                                 # pas sum() : compensée depuis Python 3.12
            total += p
        v = 0.0
        for p, x in zip(poids, range(a, b)):
            v += p / total * valeurs[x]
        sortie.append(min(255, max(0, math.floor(v + 0.5))))
    return sortie


def redimensionner_a_la_main(img: np.ndarray, h: int, w: int, nom: str) -> np.ndarray:
    x = img.astype(np.int64)
    if w != x.shape[1]:
        x = np.array([[_ligne_a_la_main(list(x[y, :, c]), w, nom) for c in range(x.shape[2])]
                      for y in range(x.shape[0])]).transpose(0, 2, 1)
    if h != x.shape[0]:
        x = np.array([[_ligne_a_la_main(list(x[:, col, c]), h, nom) for c in range(x.shape[2])]
                      for col in range(x.shape[1])]).transpose(2, 0, 1)
    return x.astype(np.uint8)


class TestTailles(unittest.TestCase):
    def test_taille_alignee(self):
        t = lambda h, w: commun.taille_alignee(h, w, 32, 8 * 1024, 4096 * 1024)    # noqa: E731
        self.assertEqual(t(300, 480), (288, 480))          # R0 : 9 × 15 = 135 jetons, comme Ollama
        self.assertEqual(t(64, 64), (96, 96))              # 4 jetons < 8 : agrandie
        h, w = t(3000, 4000)
        self.assertTrue(h % 32 == 0 and w % 32 == 0 and h * w <= 4096 * 1024 and abs(w / h - 4 / 3) < 0.05)
        h, w = t(2048, 2048)
        self.assertEqual((h, w), (2048, 2048))
        self.assertEqual(t(5, 9), (96, 128))
        with self.assertRaises(commun.ErreurImage):
            t(1, 300)
        with self.assertRaises(commun.ErreurImage):
            t(0, 10)

    def test_redimensionner_contre_pixel_par_pixel(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, (13, 17, 3)).astype(np.uint8)
        for h, w in ((7, 9), (26, 31), (13, 5), (4, 17), (13, 17)):
            for nom in ("bicubique", "bilineaire"):
                with self.subTest(h=h, w=w, filtre=nom):
                    np.testing.assert_array_equal(commun.redimensionner(img, h, w, nom),
                                                  redimensionner_a_la_main(img, h, w, nom))
        constante = np.full((20, 30, 3), 77, np.uint8)
        np.testing.assert_array_equal(commun.redimensionner(constante, 7, 11), np.full((7, 11, 3), 77))

    def test_contre_pillow(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow absent de moteur/.venv")
        img = commun.decoder_image(IMAGE_R0)
        for h, w in ((288, 480), (150, 240), (512, 800)):
            pil = np.asarray(Image.fromarray(img).resize((w, h), Image.BICUBIC))
            self.assertLessEqual(int(np.abs(commun.redimensionner(img, h, w).astype(int) - pil).max()), 1)


# ---------------------------------------------------------------------------------------------------------------
# Projecteur

def _poids(g, nom: str) -> np.ndarray:
    t = g.tenseurs[nom]
    return decoder(t.nom_type, np.frombuffer(g.octets(nom), np.uint8)).reshape(tuple(reversed(t.dims))).astype(
        np.float64)


def _ln(x, w, b, eps):
    m = x.mean(-1, keepdims=True)
    return (x - m) / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + eps) * w + b


def _gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def _gelu_erf(x):
    return 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def vision_a_la_main(g, prete: V.ImagePrete, ordre_qkv=(0, 1, 2)) -> np.ndarray:
    """Plongements (n, projection) en float64, d'après transformers (Qwen3_5VisionModel), sans F."""
    m = g.meta
    v = "clip.vision."
    E, H, P, fu = (int(m[v + k]) for k in ("embedding_length", "attention.head_count", "patch_size",
                                           "spatial_merge_size"))
    L, eps, D = int(m[v + "block_count"]), float(m[v + "attention.layer_norm_epsilon"]), E // H
    noyau = _poids(g, "v.patch_embd.weight") + _poids(g, "v.patch_embd.weight.1")        # (E, 3, P, P)
    x = prete.pieces.astype(np.float64) @ noyau.reshape(E, -1).T + _poids(g, "v.patch_embd.bias")
    table = _poids(g, "v.position_embd.weight")
    cote = math.isqrt(table.shape[0])
    table = table.reshape(cote, cote, E)
    gh, gw = prete.grille
    for i, (r, c) in enumerate(zip(prete.lignes, prete.colonnes)):              # bilinéaire, coins alignés
        y = r * (cote - 1) / (gh - 1) if gh > 1 else 0.0
        xx = c * (cote - 1) / (gw - 1) if gw > 1 else 0.0
        y0, x0 = int(y), int(xx)
        y1, x1, fy, fx = min(y0 + 1, cote - 1), min(x0 + 1, cote - 1), y - y0, xx - x0
        x[i] += ((1 - fy) * (1 - fx) * table[y0, x0] + (1 - fy) * fx * table[y0, x1] + fy * (1 - fx) * table[y1, x0]
                 + fy * fx * table[y1, x1])
    inv = 1.0 / 10000.0 ** (np.arange(0, D // 2, 2) / (D // 2))                 # D/4 fréquences
    freqs = np.concatenate([prete.lignes[:, None] * inv, prete.colonnes[:, None] * inv], axis=1)
    emb = np.concatenate([freqs, freqs], axis=1)
    cos, sin = np.cos(emb)[:, None, :], np.sin(emb)[:, None, :]

    def tourner(t):                                                             # rotate_half de transformers
        return t * cos + np.concatenate([-t[..., D // 2 :], t[..., : D // 2]], axis=-1) * sin

    N = x.shape[0]
    for l in range(L):
        w = lambda n: _poids(g, f"v.blk.{l}.{n}")                              # noqa: E731
        a = _ln(x, w("ln1.weight"), w("ln1.bias"), eps)
        qkv = (a @ w("attn_qkv.weight").T + w("attn_qkv.bias")).reshape(N, 3, H, D)
        q, k, vv = (qkv[:, i] for i in ordre_qkv)
        q, k = tourner(q), tourner(k)
        s = np.einsum("ihd,jhd->hij", q, k) / math.sqrt(D)
        p = np.exp(s - s.max(-1, keepdims=True))
        o = np.einsum("hij,jhd->ihd", p / p.sum(-1, keepdims=True), vv).reshape(N, E)
        x = x + o @ w("attn_out.weight").T + w("attn_out.bias")
        a = _gelu_tanh(_ln(x, w("ln2.weight"), w("ln2.bias"), eps) @ w("ffn_up.weight").T + w("ffn_up.bias"))
        x = x + a @ w("ffn_down.weight").T + w("ffn_down.bias")
    x = _ln(x, _poids(g, "v.post_ln.weight"), _poids(g, "v.post_ln.bias"), eps).reshape(N // fu**2, fu * fu * E)
    x = _gelu_erf(x @ _poids(g, "mm.0.weight").T + _poids(g, "mm.0.bias"))
    return x @ _poids(g, "mm.2.weight").T + _poids(g, "mm.2.bias")


class _Miniatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dossier = tempfile.TemporaryDirectory(prefix="lumen-vision-")
        d = cls._dossier.name
        cls.chemins = {"clip": fabrique.fabriquer("clip", "Q8_0", d),
                       "clip-f16": fabrique.fabriquer("clip", "F16", d, couches=3),
                       "texte": fabrique.fabriquer("qwen35", "Q8_0", d, **TAILLES_TEXTE)}
        cls.g = {nom: ouvrir(ch) for nom, ch in cls.chemins.items()}

    @classmethod
    def tearDownClass(cls):
        fabrique.ranger(cls._dossier, *cls.g.values())   # projecteurs retenus par un cycle (exception d'assertRaises)

    def projecteur(self, nom="clip", **reglages) -> V.Projecteur:
        return V.Projecteur(self.g[nom], REF, **reglages)

    def image(self, h=70, w=100, graine=0) -> np.ndarray:
        return np.random.default_rng(graine).integers(0, 256, (h, w, 3)).astype(np.uint8)

    def ecrire_variante(self, modifier) -> Path:
        plan = fabrique.planifier("clip", "Q8_0")
        modifier(plan)
        chemin = Path(self._dossier.name) / f"variante-{len(os.listdir(self._dossier.name))}.gguf"
        return fabrique.ecrire(chemin, plan.meta, plan.tenseurs)


class TestProjecteur(_Miniatures):
    @unittest.skipUnless(VRAI_MMPROJ_9B.exists(), "projecteur du 9B absent de cette machine")
    def test_vrai_projecteur_9b(self):
        g = ouvrir(VRAI_MMPROJ_9B)
        try:
            self.assertIsNone(V.diagnostic(g))
            h = V.hyper(g.meta, 2304)
            self.assertEqual((h.plongement, h.ff, h.couches, h.tetes, h.dim_tete, h.piece, h.fusion, h.projection,
                              h.cote_positions, h.activation), (1152, 4304, 27, 16, 72, 16, 2, 4096, 48, "gelu"))
        finally:
            g.fermer()

    def test_refus_clairs(self):
        def type_(plan):
            plan.meta["clip.projector_type"] = fabrique.Valeur(fabrique.CHAINE, "gemma3")

        def profondes(plan):
            plan.meta["clip.vision.is_deepstack_layers"] = fabrique.Valeur(fabrique.TABLEAU, [True, False],
                                                                           fabrique.BOOL)

        def manque(plan):
            plan.tenseurs = [t for t in plan.tenseurs if t.nom != "v.blk.1.ffn_up.weight"]

        for modifier, morceau in ((type_, "gemma3"), (profondes, "deepstack"), (manque, "v.blk.1.ffn_up.weight")):
            g = ouvrir(self.ecrire_variante(modifier))
            try:
                self.assertIn(morceau, V.diagnostic(g))
                with self.assertRaises(ModeleNonPrisEnCharge) as e:
                    V.Projecteur(g, REF)
                self.assertIn(morceau, str(e.exception))
            finally:
                g.fermer()
        self.assertIn("clip", V.diagnostic(self.g["texte"]))

    def test_ordre_de_fusion_et_pieces(self):
        lignes, colonnes = V.ordre_de_fusion(4, 6, 2)
        attendu = [(2 * bl + i, 2 * bc + j) for bl in range(2) for bc in range(3) for i in range(2) for j in range(2)]
        self.assertEqual(list(zip(lignes.tolist(), colonnes.tolist())), attendu)
        p = self.projecteur(min_jetons=1)
        img = self.image(70, 100)
        prete = p.pretraiter(img)
        H, W = p.taille(70, 100)
        self.assertEqual((prete.taille, prete.grille, prete.origine), ((H, W), (H // 16, W // 16), (70, 100)))
        x = commun.normaliser(commun.redimensionner(img, H, W), (0.5,) * 3, (0.5,) * 3).transpose(2, 0, 1)
        for i, (r, c) in enumerate(zip(prete.lignes, prete.colonnes)):
            np.testing.assert_array_equal(prete.pieces[i], x[:, r * 16 : r * 16 + 16, c * 16 : c * 16 + 16].reshape(-1))
        self.assertIs(p.pretraiter(prete), prete)
        self.assertEqual(p.pretraiter(img).empreinte, prete.empreinte)
        self.assertNotEqual(p.pretraiter(self.image(70, 100, graine=1)).empreinte, prete.empreinte)

    def test_encodeur_contre_numpy_a_la_main(self):
        """F-numpy = vision_a_la_main, pour une grille carrée égale à celle des positions apprises (4 × 4) et pour
        des grilles plus grandes et pas carrées (positions interpolées), en Q8_0 et en F16 ; q et k échangés se
        voient."""
        for nom, (h, w) in (("clip", (64, 64)), ("clip", (96, 64)), ("clip-f16", (40, 130))):
            with self.subTest(nom=nom, taille=(h, w)):
                p = self.projecteur(nom, min_jetons=1)
                img = self.image(h, w, graine=h + w)
                enc = p.encoder(img)
                prete = p.pretraiter(img)
                attendu = vision_a_la_main(self.g[nom], prete)
                gh, gw = prete.grille
                self.assertEqual((enc.grille, enc.plongements.shape, enc.plongements.dtype),
                                 ((gh // 2, gw // 2), (gh * gw // 4, 256), np.float32))
                self.assertLess(_ecart(enc.plongements, attendu), 1e-4)
                self.assertGreater(_ecart(vision_a_la_main(self.g[nom], prete, (0, 2, 1)), attendu), 1e-3)
                self.assertEqual(enc.details["pieces"], gh * gw)

    def test_bornes_de_jetons(self):
        p = self.projecteur(min_jetons=1, max_jetons=6)
        enc = p.encoder(self.image(300, 480))
        self.assertLessEqual(enc.jetons, 6)
        self.assertEqual(enc.origine, (300, 480))
        with self.assertRaises(ValueError):
            self.projecteur(min_jetons=10, max_jetons=5)
        with self.assertRaises(commun.ErreurImage):
            p.encoder(np.zeros((10, 10), np.uint8))

    def test_limite_par_defaut_et_variable(self):
        """1 024 jetons par défaut, puce ou processeur : 1 536 × 1 536 est réduite à 1 024 × 1 024 (proportions
        gardées) ; LUMEN_VISION_MAX_JETONS la change ; une valeur fausse est refusée clairement."""
        import unittest.mock as m

        with m.patch.dict(os.environ, {V.VARIABLE_MAX_JETONS: ""}):
            p = self.projecteur()
        self.assertEqual((p.max_jetons, p.taille(1536, 1536), p.taille(768, 1024)), (1024, (1024, 1024), (768, 1024)))
        h, w = p.taille(1536, 2048)
        self.assertTrue(h * w <= 1024 * 32 * 32 and abs(w / h - 4 / 3) < 0.05)
        with m.patch.dict(os.environ, {V.VARIABLE_MAX_JETONS: "256"}):
            self.assertEqual(self.projecteur().taille(1536, 1536), (512, 512))
            self.assertEqual(self.projecteur(max_jetons=64).max_jetons, 64)       # l'argument passe avant
        with m.patch.dict(os.environ, {V.VARIABLE_MAX_JETONS: "beaucoup"}), self.assertRaises(ValueError) as e:
            self.projecteur()
        self.assertIn(V.VARIABLE_MAX_JETONS, str(e.exception))

    def test_attention_par_blocs(self):
        """Attention du ViT par blocs de requêtes = en un bloc = vision_a_la_main ; taille des blocs bornée par
        octets_attention (16 têtes × 4 096 pièces : 256 requêtes pour 64 Mo)."""
        img = self.image(96, 160, graine=5)
        un = self.projecteur(min_jetons=1, octets_attention=None)
        blocs = self.projecteur(min_jetons=1, octets_attention=4 * 16 * 60 * 4)    # 16 requêtes : 4 blocs sur 60
        N = un.pretraiter(img).pieces.shape[0]
        self.assertEqual((N, un.bloc_requetes(N), blocs.bloc_requetes(N)), (60, 60, 16))
        attendu = vision_a_la_main(self.g["clip"], un.pretraiter(img))
        self.assertLess(_ecart(un.encoder(img).plongements, attendu), 1e-4)
        self.assertLess(_ecart(blocs.encoder(img).plongements, attendu), 1e-4)
        p = self.projecteur()
        p.h = V.Hyper(**{**p.h.__dict__, "tetes": 16})
        self.assertEqual(p.bloc_requetes(4096), 256)
        self.assertEqual(p.bloc_requetes(100), 100)


# ---------------------------------------------------------------------------------------------------------------
# Texte : images dans avancer

def _rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def qwen35_a_la_main(g, x: np.ndarray, pos3: np.ndarray) -> np.ndarray:
    """Logits (T, V) en float64 de qwen35 pour des plongements d'entrée x (T, E) et des positions (3, T) (t, h, w) ;
    RoPE multi-sections entrelacée écrite comme apply_interleaved_mrope de transformers."""
    m, a = g.meta, "qwen35."
    H, Hkv, D = (int(m[a + k]) for k in ("attention.head_count", "attention.head_count_kv", "attention.key_length"))
    Hk, Dk, Hv, I = (int(m[a + k]) for k in ("ssm.group_count", "ssm.state_size", "ssm.time_step_rank",
                                             "ssm.inner_size"))
    R, base, eps = int(m[a + "rope.dimension_count"]), float(m[a + "rope.freq_base"]), float(
        m[a + "attention.layer_norm_rms_epsilon"])
    sections = [int(s) for s in m[a + "rope.dimension_sections"]]
    L = int(m[a + "block_count"]) - int(m[a + "nextn_predict_layers"])
    Dv, T = I // Hv, x.shape[0]
    freqs = pos3[:, :, None].astype(np.float64) * base ** (-np.arange(0, R, 2) / R)[None, None, :]   # (3, T, R/2)
    angle = freqs[0].copy()
    for dim, offset in ((1, 1), (2, 2)):
        angle[:, offset : sections[dim] * 3 : 3] = freqs[dim][:, offset : sections[dim] * 3 : 3]
    rot = np.exp(1j * angle)[:, None, :]
    for l in range(L):
        b = f"blk.{l}."
        w = lambda n: _poids(g, b + n)                                           # noqa: E731
        h = _rms(x, w("attn_norm.weight"), eps)
        if b + "attn_qkv.weight" in g.tenseurs:
            qkv, z = h @ w("attn_qkv.weight").T, h @ w("attn_gate.weight").T
            noyau = w("ssm_conv1d.weight")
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
                S = np.zeros((Dk, Dv))
                for t in range(T):
                    kt, qt = k[t, j % Hk], q[t, j % Hk] / np.sqrt(Dk)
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
            for u in (q, k):
                c = (u[..., : R // 2] + 1j * u[..., R // 2 : R]) * rot
                u[..., : R // 2], u[..., R // 2 : R] = c.real, c.imag
            o = np.zeros((T, H, D))
            futur = np.triu(np.ones((T, T), dtype=bool), 1)                     # causal dans l'ordre de la séquence
            for tq in range(H):
                kv = tq // (H // Hkv)
                s = np.where(futur, -np.inf, q[:, tq] @ k[:, kv].T / np.sqrt(D))
                p = np.exp(s - s.max(axis=1, keepdims=True))
                o[:, tq] = (p / p.sum(axis=1, keepdims=True)) @ v[:, kv]
            y = (o.reshape(T, H * D) * _sig(porte)) @ w("attn_output.weight").T
        x = x + y
        h = _rms(x, w("post_attention_norm.weight"), eps)
        porte = h @ w("ffn_gate.weight").T
        x = x + ((porte * _sig(porte)) * (h @ w("ffn_up.weight").T)) @ w("ffn_down.weight").T
    sortie = "output.weight" if "output.weight" in g.tenseurs else "token_embd.weight"
    return _rms(x, _poids(g, "output_norm.weight"), eps) @ _poids(g, sortie).T


def positions_transformers(ids: list[int], images: list[V.ImageEncodee], pad: int) -> np.ndarray:
    """(3, T) comme get_rope_index de Qwen3.5 (transformers) : texte t = h = w = position courante ; une image de grille
    fusionnée (gh, gw) commençant à la position courante p : (p, p + ligne, p + colonne), puis p += max(gh, gw)."""
    groupes, i = [], 0
    while i < len(ids):
        j = i
        while j < len(ids) and (ids[j] == pad) == (ids[i] == pad):
            j += 1
        groupes.append((ids[i] == pad, j - i))
        i = j
    pos, courant, n_img = [], 0, 0
    for image, n in groupes:
        if not image:
            pos.append(np.tile(np.arange(courant, courant + n), (3, 1)))
            courant += n
        else:
            gh, gw = images[n_img].grille
            n_img += 1
            t, hh, ww = np.meshgrid([0], np.arange(gh), np.arange(gw), indexing="ij")
            pos.append(np.stack([t.reshape(-1) + courant, hh.reshape(-1) + courant, ww.reshape(-1) + courant]))
            courant += max(gh, gw)
    return np.concatenate(pos, axis=1)


class TestTexte(_Miniatures):
    def setUp(self):
        self.arch = A.ouvrir(self.g["texte"], REF, A.Plan(contexte=256, type_kv="f32"))
        self.proj = self.projecteur(min_jetons=1)
        self.vs, self.pad, self.ve = V.jetons_vision(self.g["texte"].meta)

    def tearDown(self):
        del self.arch, self.proj                    # F-numpy garde des vues sur les fichiers : à lâcher avant fermer
        gc.collect()

    def prompt(self, graine=0):
        """Deux images (grilles 2 × 3 et 4 × 2) dans un prompt de texte ; rend (ids dépliés, images placées)."""
        rng = np.random.default_rng(graine)
        texte = lambda n: rng.integers(10, 200, n).tolist()                     # noqa: E731
        ids = texte(5) + [self.vs, self.pad, self.ve] + texte(4) + [self.vs, self.pad, self.ve] + texte(3)
        images = [self.proj.encoder(self.image(64, 96, graine=1)), self.proj.encoder(self.image(128, 64, graine=2))]
        self.assertEqual([im.grille for im in images], [(2, 3), (4, 2)])
        return V.deplier(ids, images, self.pad)

    def test_deplier(self):
        ids, images = self.prompt()
        self.assertEqual([im.debut for im in images], [6, 6 + 6 + 1 + 4 + 1])
        self.assertEqual(len(ids), 5 + 3 + 4 + 3 + 3 + 6 - 1 + 8 - 1)
        for im in images:
            self.assertEqual(ids[im.debut - 1 : im.debut + im.jetons + 1],
                             [self.vs] + [self.pad] * im.jetons + [self.ve])
        encore, memes = V.deplier(ids, images, self.pad)                       # déjà déplié : tel quel
        self.assertEqual((encore, [im.debut for im in memes]), (ids, [im.debut for im in images]))
        with self.assertRaises(ValueError):
            V.deplier(ids[:-12], images, self.pad)
        with self.assertRaises(ValueError):
            V.deplier([1, 2, 3], images, self.pad)
        with self.assertRaises(ValueError):
            V.jetons_vision({"tokenizer.ggml.tokens": ["a", "<|image_pad|>"]})

    def test_positions_3d(self):
        ids, images = self.prompt()
        attendu = positions_transformers(ids, images, self.pad)
        propres = [(im.debut, im.plongements, *im.grille) for im in images]
        rope, morceaux, decalage = arch_qwen35.positions_images(propres, 0, len(ids))
        np.testing.assert_array_equal(rope[:3], attendu)
        np.testing.assert_array_equal(rope[3], 0)
        self.assertEqual(decalage, attendu[0, -1] - (len(ids) - 1))
        self.assertEqual([(a, b) for a, b, _ in morceaux], [(im.debut, im.debut + im.jetons) for im in images])
        for coupes in ((3, 9, 20), (7,), (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)):
            bornes, d, parts = [0, *coupes, len(ids)], 0, []
            for p0, p1 in zip(bornes, bornes[1:]):
                r, _, d = arch_qwen35.positions_images(propres, p0, p1 - p0, d)
                parts.append(r)
            np.testing.assert_array_equal(np.concatenate(parts, axis=1), rope, str(coupes))

    def test_logits_contre_numpy_a_la_main(self):
        """Qwen35 (F-numpy, cache f32) avec deux images = qwen35_a_la_main sur les mêmes plongements d'entrée et les
        positions de transformers ; avec des positions 1D, l'écart se voit (les positions 3D comptent)."""
        self.proj.brancher(self.arch)
        ids, images = self.prompt()
        x = _poids(self.g["texte"], "token_embd.weight")[ids]
        for im in images:
            x[im.debut : im.debut + im.jetons] = im.plongements
        attendu = qwen35_a_la_main(self.g["texte"], x, positions_transformers(ids, images, self.pad))
        etat = self.arch.etat_neuf()
        obtenu = self.arch.avancer(ids, etat, images, tous_les_logits=True)
        self.assertLess(_ecart(obtenu, attendu), 1e-4)
        plat = np.tile(np.arange(len(ids)), (3, 1))
        self.assertGreater(_ecart(qwen35_a_la_main(self.g["texte"], x, plat), attendu), 1e-3)
        sans_image = self.arch.avancer(ids, self.arch.etat_neuf(), tous_les_logits=True)
        self.assertGreater(_ecart(sans_image, attendu), 1e-3)                  # les plongements comptent aussi

    def test_morceaux_et_jeton_par_jeton(self):
        """Un appel, morceaux internes de 4 jetons, appels coupés au milieu des images, jeton par jeton : mêmes
        logits ; la suite du texte (génération sans images) reprend au bon décalage ; instantané après l'image."""
        self.proj.brancher(self.arch)
        ids, images = self.prompt(graine=4)
        suite = [11, 12, 13]
        etat = self.arch.etat_neuf()
        un = self.arch.avancer(ids, etat, images, tous_les_logits=True)
        un_suite = [self.arch.avancer([j], etat) for j in suite]
        self.assertEqual(etat.extra[arch_qwen35.DECALAGE], (3 - 6) + (4 - 8))
        self.arch.morceau = 4
        quatre = self.arch.avancer(ids, self.arch.etat_neuf(), images, tous_les_logits=True)
        self.arch.morceau = arch_qwen35.MORCEAU
        for coupes in ((8, 10), (7, 9, 21, 22), tuple(range(1, len(ids)))):
            bornes, etat2, parts = [0, *coupes, len(ids)], self.arch.etat_neuf(), []
            for p0, p1 in zip(bornes, bornes[1:]):
                parts.append(self.arch.avancer(ids[p0:p1], etat2, images, tous_les_logits=True))
            with self.subTest(coupes=coupes[:6]):
                self.assertLess(_ecart(np.concatenate(parts), un), 1e-5)
                if len(coupes) == 2:
                    copie = self.arch.copier_etat(etat2)
                    for j, attendu in zip(suite, un_suite):
                        self.assertLess(_ecart(self.arch.avancer([j], copie), attendu), 1e-5)
        self.assertLess(_ecart(quatre, un), 1e-5)

    def test_refus_clairs(self):
        ids, images = self.prompt()
        with self.assertRaises(ValueError) as e:
            self.arch.avancer(ids, self.arch.etat_neuf(), images)          # pas de projecteur branché
        self.assertIn("projecteur", str(e.exception))
        self.proj.brancher(self.arch)
        self.assertTrue(self.arch.vision)
        for mauvais, morceau in ((["image"], "V1"), ([images[0].__class__(images[0].plongements, (2, 3))], "V1"),
                                 ([images[0], images[0]], "chevauchent"),
                                 ([V.ImageEncodee(np.zeros((6, 128), np.float32), (2, 3), 6)], "256")):
            with self.subTest(morceau=morceau), self.assertRaises(ValueError) as e:
                self.arch.avancer(ids, self.arch.etat_neuf(), mauvais)
            self.assertIn(morceau, str(e.exception))
        etroit = ouvrir(fabrique.fabriquer("qwen35", "Q8_0", self._dossier.name, plongement=128))
        try:
            autre = A.ouvrir(etroit, REF, A.Plan(contexte=64))
            with self.assertRaises(ModeleNonPrisEnCharge) as e:         # projecteur de 256 pour un texte de 128
                self.proj.brancher(autre)
            self.assertIn("128", str(e.exception))
            self.assertFalse(autre.vision)
            with self.assertRaises(ValueError):
                self.proj.brancher(object())
            del autre
        finally:
            gc.collect()
            etroit.fermer()


class TestBackendsRapides(_Miniatures):
    """ggml-cpu et mlx-cpu (s'ils sont là ; processeur seulement), en F32 : plongements de l'encodeur proches de ceux
    de NumPy (1e-3 : F-mlx garde en float16 les matrices de plus de 2²⁰ poids sur le processeur, mm.0 compris), et,
    pour les MÊMES plongements, mêmes logits que NumPy à 1e-4 (concat des plongements, IMROPE à h ≠ w). En Q8_0,
    ggml quantifie les activations en 8 bits (comme llama.cpp) : l'écart y est celui du texte seul."""

    def test_comme_numpy(self):
        noms = [n for n in ("ggml-cpu", "mlx-cpu") if calcul.disponible(n)]
        if not noms:
            self.skipTest("ni ggml-cpu ni mlx-cpu sur cette machine")
        d = self._dossier.name
        gt = ouvrir(fabrique.fabriquer("qwen35", "F32", d, **TAILLES_TEXTE))
        gv = ouvrir(fabrique.fabriquer("clip", "F32", d))
        vs, pad, ve = V.jetons_vision(gt.meta)
        img = self.image(96, 160, graine=7)
        sorties, reference = {}, None
        try:
            for nom in ["numpy"] + noms:
                try:
                    F = calcul.charger(nom)
                except calcul.CalculIndisponible as e:
                    self.skipTest(f"{nom} : {e}")
                proj = V.Projecteur(gv, F, min_jetons=1)
                enc = proj.encoder(img)
                reference = reference or enc                          # les plongements de NumPy pour tous
                arch = A.ouvrir(gt, F, A.Plan(contexte=256, type_kv="f32"))
                proj.brancher(arch)
                ids, images = V.deplier([10, 11, vs, pad, ve, 12, 13, 14], [reference], pad)
                sorties[nom] = (enc.plongements, np.asarray(arch.avancer(ids, arch.etat_neuf(), images,
                                                                         tous_les_logits=True)))
                del proj, arch
            for nom in noms:
                with self.subTest(backend=nom):
                    self.assertLess(_ecart(sorties[nom][0], sorties["numpy"][0]), 1e-3)
                    self.assertLess(_ecart(sorties[nom][1], sorties["numpy"][1]), 1e-4)
        finally:
            gc.collect()
            gt.fermer()
            gv.fermer()


def _data_url(img: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(ecrire_png(img, 2, 8)).decode()


class TestServeurImages(_Miniatures):
    """Le branchement (serveur.py, generateur.py) sur la miniature : image_url dans l'ordre, encodée et placée,
    contexte compté après, 400 clairs ; un 2e tour de la même conversation reprend son instantané, un 2e tour avec une
    AUTRE image de même taille (mêmes jetons) ne le reprend pas."""

    def setUp(self):
        self.addCleanup(self._liberer)              # même si setUp s'arrête sur skipTest (tearDown ne vient pas alors)
        g = self.g["texte"]
        self.arch = A.ouvrir(g, REF, A.Plan(contexte=512, type_kv="f32"))
        self.proj = self.projecteur(min_jetons=1)
        self.proj.brancher(self.arch)
        self.tok = Tokeniseur(g.meta)
        analyseur = outils_appel.analyseur(g.meta, self.tok)
        self.gen = GenerateurLumen(self.arch, "mini", 512, debut_reponse=analyseur.debut_reponse,
                                   journal=lambda *a: None)
        self.serveur = Serveur(self.gen, self.tok, Gabarit(g.meta), g.meta, analyseur, projecteur=self.proj)
        rendu = self.serveur.prompt({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": "y"}}]}]})
        if "<|image_pad|>" not in rendu:
            self.skipTest("gabarit de la miniature sans images (le vrai modèle n'est pas sur cette machine)")
        self.a, self.b = self.image(64, 96, graine=11), self.image(64, 96, graine=12)

    def _liberer(self):
        for nom in ("arch", "proj", "gen", "serveur"):
            self.__dict__.pop(nom, None)
        gc.collect()

    def repondre(self, messages) -> dict:
        evenements = list(self.serveur.completer({"messages": messages, "max_tokens": 2, "temperature": 0,
                                                  "chat_template_kwargs": {"enable_thinking": False}}))
        return evenements[-1]

    @staticmethod
    def question(img, texte="Que vois-tu ?"):
        return {"role": "user", "content": [{"type": "text", "text": texte},
                                            {"type": "image_url", "image_url": {"url": _data_url(img)}}]}

    def test_props_et_modeles(self):
        self.assertIs(self.serveur.props()["modalities"]["vision"], True)
        self.assertEqual(self.serveur.props()["lumen_vision"]["max_jetons"], self.proj.max_jetons)
        self.assertEqual(self.serveur.modeles()["data"][0]["architecture"]["input_modalities"], ["text", "image"])
        texte_seul = Serveur(self.gen, self.tok, Gabarit(self.g["texte"].meta), self.g["texte"].meta)
        self.assertIs(texte_seul.props()["modalities"]["vision"], False)
        self.assertEqual(texte_seul.modeles()["data"][0]["architecture"]["input_modalities"], ["text"])
        with self.assertRaises(ValueError) as e:
            texte_seul.completer({"messages": [self.question(self.a)]})
        self.assertIn("projecteur", str(e.exception))

    def test_images_dans_l_ordre(self):
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:A"}}, {"type": "text", "text": "t"},
            {"type": "image_url", "image_url": "data:B"}]}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "image", "image": "C"}]}, {"role": "user", "content": "texte"}]
        self.assertEqual(images_des_messages(messages), ["data:A", "data:B", "C"])
        with self.assertRaises(ValueError):
            images_des_messages([{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}])

    def test_reprise_seulement_avec_la_meme_image(self):
        tour1 = [self.question(self.a)]
        fin1 = self.repondre(tour1)
        n_image = self.proj.encoder(self.a).jetons
        self.assertEqual(fin1["reutilises"], 0)
        self.assertGreater(fin1["jetons_prompt"], n_image)                    # les jetons de l'image sont comptés
        suite = [{"role": "assistant", "content": "Un motif."}, {"role": "user", "content": "Et les couleurs ?"}]
        fin2 = self.repondre(tour1 + suite)
        self.assertGreater(fin2["reutilises"], n_image)                       # instantané repris : image comprise
        fin3 = self.repondre([self.question(self.b)] + suite)                 # autre image, mêmes jetons
        self.assertEqual(fin3["reutilises"], 0)
        self.assertEqual(fin3["jetons_prompt"], fin2["jetons_prompt"])
        fin4 = self.repondre(tour1 + suite)                                   # la 1re conversation reprend encore
        self.assertGreater(fin4["reutilises"], n_image)

    def test_images_deja_encodees_gardees(self):
        """Une image renvoyée au tour suivant (Lumen renvoie toute la conversation) n'est pas réencodée."""
        appels, vrai = [], self.proj.encoder
        self.proj.encoder = lambda p: appels.append(p.empreinte) or vrai(p)
        suite = [{"role": "assistant", "content": "Un motif."}, {"role": "user", "content": "Et les couleurs ?"}]
        self.repondre([self.question(self.a)])
        self.repondre([self.question(self.a)] + suite)
        self.repondre([self.question(self.b)] + suite + [self.question(self.a, "Et celle-ci ?")])
        self.assertEqual(len(appels), 2)                                       # a une fois, b une fois
        self.assertEqual(len(set(appels)), 2)

    def test_signature(self):
        im = V.ImageEncodee(np.zeros((6, 256), np.float32), (2, 3), 4, empreinte="abc")
        self.assertEqual(signature_images([im], 4), ())
        self.assertEqual(signature_images([im], 5), ((4, "abc", 6),))
        self.assertEqual(signature_images([], 100), ())

    def test_erreurs_400(self):
        port = _port_libre()
        http = servir(self.serveur, port=port)
        try:
            for corps, morceau in (
                    ({"messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]}]}, "format"),
                    ({"messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "https://exemple.fr/a.png"}}]}]}, "adresse web")):
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                             data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(req, timeout=30)
                with e.exception:
                    self.assertEqual(e.exception.code, 400)
                    self.assertIn(morceau, json.loads(e.exception.read())["error"]["message"])
                e.exception.close()
        finally:
            http.shutdown()
            http.server_close()


def _port_libre() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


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
class TestVraiModele(unittest.TestCase):
    def test_9b_lit_lumen_2026(self):
        """Le 9B et son projecteur, sur un backend rapide du processeur, avec le prompt rendu par Ollama dans R0 :
        168 jetons comme Ollama, et « LUMEN 2026 » exactement."""
        nom = backend_rapide()
        if nom is None:
            self.skipTest("aucun backend rapide sur le processeur : jamais un vrai modèle sur numpy")
        if not (VRAI_9B.exists() and VRAI_MMPROJ_9B.exists()):
            self.skipTest("9B ou son projecteur absent de cette machine")
        from lumen_moteur.tokeniseur import Tokeniseur

        ref = json.loads(sorted((MOTEUR / "mesures").glob("ollama-hf.co_mradermacher_Qwen3.8-9B-*.json"))[-1]
                         .read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(IMAGE_R0.read_bytes()).hexdigest(), ref["image"]["sha256"])
        F = calcul.charger(nom)
        g = ouvrir(VRAI_9B)
        arch = A.ouvrir(g, F, A.Plan(contexte=4096, type_kv="q8_0"))
        proj = V.ouvrir(VRAI_MMPROJ_9B, F)
        proj.brancher(arch)
        tok = Tokeniseur(g.meta)
        image = proj.encoder(IMAGE_R0)
        self.assertEqual((image.taille, image.jetons), ((288, 480), 135))
        texte = "<|vision_start|><|image_pad|><|vision_end|>".join(
            ref["prompts_rendus"]["image_lecture"].split("<__ollama_media_ecc4a0f43fa72f3123e4911a162feac7__>"))
        ids, images = V.deplier(tok.encoder_prompt(texte), [image], V.jetons_vision(g.meta)[1])
        self.assertEqual(len(ids), ref["image"]["lecture"]["jetons_prompt"])
        etat = arch.etat_neuf()
        logits, nos = arch.avancer(ids, etat, images), []
        fin = tok.ids["<|im_end|>"]
        for _ in range(16):
            choisi = int(np.argmax(np.asarray(logits)[-1]))
            if choisi == fin:
                break
            nos.append(choisi)
            logits = arch.avancer([choisi], etat)
        self.assertEqual(tok.decoder(nos).strip(), "LUMEN 2026")


if __name__ == "__main__":
    unittest.main()
