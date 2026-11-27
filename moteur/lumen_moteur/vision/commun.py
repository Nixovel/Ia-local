# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Outils communs des encodeurs d'images (lots V1 à V3 de docs/multiplateforme.md) : lire une image et la redimensionner,
en NumPy, sans backend de calcul.

  ErreurImage                    image illisible, trop grande, format non pris en charge (message en français : le
                                 serveur le renvoie tel quel en erreur 400)
  octets_image(source)           data URL « data:image/…;base64,… » (champ image_url d'OpenAI), base64 nu (champ
                                 images d'Ollama), octets, ou pathlib.Path → octets du fichier image
  format_image(octets)           "png", "jpeg", "webp", "gif", "bmp" ou "inconnu", d'après la signature
  decoder_image(source)          → (H, W, 3) uint8, en RGB ; la transparence est posée sur un fond blanc
  decoder_png(octets, alpha)     notre décodeur PNG : profondeurs 1, 2, 4, 8 et 16 bits ; gris, gris + alpha, RGB,
                                 RGBA, palette (avec tRNS) ; entrelacement Adam7 ; CRC vérifiés
  sur_fond_blanc(rgba)           (H, W, 4) → (H, W, 3) uint8 (comme convert_to_rgb de transformers)
  taille_alignee(h, w, facteur, min_pixels, max_pixels)  taille multiple de `facteur`, proportions gardées
                                 (« smart_resize » de Qwen2-VL : arrondi, puis bornes de pixels)
  redimensionner(img, h, w, filtre="bicubique")          rééchantillonnage séparable avec anticrénelage
  normaliser(img, moyenne, ecart)                        (img / 255 − moyenne) / écart, en float32

Formats : le PNG se lit toujours (zlib et NumPy seulement). JPEG, WebP, GIF et BMP passent par Pillow s'il est
installé ; sinon, sur macOS, par l'outil du système `sips` (ImageIO), qui les convertit en PNG ; sinon une ErreurImage
qui le dit. Lumen envoie du PNG, du JPEG ou du WebP (src/lib/files.ts, normalizeImage : côté long ≤ 2 048 px).

Redimensionnement : celui de Pillow (Image.resize, BICUBIC, a = −0,5, que prend le processeur d'images de transformers
pour Qwen2-VL et ses suites) : passe horizontale puis verticale, noyau élargi d'un facteur `entrée / sortie` quand on
réduit (anticrénelage), coefficients normalisés, arrondi en uint8 après chaque passe.

Sécurité : une chaîne n'est JAMAIS prise pour un chemin de fichier (une requête HTTP ne doit pas pouvoir lire le
disque) ; seul un pathlib.Path l'est, pour les outils et les tests. Les adresses http(s) sont refusées : le moteur ne
télécharge rien. Taille bornée avant et après décompression (bombes de décompression).
"""
from __future__ import annotations

import base64
import binascii
import io
import math
import os
import platform
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

import numpy as np

MAX_OCTETS = 64 * 2**20            # fichier image reçu (après décodage du base64)
MAX_PIXELS = 40_000_000            # image décodée (40 Mpx : bien au-delà des 2 048 × 2 048 de Lumen)
SIGNATURE_PNG = b"\x89PNG\r\n\x1a\n"


class ErreurImage(ValueError):
    """Image illisible ou refusée ; le message, en français, se montre tel quel."""


# ---------------------------------------------------------------------------------------------------------------
# Entrée : data URL, base64, octets

def octets_image(source) -> bytes:
    """Les octets du fichier image désigné par `source` (voir l'en-tête : data URL, base64 nu, octets, Path)."""
    if isinstance(source, Path):
        taille = source.stat().st_size
        if taille > MAX_OCTETS:
            raise ErreurImage(f"image de {taille / 2**20:.0f} Mio : au plus {MAX_OCTETS // 2**20} Mio")
        return source.read_bytes()
    if isinstance(source, (bytes, bytearray, memoryview)):
        octets = bytes(source)
    elif isinstance(source, str):
        texte = source.strip()
        if texte[:8].lower().startswith(("http://", "https://")):
            raise ErreurImage("image donnée par une adresse web : le moteur ne télécharge rien, envoyer une data URL "
                              "« data:image/png;base64,… »")
        if texte[:5].lower() == "data:":
            entete, virgule, donnees = texte.partition(",")
            if not virgule:
                raise ErreurImage("data URL sans virgule : « data:image/png;base64,… » attendu")
            if ";base64" not in entete.lower():
                raise ErreurImage(f"data URL « {entete[:40]} » : seul l'encodage base64 est pris en charge")
            texte = donnees
        octets = _base64(texte)
    else:
        raise ErreurImage(f"image de type {type(source).__name__} : data URL, base64, octets ou chemin attendu")
    if not octets:
        raise ErreurImage("image vide")
    if len(octets) > MAX_OCTETS:
        raise ErreurImage(f"image de {len(octets) / 2**20:.0f} Mio : au plus {MAX_OCTETS // 2**20} Mio")
    return octets


def _base64(texte: str) -> bytes:
    propre = "".join(texte.split())
    if len(propre) > MAX_OCTETS * 4 // 3 + 4:
        raise ErreurImage(f"image de plus de {MAX_OCTETS // 2**20} Mio")
    propre += "=" * (-len(propre) % 4)
    autres = b"-_" if ("-" in propre or "_" in propre) else None      # variante « URL » du base64
    try:
        return base64.b64decode(propre, altchars=autres, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ErreurImage("image : base64 illisible") from e


def format_image(octets: bytes) -> str:
    if octets.startswith(SIGNATURE_PNG):
        return "png"
    if octets[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if octets[:4] == b"RIFF" and octets[8:12] == b"WEBP":
        return "webp"
    if octets[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if octets[:2] == b"BM":
        return "bmp"
    return "inconnu"


def decoder_image(source) -> np.ndarray:
    """L'image `source` (voir octets_image) en RGB : (H, W, 3) uint8, la transparence posée sur un fond blanc."""
    octets = octets_image(source)
    fmt = format_image(octets)
    if fmt == "png":
        rgba = decoder_png(octets, alpha=True)
    elif fmt == "inconnu":
        raise ErreurImage("format d'image inconnu (PNG, JPEG, WebP attendus)")
    else:
        rgba = _par_pillow(octets)
        if rgba is None:
            rgba = _par_sips(octets, fmt)
        if rgba is None:
            raise ErreurImage(f"image {fmt.upper()} : il faut Pillow pour la lire (pip install pillow dans "
                              f"moteur/.venv) ; le PNG, lui, se lit toujours")
    _verifier_taille(rgba.shape[1], rgba.shape[0])
    return sur_fond_blanc(rgba) if rgba.shape[2] == 4 else np.ascontiguousarray(rgba[:, :, :3])


def _verifier_taille(largeur: int, hauteur: int) -> None:
    if largeur <= 0 or hauteur <= 0:
        raise ErreurImage(f"image de {largeur} × {hauteur} pixels")
    if largeur * hauteur > MAX_PIXELS:
        raise ErreurImage(f"image de {largeur} × {hauteur} pixels : au plus {MAX_PIXELS // 1_000_000} millions")


def _par_pillow(octets: bytes) -> np.ndarray | None:
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(octets)) as im:
            _verifier_taille(*im.size)
            im = ImageOps.exif_transpose(im)              # photos : orientation de l'appareil
            im = im.convert("RGBA" if ("A" in im.getbands() or "transparency" in im.info) else "RGB")
            return np.asarray(im, dtype=np.uint8).copy()
    except ErreurImage:
        raise
    except Exception as e:                                # Pillow lève des erreurs de types variés
        raise ErreurImage(f"image illisible ({e})") from e


def _par_sips(octets: bytes, fmt: str) -> np.ndarray | None:
    """macOS sans Pillow : `sips` (outil du système, ImageIO) convertit en PNG, que lit decoder_png."""
    if platform.system() != "Darwin":
        return None
    sips = shutil.which("sips") or "/usr/bin/sips"
    if not os.path.exists(sips):
        return None
    with tempfile.TemporaryDirectory(prefix="lumen-image-") as dossier:
        entree, sortie = Path(dossier) / f"entree.{fmt}", Path(dossier) / "sortie.png"
        entree.write_bytes(octets)
        try:
            r = subprocess.run([sips, "-s", "format", "png", str(entree), "--out", str(sortie)],
                               capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ErreurImage(f"image {fmt.upper()} : sips n'a pas pu la convertir ({e})") from e
        if r.returncode != 0 or not sortie.exists():
            raise ErreurImage(f"image {fmt.upper()} illisible (sips : {r.stderr.decode(errors='replace')[:200]})")
        return decoder_png(sortie.read_bytes(), alpha=True)


# ---------------------------------------------------------------------------------------------------------------
# PNG

_PROFONDEURS = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
_CANAUX = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


def decoder_png(octets: bytes, alpha: bool = True) -> np.ndarray:
    """PNG → (H, W, 4) uint8 RGBA si alpha, sinon (H, W, 3) RGB (transparence ignorée). Les échantillons de 16 bits
    gardent leur octet de poids fort (comme Pillow) ; ceux de 1, 2 ou 4 bits en gris sont étendus à 0 … 255."""
    if not octets.startswith(SIGNATURE_PNG):
        raise ErreurImage("PNG : signature absente")
    i, entete, palette, trns, idat = len(SIGNATURE_PNG), None, None, None, []
    while i + 12 <= len(octets):
        n, genre = struct.unpack(">I4s", octets[i : i + 8])
        if i + 12 + n > len(octets):
            raise ErreurImage("PNG tronqué")
        donnees = octets[i + 8 : i + 8 + n]
        if zlib.crc32(genre + donnees) & 0xFFFFFFFF != struct.unpack(">I", octets[i + 8 + n : i + 12 + n])[0]:
            raise ErreurImage(f"PNG abîmé (somme de contrôle du bloc {genre.decode(errors='replace')})")
        i += 12 + n
        if genre == b"IHDR":
            if n != 13:
                raise ErreurImage("PNG : en-tête IHDR invalide")
            entete = struct.unpack(">IIBBBBB", donnees)
        elif genre == b"PLTE":
            palette = np.frombuffer(donnees, np.uint8).reshape(-1, 3)
        elif genre == b"tRNS":
            trns = donnees
        elif genre == b"IDAT":
            idat.append(donnees)
        elif genre == b"IEND":
            break
        elif not genre[0] & 0x20:                         # bloc critique inconnu (bit de casse de la 1re lettre)
            raise ErreurImage(f"PNG : bloc critique inconnu {genre.decode(errors='replace')}")
    if entete is None or not idat:
        raise ErreurImage("PNG incomplet (IHDR ou IDAT absent)")
    largeur, hauteur, profondeur, couleur, compression, filtre, entrelace = entete
    if couleur not in _PROFONDEURS or profondeur not in _PROFONDEURS[couleur] or compression or filtre \
            or entrelace not in (0, 1):
        raise ErreurImage(f"PNG non pris en charge (couleur {couleur}, profondeur {profondeur}, "
                          f"entrelacement {entrelace})")
    _verifier_taille(largeur, hauteur)
    if couleur == 3 and palette is None:
        raise ErreurImage("PNG à palette sans bloc PLTE")
    canaux = _CANAUX[couleur]
    bpp = max(1, canaux * profondeur // 8)                # octets par « unité » de filtre

    def octets_ligne(w: int) -> int:
        return (w * canaux * profondeur + 7) // 8

    passes = [(0, 0, 1, 1, largeur, hauteur)] if not entrelace else [
        (x0, y0, dx, dy, (largeur - x0 + dx - 1) // dx, (hauteur - y0 + dy - 1) // dy) for x0, y0, dx, dy in _ADAM7]
    attendu = sum(h * (1 + octets_ligne(w)) for *_, w, h in passes if w and h)
    flux = zlib.decompressobj()
    try:
        brut = flux.decompress(b"".join(idat), attendu)
    except zlib.error as e:
        raise ErreurImage(f"PNG : données compressées illisibles ({e})") from e
    if len(brut) < attendu:
        raise ErreurImage("PNG tronqué (données d'image incomplètes)")
    brut = np.frombuffer(brut, np.uint8)

    echantillons = np.zeros((hauteur, largeur, canaux), np.uint16 if profondeur == 16 else np.uint8)
    debut = 0
    for x0, y0, dx, dy, w, h in passes:
        if not (w and h):
            continue
        ol = octets_ligne(w)
        bloc = brut[debut : debut + h * (1 + ol)].reshape(h, 1 + ol)
        debut += h * (1 + ol)
        lignes = defiltrer(bloc, bpp)
        echantillons[y0::dy, x0::dx] = _deballer(lignes, w, canaux, profondeur)
    return _vers_rgba(echantillons, couleur, profondeur, palette, trns, alpha)


def defiltrer(bloc: np.ndarray, bpp: int) -> np.ndarray:
    """
    Annule les filtres PNG : bloc (h, 1 + n) uint8, l'octet de filtre en tête de chaque ligne → (h, n) uint8.
    Filtres 0 (aucun), 1 (gauche), 2 (haut), 3 (moyenne), 4 (Paeth), par unités de bpp octets. Sans « moyenne » ni
    Paeth, ligne par ligne ; sinon en front d'onde : toutes les unités (y, x) de même x + y à la fois (chacune ne
    dépend que de sa gauche, de son haut et du coin haut-gauche, calculés à l'étape d'avant).
    """
    h, n = bloc.shape[0], bloc.shape[1] - 1
    filtres = bloc[:, 0].astype(np.int16)
    donnees = bloc[:, 1:]
    if filtres.size and int(filtres.max()) > 4:
        raise ErreurImage(f"PNG : type de filtre {int(filtres.max())} inconnu")
    if not filtres.any():
        return donnees.copy()
    u = n // bpp
    if not np.isin(filtres, (3, 4)).any():                 # aucun, gauche, haut : ligne par ligne
        sortie = np.empty((h, n), np.uint8)
        prec = np.zeros(n, np.uint8)
        for y in range(h):
            ligne = donnees[y]
            if filtres[y] == 1:
                ligne = np.cumsum(ligne.reshape(u, bpp), axis=0, dtype=np.uint8).reshape(n)
            elif filtres[y] == 2:
                ligne = ligne + prec                     # addition modulo 256 (uint8)
            sortie[y] = ligne
            prec = sortie[y]
        return sortie
    # Front d'onde : out_p (h + 1, u + 1, bpp) avec une ligne et une colonne de zéros devant
    largeur = u + 1
    plat = np.zeros(((h + 1) * largeur, bpp), np.int16)
    src = donnees.reshape(h * u, bpp).astype(np.int16)
    for k in range(u + h - 1):
        y0, y1 = max(0, k - u + 1), min(h - 1, k)
        ys = np.arange(y0, y1 + 1)
        xs = k - ys
        ici = (ys + 1) * largeur + xs + 1
        a, b, c = plat[ici - 1], plat[ici - largeur], plat[ici - largeur - 1]
        f = filtres[ys][:, None]
        pa, pb, pc = np.abs(b - c), np.abs(a - c), np.abs(a + b - 2 * c)
        paeth = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
        pred = np.where(f == 1, a, np.where(f == 2, b, np.where(f == 3, (a + b) >> 1, np.where(f == 4, paeth, 0))))
        plat[ici] = (src[ys * u + xs] + pred) & 0xFF
    return plat.reshape(h + 1, largeur, bpp)[1:, 1:].reshape(h, n).astype(np.uint8)


def _deballer(lignes: np.ndarray, w: int, canaux: int, profondeur: int) -> np.ndarray:
    """Lignes défiltrées (h, octets) → échantillons (h, w, canaux), uint8 (uint16 pour 16 bits)."""
    h = lignes.shape[0]
    if profondeur == 8:
        return lignes[:, : w * canaux].reshape(h, w, canaux)
    if profondeur == 16:
        paires = lignes[:, : 2 * w * canaux].reshape(h, w * canaux, 2).astype(np.uint16)
        return ((paires[:, :, 0] << 8) | paires[:, :, 1]).reshape(h, w, canaux)
    bits = np.unpackbits(lignes, axis=1)[:, : w * canaux * profondeur].reshape(h, w * canaux, profondeur)
    valeurs = (bits.astype(np.uint8) << np.arange(profondeur - 1, -1, -1, dtype=np.uint8)).sum(axis=2, dtype=np.uint8)
    return valeurs.reshape(h, w, canaux)


def _vers_rgba(e: np.ndarray, couleur: int, profondeur: int, palette, trns, alpha: bool) -> np.ndarray:
    h, w = e.shape[:2]
    a = None
    if couleur == 3:
        idx = e[:, :, 0].astype(np.int64)
        if idx.size and int(idx.max()) >= len(palette):
            raise ErreurImage("PNG : indice hors de la palette")
        rgb = palette[idx]
        if trns is not None and alpha:
            alphas = np.full(len(palette), 255, np.uint8)
            t = np.frombuffer(trns, np.uint8)[: len(palette)]
            alphas[: len(t)] = t
            a = alphas[idx]
    else:
        def huit_bits(v):
            if profondeur == 16:
                return (v >> 8).astype(np.uint8)
            if profondeur < 8:
                return (v.astype(np.uint16) * 255 // (2**profondeur - 1)).astype(np.uint8)
            return v.astype(np.uint8)

        if couleur in (0, 4):
            rgb = np.repeat(huit_bits(e[:, :, :1]), 3, axis=2)
        else:
            rgb = huit_bits(e[:, :, :3])
        if couleur in (4, 6):
            a = huit_bits(e[:, :, -1])
        elif trns is not None and alpha:                  # une couleur transparente
            n = 1 if couleur == 0 else 3
            if len(trns) >= 2 * n:
                cle = np.array(struct.unpack(f">{n}H", trns[: 2 * n]), dtype=np.uint16)
                a = np.where((e[:, :, :n].astype(np.uint16) == cle).all(axis=2), 0, 255).astype(np.uint8)
    if not alpha:
        return np.ascontiguousarray(rgb)
    if a is None:
        a = np.full((h, w), 255, np.uint8)
    return np.concatenate([rgb, a[:, :, None]], axis=2)


def sur_fond_blanc(rgba: np.ndarray) -> np.ndarray:
    """(H, W, 4) uint8 → (H, W, 3) uint8 : chaque pixel posé sur du blanc selon son alpha (arrondi)."""
    rgb, a = rgba[:, :, :3].astype(np.uint32), rgba[:, :, 3:4].astype(np.uint32)
    if bool((a == 255).all()):
        return np.ascontiguousarray(rgba[:, :, :3])
    return ((rgb * a + 255 * (255 - a) + 127) // 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------
# Tailles et redimensionnement

def taille_alignee(hauteur: int, largeur: int, facteur: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """(h, w) multiples de `facteur`, proches de (hauteur, largeur), aux proportions gardées, avec
    min_pixels ≤ h·w ≤ max_pixels (« smart_resize » de Qwen2-VL : arrondi au multiple le plus proche ; au-delà des
    bornes, mise à l'échelle par √(rapport des surfaces), vers le bas pour le maximum, vers le haut pour le minimum)."""
    if hauteur <= 0 or largeur <= 0:
        raise ErreurImage(f"image de {largeur} × {hauteur} pixels")
    if max(hauteur, largeur) / min(hauteur, largeur) > 200:
        raise ErreurImage(f"image de {largeur} × {hauteur} pixels : proportions au-delà de 200 pour 1")
    h = max(facteur, round(hauteur / facteur) * facteur)
    w = max(facteur, round(largeur / facteur) * facteur)
    if h * w > max_pixels:
        beta = math.sqrt(hauteur * largeur / max_pixels)
        h = max(facteur, math.floor(hauteur / beta / facteur) * facteur)
        w = max(facteur, math.floor(largeur / beta / facteur) * facteur)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (hauteur * largeur))
        h = math.ceil(hauteur * beta / facteur) * facteur
        w = math.ceil(largeur * beta / facteur) * facteur
    return int(h), int(w)


def _bicubique(x: np.ndarray) -> np.ndarray:
    a = -0.5
    x = np.abs(x)
    return np.where(x < 1.0, ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0,
                    np.where(x < 2.0, (((x - 5.0) * x + 8.0) * x - 4.0) * a, 0.0))


def _triangle(x: np.ndarray) -> np.ndarray:
    return np.maximum(1.0 - np.abs(x), 0.0)


FILTRES = {"bicubique": (2.0, _bicubique), "bilineaire": (1.0, _triangle)}


def coefficients(entree: int, sortie: int, filtre: str = "bicubique") -> tuple[np.ndarray, np.ndarray]:
    """Pour chaque pixel de sortie, les indices (sortie, k) des pixels d'entrée lus et leurs poids (somme 1), comme
    Pillow : centre (i + ½)·entrée/sortie, noyau élargi du facteur de réduction, bord coupé puis poids renormalisés."""
    if filtre not in FILTRES:
        raise ValueError(f"filtre « {filtre} » inconnu ({', '.join(FILTRES)})")
    appui, f = FILTRES[filtre]
    echelle = entree / sortie
    etirement = max(echelle, 1.0)
    appui *= etirement
    centres = (np.arange(sortie, dtype=np.float64) + 0.5) * echelle
    debut = np.maximum((centres - appui + 0.5).astype(np.int64), 0)            # troncature vers zéro, comme en C
    fin = np.minimum((centres + appui + 0.5).astype(np.int64), entree)
    k = int(math.ceil(appui)) * 2 + 1
    j = debut[:, None] + np.arange(k)[None, :]
    w = np.where(j < fin[:, None], f((j - centres[:, None] + 0.5) / etirement), 0.0)
    total = np.zeros((sortie, 1))
    for t in range(k):                                  # somme dans l'ordre des pixels (résultat reproductible)
        total += w[:, t : t + 1]
    w = np.divide(w, total, out=np.zeros_like(w), where=total != 0)
    return np.minimum(j, entree - 1), w


def _passe(img: np.ndarray, axe: int, sortie: int, filtre: str) -> np.ndarray:
    j, w = coefficients(img.shape[axe], sortie, filtre)
    src = np.moveaxis(img, axe, 0).astype(np.float64)
    acc = np.zeros((sortie,) + src.shape[1:])
    forme = (sortie,) + (1,) * (src.ndim - 1)
    for t in range(j.shape[1]):
        acc += w[:, t].reshape(forme) * src[j[:, t]]
    return np.moveaxis(np.clip(np.floor(acc + 0.5), 0, 255).astype(np.uint8), 0, axe)


def redimensionner(img: np.ndarray, hauteur: int, largeur: int, filtre: str = "bicubique") -> np.ndarray:
    """(H, W, C) uint8 → (hauteur, largeur, C) uint8 : passe horizontale puis verticale (chacune sautée si la taille
    ne change pas sur son axe), arrondi en uint8 après chaque passe, comme Image.resize de Pillow."""
    if hauteur <= 0 or largeur <= 0:
        raise ValueError(f"redimensionner : taille {largeur} × {hauteur}")
    sortie = np.asarray(img, np.uint8)
    if sortie.shape[1] != largeur:
        sortie = _passe(sortie, 1, largeur, filtre)
    if sortie.shape[0] != hauteur:
        sortie = _passe(sortie, 0, hauteur, filtre)
    return np.ascontiguousarray(sortie)


def normaliser(img: np.ndarray, moyenne, ecart) -> np.ndarray:
    """(H, W, C) uint8 → float32 : (img / 255 − moyenne) / écart, par canal."""
    m = np.asarray(moyenne, np.float32).reshape(1, 1, -1)
    e = np.asarray(ecart, np.float32).reshape(1, 1, -1)
    return ((img.astype(np.float32) / np.float32(255.0)) - m) / e


__all__ = ["ErreurImage", "FILTRES", "MAX_OCTETS", "MAX_PIXELS", "coefficients", "decoder_image", "decoder_png",
           "defiltrer", "format_image", "normaliser", "octets_image", "redimensionner", "sur_fond_blanc",
           "taille_alignee"]
