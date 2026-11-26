# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Décodage des formats de poids du GGUF (spécification : docs/formats.md), en NumPy vectorisé, et passage vers MLX.

  decoder(type, octets)        -> np.float32 à plat (référence exacte, bit à bit identique à ggml)
  matrice(modele, nom, dtype)  -> mx.array de forme (ne1, ne0) : les lignes sont les sorties (y = W @ x)
  q2_0_affine(octets, lignes, colonnes)
                               -> (codes uint32, échelles, biais) au format « affine 2 bits, groupe 64 » de MLX :
                                  sans aucune perte (code c, échelle d : poids = d·c − d = (c − 1)·d)

Chaque formule suit l'ordre des opérations de ggml (produits en float32 dans le même ordre) pour être identique au bit
près ; les tests le vérifient contre le décodeur de Strata.
"""
from __future__ import annotations

import numpy as np

from .gguf import Gguf

f32 = np.float32
# Table des formats IQ4_NL et IQ4_XS (valeurs non linéaires indexées par 4 bits)
K_IQ4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], f32)


def _h(b: np.ndarray) -> np.ndarray:
    """2 octets little-endian → float16 IEEE → float32, pour chaque bloc : (n, 2) uint8 → (n, 1)."""
    return np.ascontiguousarray(b).view("<f2").astype(f32)


def _blocs(octets, taille: int) -> np.ndarray:
    a = np.frombuffer(octets, dtype=np.uint8) if not isinstance(octets, np.ndarray) else octets
    return a.reshape(-1, taille)


# ---------- formats simples

def _f32(o):
    return np.frombuffer(o, dtype="<f4").astype(f32, copy=True)


def _f16(o):
    return np.frombuffer(o, dtype="<f2").astype(f32)


def _bf16(o):
    return (np.frombuffer(o, dtype="<u2").astype(np.uint32) << 16).view(f32)


def _q8_0(o):                    # 32 poids : d fp16, 32 × int8 ; w = q·d
    b = _blocs(o, 34)
    return (b[:, 2:].view(np.int8).astype(f32) * _h(b[:, 0:2])).reshape(-1)


def _q2_0(o):                    # 64 poids : d fp16, 16 octets de codes 2 bits ; w = (c − 1)·d
    b = _blocs(o, 18)
    qs = b[:, 2:18]
    codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=-1).reshape(-1, 64)   # poids j = octet j//4, bits 2·(j%4)
    return ((codes.astype(f32) - f32(1)) * _h(b[:, 0:2])).reshape(-1)


def _iq4_nl(o):                  # 32 poids : d fp16, 16 octets de quartets ; w = d·K[q]
    b = _blocs(o, 18)
    qs = b[:, 2:18]
    q = np.concatenate([qs & 0xF, qs >> 4], axis=1)
    return (_h(b[:, 0:2]) * K_IQ4[q]).reshape(-1)


def _iq4_xs(o):                  # 256 poids : d fp16, scales_h u16, scales_l 4 o, 128 o de quartets
    b = _blocs(o, 136)
    d = _h(b[:, 0:2])
    sh = np.ascontiguousarray(b[:, 2:4]).view("<u2").astype(np.int32)                  # (n, 1)
    sl = b[:, 4:8].astype(np.int32)
    qs = b[:, 8:136].reshape(-1, 8, 16)
    ib = np.arange(8)
    ls = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)    # (n, 8)
    dl = d * (ls - 32).astype(f32)                                                     # (n, 8)
    q = np.concatenate([qs & 0xF, qs >> 4], axis=2)                                    # (n, 8, 32)
    return (dl[:, :, None] * K_IQ4[q]).reshape(-1)


# ---------- K-quants (super-blocs de 256)

def _echelles_k4(sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """12 octets → 8 paires (échelle 6 bits, minimum 6 bits) des Q4_K / Q5_K. sc : (n, 12) → (n, 8), (n, 8)."""
    q = sc.astype(np.int32)
    s = np.empty((q.shape[0], 8), np.int32)
    m = np.empty_like(s)
    s[:, :4], m[:, :4] = q[:, 0:4] & 63, q[:, 4:8] & 63
    s[:, 4:] = (q[:, 8:12] & 0xF) | ((q[:, 0:4] >> 6) << 4)
    m[:, 4:] = (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)
    return s, m


def _q4_k(o):                    # 256 poids : d, dmin fp16, 12 o d'échelles, 128 o de quartets
    b = _blocs(o, 144)
    d, dmin = _h(b[:, 0:2]), _h(b[:, 2:4])
    s, m = _echelles_k4(b[:, 4:16])
    q = b[:, 16:144].reshape(-1, 4, 32)
    sortie = np.empty((b.shape[0], 4, 2, 32), f32)
    for jj in range(4):
        d1, m1 = d * s[:, 2 * jj : 2 * jj + 1].astype(f32), dmin * m[:, 2 * jj : 2 * jj + 1].astype(f32)
        d2, m2 = d * s[:, 2 * jj + 1 : 2 * jj + 2].astype(f32), dmin * m[:, 2 * jj + 1 : 2 * jj + 2].astype(f32)
        sortie[:, jj, 0] = d1 * (q[:, jj] & 0xF).astype(f32) - m1
        sortie[:, jj, 1] = d2 * (q[:, jj] >> 4).astype(f32) - m2
    return sortie.reshape(-1)


def _q5_k(o):                    # 256 poids : d, dmin, 12 o d'échelles, 32 o de 5e bits, 128 o de quartets
    b = _blocs(o, 176)
    d, dmin = _h(b[:, 0:2]), _h(b[:, 2:4])
    s, m = _echelles_k4(b[:, 4:16])
    qh, ql = b[:, 16:48], b[:, 48:176].reshape(-1, 4, 32)
    sortie = np.empty((b.shape[0], 4, 2, 32), f32)
    for jj in range(4):
        u1, u2 = 1 << (2 * jj), 2 << (2 * jj)
        d1, m1 = d * s[:, 2 * jj : 2 * jj + 1].astype(f32), dmin * m[:, 2 * jj : 2 * jj + 1].astype(f32)
        d2, m2 = d * s[:, 2 * jj + 1 : 2 * jj + 2].astype(f32), dmin * m[:, 2 * jj + 1 : 2 * jj + 2].astype(f32)
        bas = (ql[:, jj] & 0xF).astype(np.int32) + np.where(qh & u1, 16, 0)
        haut = (ql[:, jj] >> 4).astype(np.int32) + np.where(qh & u2, 16, 0)
        sortie[:, jj, 0] = d1 * bas.astype(f32) - m1
        sortie[:, jj, 1] = d2 * haut.astype(f32) - m2
    return sortie.reshape(-1)


def _q6_k(o):                    # 256 poids : 128 o (4 bits bas), 64 o (2 bits hauts), 16 échelles int8, d fp16
    b = _blocs(o, 210)
    ql, qh = b[:, 0:128].astype(np.int32), b[:, 128:192].astype(np.int32)
    sc = b[:, 192:208].view(np.int8).astype(f32)
    d = _h(b[:, 208:210])
    sortie = np.empty((b.shape[0], 256), f32)
    moitie = np.arange(32) // 16                                        # l // 16
    for n in range(2):
        L, H, S = ql[:, 64 * n : 64 * n + 64], qh[:, 32 * n : 32 * n + 32], sc[:, 8 * n : 8 * n + 8]
        q1 = ((L[:, :32] & 0xF) | (((H >> 0) & 3) << 4)) - 32
        q2 = ((L[:, 32:] & 0xF) | (((H >> 2) & 3) << 4)) - 32
        q3 = ((L[:, :32] >> 4) | (((H >> 4) & 3) << 4)) - 32
        q4 = ((L[:, 32:] >> 4) | (((H >> 6) & 3) << 4)) - 32
        for k, q in enumerate((q1, q2, q3, q4)):
            sortie[:, 128 * n + 32 * k : 128 * n + 32 * k + 32] = d * S[:, moitie + 2 * k] * q.astype(f32)
    return sortie.reshape(-1)


def _q3_k(o):                    # 256 poids : 32 o (masque haut), 64 o (2 bits), 12 o d'échelles 6 bits, d fp16
    b = _blocs(o, 110)
    hm, qs = b[:, 0:32], b[:, 32:96]
    d = _h(b[:, 108:110])
    aux = np.ascontiguousarray(b[:, 96:108]).view("<u4").astype(np.uint32)            # (n, 3)
    a0, a1, t = aux[:, 0], aux[:, 1], aux[:, 2]
    k1, k2 = np.uint32(0x03030303), np.uint32(0x0F0F0F0F)
    mots = np.stack([
        (a0 & k2) | (((t >> 0) & k1) << 4),
        (a1 & k2) | (((t >> 2) & k1) << 4),
        ((a0 >> 4) & k2) | (((t >> 4) & k1) << 4),
        ((a1 >> 4) & k2) | (((t >> 6) & k1) << 4),
    ], axis=1).astype("<u4")
    echelles = mots.view(np.int8).reshape(-1, 16).astype(np.int32)                    # (n, 16)
    sortie = np.empty((b.shape[0], 256), f32)
    seizieme = np.arange(32) // 16                                                     # moitié (0 ou 16)
    for moitie in range(2):
        q_oct = qs[:, 32 * moitie : 32 * moitie + 32]
        for j in range(4):
            q = ((q_oct >> (2 * j)) & 3).astype(np.int32)
            h = np.where(hm & (1 << (4 * moitie + j)), 0, 4)
            dl = d * (echelles[:, moitie * 8 + j * 2 + seizieme] - 32).astype(f32)
            sortie[:, 128 * moitie + 32 * j : 128 * moitie + 32 * j + 32] = dl * (q - h).astype(f32)
    return sortie.reshape(-1)


# ---------- formats « legacy » à blocs de 32 (Q4_0, Q4_1, Q5_0, Q5_1, Q8_1) et Q2_K
# Ordre des poids d'un bloc de 32 : les quartets bas des 16 octets donnent les poids 0 à 15, les quartets hauts les
# poids 16 à 31. Le 5e bit (Q5_0, Q5_1) du poids j est le bit j du mot de 32 bits qh (petit-boutiste).

def _quartets(qs: np.ndarray) -> np.ndarray:
    """(n, 16) octets → (n, 32) codes 0 à 15 : quartets bas puis quartets hauts."""
    return np.concatenate([qs & 0xF, qs >> 4], axis=1)


def _cinquiemes(qh: np.ndarray) -> np.ndarray:
    """(n, 4) octets de qh → (n, 32) valeurs 0 ou 16 (5e bit du poids j = bit j de qh)."""
    return np.unpackbits(np.ascontiguousarray(qh), axis=1, bitorder="little") << 4


def _q4_0(o):                    # 32 poids : d fp16, 16 octets ; w = (q − 8)·d
    b = _blocs(o, 18)
    q = _quartets(b[:, 2:18]).astype(np.int8) - np.int8(8)
    return (q.astype(f32) * _h(b[:, 0:2])).reshape(-1)


def _q4_1(o):                    # 32 poids : d, m fp16, 16 octets ; w = q·d + m
    b = _blocs(o, 20)
    q = _quartets(b[:, 4:20]).astype(f32)
    return (q * _h(b[:, 0:2]) + _h(b[:, 2:4])).reshape(-1)


def _q5_0(o):                    # 32 poids : d fp16, qh (4 o), 16 octets ; w = (q − 16)·d
    b = _blocs(o, 22)
    q = (_quartets(b[:, 6:22]) | _cinquiemes(b[:, 2:6])).astype(np.int8) - np.int8(16)
    return (q.astype(f32) * _h(b[:, 0:2])).reshape(-1)


def _q5_1(o):                    # 32 poids : d, m fp16, qh (4 o), 16 octets ; w = q·d + m
    b = _blocs(o, 24)
    q = (_quartets(b[:, 8:24]) | _cinquiemes(b[:, 4:8])).astype(f32)
    return (q * _h(b[:, 0:2]) + _h(b[:, 2:4])).reshape(-1)


def _q8_1(o):                    # 32 poids : d, s fp16 (s sert aux produits de ggml, pas au décodage), 32 × int8
    b = _blocs(o, 36)
    return (b[:, 4:].view(np.int8).astype(f32) * _h(b[:, 0:2])).reshape(-1)


def _q2_k(o):
    """Q2_K : 256 poids = scales[16] | qs[64] | d fp16 | dmin fp16 (84 octets). 16 sous-blocs de 16 poids
    consécutifs ; sous-bloc s = 8n + 2j + h (moitié n, passe j, h) : poids 128n + 32j + 16h + l, code
    (qs[32n + 16h + l] >> 2j) & 3, échelle d·(scales[s] & 15), minimum dmin·(scales[s] >> 4) ; w = dl·q − ml."""
    b = _blocs(o, 84)
    sc = b[:, 0:16]
    qs = b[:, 16:80].reshape(-1, 2, 1, 2, 16)                          # (n, moitié, ·, h, l)
    d, dmin = _h(b[:, 80:82]), _h(b[:, 82:84])
    dl = d * (sc & 0xF).astype(f32)                                    # (n, 16), sous-bloc s = 8n + 2j + h
    ml = dmin * (sc >> 4).astype(f32)
    q = np.concatenate([(qs >> (2 * j)) & 3 for j in range(4)], axis=2)    # (n, moitié, j, h, l)
    q = q.reshape(-1, 16, 16).astype(f32)                              # (n, s, l)
    return (dl[:, :, None] * q - ml[:, :, None]).reshape(-1)


DECODEURS = {
    "F32": _f32, "F16": _f16, "BF16": _bf16, "Q8_0": _q8_0, "Q2_0": _q2_0, "IQ4_NL": _iq4_nl, "IQ4_XS": _iq4_xs,
    "Q3_K": _q3_k, "Q4_K": _q4_k, "Q5_K": _q5_k, "Q6_K": _q6_k,
    "Q4_0": _q4_0, "Q4_1": _q4_1, "Q5_0": _q5_0, "Q5_1": _q5_1, "Q8_1": _q8_1, "Q2_K": _q2_k,
}


def decoder(nom_type: str, octets) -> np.ndarray:
    """Octets d'un tenseur (ou d'une partie entière de blocs) → valeurs float32 à plat."""
    if nom_type not in DECODEURS:
        raise ValueError(f"format {nom_type} non pris en charge")
    return DECODEURS[nom_type](octets)


# ---------- vers MLX

def matrice(modele: Gguf, nom: str, dtype=None, lignes: tuple[int, int] | None = None):
    """
    Tenseur décodé en mx.array, forme numpy (…, ne1, ne0) : y = W @ x, ou x @ W.T en MLX.
    lignes=(début, fin) : seulement ces lignes (chaque ligne = ne0 valeurs, un nombre entier de blocs).
    """
    import mlx.core as mx

    t = modele.tenseurs[nom]
    octets = modele.octets(nom)
    forme = tuple(reversed(t.dims))
    if lignes is not None:
        par_ligne = t.nb_octets // (t.nb_elements // t.dims[0])
        octets = octets[lignes[0] * par_ligne : lignes[1] * par_ligne]
        forme = (lignes[1] - lignes[0], t.dims[0])
    valeurs = decoder(t.nom_type, octets).reshape(forme)
    a = mx.array(valeurs)
    return a.astype(dtype) if dtype is not None else a


def _empaqueter(codes: np.ndarray, bits: int) -> np.ndarray:
    """Codes entiers (lignes, colonnes) < 2^bits → mots uint32 (lignes, colonnes·bits/32) : flux de bits contigu,
    little-endian (le code i occupe les bits [i·bits, (i+1)·bits)), l'empaquetage du format affine de MLX."""
    lignes, colonnes = codes.shape
    if bits == 8:
        return np.ascontiguousarray(codes.astype(np.uint8)).view("<u4")
    if bits == 4:
        c = codes.astype(np.uint8)
        return np.ascontiguousarray(c[:, 0::2] | (c[:, 1::2] << 4)).view("<u4")
    sortie = np.empty((lignes, colonnes * bits // 32), dtype="<u4")
    poids = np.arange(bits, dtype=np.uint16)
    pas = max(1, (1 << 24) // (colonnes * bits))          # paquets de lignes : ~16 Mo de bits temporaires
    for a in range(0, lignes, pas):
        c = codes[a : a + pas].astype(np.uint16)
        brut = ((c[..., None] >> poids) & 1).astype(np.uint8).reshape(c.shape[0], -1)
        sortie[a : a + pas] = np.packbits(brut, axis=1, bitorder="little").view("<u4")
    return sortie


def _affine_q8_0(o, lignes, colonnes):                     # w = d·q = d·(q + 128) − 128·d
    b = _blocs(o, 34)
    d = _h(b[:, 0:2])[:, 0]
    codes = (b[:, 2:].view(np.int8).astype(np.int16) + 128).reshape(lignes, colonnes)
    return codes, 8, 32, d.reshape(lignes, -1), (-128 * d).reshape(lignes, -1)


def _affine_q4_k(o, lignes, colonnes):                     # w = (d·sc)·q − dmin·m, par sous-bloc de 32
    b = _blocs(o, 144)
    d, dmin = _h(b[:, 0:2]), _h(b[:, 2:4])
    s, m = _echelles_k4(b[:, 4:16])
    q = b[:, 16:144].reshape(-1, 4, 32)
    codes = np.stack([q & 0xF, q >> 4], axis=2).reshape(lignes, colonnes)  # ordre naturel des poids
    return codes, 4, 32, (d * s.astype(f32)).reshape(lignes, -1), (-(dmin * m.astype(f32))).reshape(lignes, -1)


def _affine_q5_k(o, lignes, colonnes):                     # idem avec un 5e bit (qh)
    b = _blocs(o, 176)
    d, dmin = _h(b[:, 0:2]), _h(b[:, 2:4])
    s, m = _echelles_k4(b[:, 4:16])
    qh, ql = b[:, 16:48], b[:, 48:176].reshape(-1, 4, 32)
    bas = [(ql[:, jj] & 0xF).astype(np.int16) + np.where(qh & (1 << (2 * jj)), 16, 0) for jj in range(4)]
    haut = [(ql[:, jj] >> 4).astype(np.int16) + np.where(qh & (2 << (2 * jj)), 16, 0) for jj in range(4)]
    codes = np.stack([np.stack([bas[jj], haut[jj]], axis=1) for jj in range(4)], axis=1).reshape(lignes, colonnes)
    return codes, 5, 32, (d * s.astype(f32)).reshape(lignes, -1), (-(dmin * m.astype(f32))).reshape(lignes, -1)


def _affine_q3_k(o, lignes, colonnes):
    """Q3_K : w = d·(sc − 32)·(q − h) = d·k avec k entier dans [−124, 128] → affine 8 bits exact :
    code = k + 127 (dans [3, 255]), échelle d, biais −127·d, un groupe de 128 (d est commun aux 256 poids)."""
    b = _blocs(o, 110)
    hm, qs = b[:, 0:32], b[:, 32:96]
    d = _h(b[:, 108:110])[:, 0]
    aux = np.ascontiguousarray(b[:, 96:108]).view("<u4").astype(np.uint32)
    a0, a1, t = aux[:, 0], aux[:, 1], aux[:, 2]
    k1, k2 = np.uint32(0x03030303), np.uint32(0x0F0F0F0F)
    mots = np.stack([(a0 & k2) | (((t >> 0) & k1) << 4), (a1 & k2) | (((t >> 2) & k1) << 4),
                     ((a0 >> 4) & k2) | (((t >> 4) & k1) << 4), ((a1 >> 4) & k2) | (((t >> 6) & k1) << 4)],
                    axis=1).astype("<u4")
    echelles = mots.view(np.int8).reshape(-1, 16).astype(np.int16) - 32
    k = np.empty((b.shape[0], 256), np.int16)
    seizieme = np.arange(32) // 16
    for moitie in range(2):
        q_oct = qs[:, 32 * moitie : 32 * moitie + 32]
        for j in range(4):
            q = ((q_oct >> (2 * j)) & 3).astype(np.int16)
            h = np.where(hm & (1 << (4 * moitie + j)), 0, 4).astype(np.int16)
            k[:, 128 * moitie + 32 * j : 128 * moitie + 32 * j + 32] = echelles[:, moitie * 8 + j * 2 + seizieme] * (q - h)
    codes = (k + 127).reshape(lignes, colonnes)
    d2 = np.repeat(d, 2)                                       # deux groupes de 128 par super-bloc
    return codes, 8, 128, d2.reshape(lignes, -1), (-127 * d2).reshape(lignes, -1)


def _affine_q4_0(o, lignes, colonnes):                     # w = (q − 8)·d = d·q − 8d, groupe 32, 4 bits
    b = _blocs(o, 18)
    d = _h(b[:, 0:2])[:, 0]
    return _quartets(b[:, 2:18]).reshape(lignes, colonnes), 4, 32, d.reshape(lignes, -1), (-8 * d).reshape(lignes, -1)


def _affine_q4_1(o, lignes, colonnes):                     # w = d·q + m, groupe 32, 4 bits
    b = _blocs(o, 20)
    d, m = _h(b[:, 0:2])[:, 0], _h(b[:, 2:4])[:, 0]
    return _quartets(b[:, 4:20]).reshape(lignes, colonnes), 4, 32, d.reshape(lignes, -1), m.reshape(lignes, -1)


def _affine_q5_0(o, lignes, colonnes):                     # w = (q − 16)·d = d·q − 16d, groupe 32, 5 bits
    b = _blocs(o, 22)
    d = _h(b[:, 0:2])[:, 0]
    codes = (_quartets(b[:, 6:22]) | _cinquiemes(b[:, 2:6])).reshape(lignes, colonnes)
    return codes, 5, 32, d.reshape(lignes, -1), (-16 * d).reshape(lignes, -1)


def _affine_q5_1(o, lignes, colonnes):                     # w = d·q + m, groupe 32, 5 bits
    b = _blocs(o, 24)
    d, m = _h(b[:, 0:2])[:, 0], _h(b[:, 2:4])[:, 0]
    codes = (_quartets(b[:, 8:24]) | _cinquiemes(b[:, 4:8])).reshape(lignes, colonnes)
    return codes, 5, 32, d.reshape(lignes, -1), m.reshape(lignes, -1)


AFFINES = {"Q8_0": _affine_q8_0, "Q4_K": _affine_q4_k, "Q5_K": _affine_q5_k, "Q3_K": _affine_q3_k,
           "Q4_0": _affine_q4_0, "Q4_1": _affine_q4_1, "Q5_0": _affine_q5_0, "Q5_1": _affine_q5_1}


def vers_affine(nom_type: str, octets, lignes: int, colonnes: int):
    """
    Matrice (lignes × colonnes) → (codes uint32, échelles float32, biais float32, bits, groupe) au format affine
    de MLX, SANS perte (voir le tableau en tête de chaque fonction), ou None si le format n'a pas d'équivalent exact
    (Q6_K, IQ4_XS, BF16… : à garder en float16 ou à calculer avec un noyau maison).
    """
    import mlx.core as mx

    if nom_type == "Q2_0":
        codes, ech, biais = q2_0_affine(octets, lignes, colonnes)
        return codes, ech, biais, 2, 64
    if nom_type not in AFFINES:
        return None
    # Par paquets de lignes (~4 M de poids) : les tableaux NumPy temporaires restent petits. En une fois, la tête
    # de sortie de CYBER-FROST (Q4_K, 636 M de poids) laissait ~2,4 Gio de mémoire au processus après coup.
    par_ligne = len(octets) // lignes
    pas = max(1, (1 << 22) // colonnes)
    codes_m, ech_m, biais_m = [], [], []
    for a in range(0, lignes, pas):
        b = min(lignes, a + pas)
        codes, bits, groupe, ech, biais = AFFINES[nom_type](octets[a * par_ligne : b * par_ligne], b - a, colonnes)
        codes_m.append(mx.array(_empaqueter(codes, bits)))
        ech_m.append(mx.array(ech.astype(f32)))
        biais_m.append(mx.array(biais.astype(f32)))
        del codes, ech, biais
    if len(codes_m) == 1:
        return codes_m[0], ech_m[0], biais_m[0], bits, groupe
    return mx.concatenate(codes_m), mx.concatenate(ech_m), mx.concatenate(biais_m), bits, groupe


def q2_0_affine(octets, lignes: int, colonnes: int):
    """
    Matrice Q2_0 (lignes × colonnes, rangée par lignes) → (codes, échelles, biais) pour mx.quantized_matmul /
    mx.gather_qmm avec bits=2, group_size=64. Sans perte : MLX calcule échelle·c + biais = d·c − d.
      codes    : uint32 (lignes, colonnes / 16) — les 16 octets de codes de chaque bloc, relus en little-endian
      échelles : float16 (lignes, colonnes / 64) — d
      biais    : float16 (lignes, colonnes / 64) — −d
    Sert aussi pour plusieurs matrices empilées (experts) : lignes = nb_matrices × lignes_par_matrice.
    """
    import mlx.core as mx

    b = _blocs(octets, 18).reshape(lignes, colonnes // 64, 18)
    d = np.ascontiguousarray(b[:, :, 0:2]).view("<f2")[..., 0]
    codes = np.ascontiguousarray(b[:, :, 2:18]).reshape(lignes, colonnes // 4).view("<u4")
    return mx.array(codes), mx.array(d), mx.array(-d)
