# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lecteur de fichiers GGUF (version 3) pour le moteur de Lumen.

Il lit l'en-tête (paires clé/valeur et liste des tenseurs) et donne accès aux octets de chaque tenseur
par projection en mémoire (mmap) : rien n'est chargé tant qu'on ne le lit pas, ce qui permet d'ouvrir un
modèle de 66 Go sur un Mac de 32 Go. Plusieurs fichiers (« …-00001-of-00002.gguf ») sont vus comme un seul.

Format (little-endian) :
  "GGUF" | version u32 | nb_tenseurs u64 | nb_paires u64
  paires : clé (chaîne) | type u32 | valeur
  tenseurs : nom (chaîne) | nb_dims u32 | dims u64 × nb_dims | type u32 | offset u64
  puis bourrage jusqu'à l'alignement (clé general.alignment, 32 par défaut), puis les données.
  Chaîne = longueur u64 + octets UTF-8. Les dims vont de la plus rapide (ne0) à la plus lente.

Tenseurs fusionnés (FUSIONS) : le convertisseur de llama.cpp écrit depuis le 2026-10-25 certaines projections qui lisent
la même entrée en un seul tenseur « [a | b] » (les lignes de a, puis celles de b : conversion/qwen4exp.py,
_SHARED_INPUT_MERGES ; Qwen4-35B-A3B d'Unsloth). ouvrir les montre sous leurs deux noms d'origine, en vues sur les mêmes
octets (une ligne d'un format quantifié ne déborde jamais sur la suivante) : rien n'est copié, et le reste du moteur
lit ces fichiers comme ceux d'avant la fusion (Flash-Next).
"""
from __future__ import annotations

import gc
import mmap
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Types de valeurs des paires clé/valeur
_SCALAIRES = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
    6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
_CHAINE, _TABLEAU = 8, 9

# Types de tenseurs : (nom, éléments par bloc, octets par bloc)
TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    # Q2_0 (format llama.cpp, utilisé par GSQ-RCO d'ISTA DASLab) : 64 poids = d fp16 + 16 octets de codes 2 bits
    # (docs/formats.md §2).
    42: ("Q2_0", 64, 18),
    # Formats plus rares, connus pour calculer les tailles (et lister le fichier) ; TQ1_0 et TQ2_0 pas encore décodés
    # par quants.py ; MXFP4 (gpt-oss) décodé depuis le lot A7
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
}


class TableauSaute(list):
    """Long tableau de l'en-tête non lu (lecture « légère » : tokeniseur de 248 000 jetons…) ; garde sa longueur."""

    def __init__(self, n: int):
        super().__init__()
        self.n = n

    def __len__(self) -> int:
        return self.n


@dataclass
class Tenseur:
    nom: str
    dims: tuple[int, ...]          # de la plus rapide (ne0) à la plus lente
    type: int
    offset: int                    # dans le fichier, depuis le début du fichier
    fichier: Path
    nb_octets: int

    @property
    def nom_type(self) -> str:
        return TYPES.get(self.type, (f"type{self.type}", 0, 0))[0]

    @property
    def nb_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n


@dataclass
class Gguf:
    """Un modèle, éventuellement réparti sur plusieurs fichiers."""
    fichiers: list[Path]
    meta: dict[str, Any] = field(default_factory=dict)
    tenseurs: dict[str, Tenseur] = field(default_factory=dict)
    _cartes: dict[Path, mmap.mmap] = field(default_factory=dict, repr=False)

    def octets(self, nom: str) -> memoryview:
        """Les octets bruts d'un tenseur, sans copie (projection en mémoire du fichier)."""
        t = self.tenseurs[nom]
        carte = self._cartes.get(t.fichier)
        if carte is None:
            with open(t.fichier, "rb") as f:
                carte = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._cartes[t.fichier] = carte
        return memoryview(carte)[t.offset : t.offset + t.nb_octets]

    def lacher(self, fichier: Path) -> bool:
        """Ferme la projection d'un fichier ; False si des octets y sont encore lus. Sous Windows, tant qu'elle existe, une
        lecture directe du même fichier vérifie d'abord chacune de ses pages (octets() la rouvre au besoin)."""
        carte = self._cartes.get(fichier)
        if carte is not None:
            try:
                carte.close()
            except BufferError:
                gc.collect()                            # des vues prises dans un cycle de références
                try:
                    carte.close()
                except BufferError:
                    return False
            del self._cartes[fichier]
        return True

    def fermer(self) -> None:
        for c in self._cartes.values():
            c.close()
        self._cartes.clear()

    def __getitem__(self, cle: str) -> Any:
        return self.meta[cle]


class _Lecteur:
    def __init__(self, f, leger: bool = False):
        self.f, self.leger = f, leger

    def lire(self, fmt: str, taille: int):
        donnees = self.f.read(taille)
        if len(donnees) != taille:
            raise ValueError("fichier GGUF tronqué")
        return struct.unpack(fmt, donnees)[0]

    def chaine(self) -> str:
        n = self.lire("<Q", 8)
        return self.f.read(n).decode("utf-8", errors="replace")

    def valeur(self, type_v: int) -> Any:
        if type_v in _SCALAIRES:
            fmt, taille = _SCALAIRES[type_v]
            return self.lire(fmt, taille)
        if type_v == _CHAINE:
            return self.chaine()
        if type_v == _TABLEAU:
            type_e = self.lire("<I", 4)
            n = self.lire("<Q", 8)
            if self.leger and n > 4096:                 # tokeniseur : sauté sans être décodé
                if type_e in _SCALAIRES:
                    self.f.seek(n * _SCALAIRES[type_e][1], 1)
                elif type_e == _CHAINE:
                    for _ in range(n):
                        self.f.seek(self.lire("<Q", 8), 1)
                else:
                    return [self.valeur(type_e) for _ in range(n)]
                return TableauSaute(n)
            if type_e in _SCALAIRES:            # lecture d'un bloc : bien plus rapide pour les longs tableaux
                fmt, taille = _SCALAIRES[type_e]
                brut = self.f.read(n * taille)
                return list(struct.unpack(f"<{n}{fmt[1]}", brut))
            return [self.valeur(type_e) for _ in range(n)]
        raise ValueError(f"type de valeur GGUF inconnu : {type_v}")


def _taille(type_t: int, dims: tuple[int, ...]) -> int:
    if type_t not in TYPES:
        raise ValueError(f"format de tenseur inconnu (type ggml {type_t})")
    _, par_bloc, octets_bloc = TYPES[type_t]
    n = 1
    for d in dims:
        n *= d
    if n % par_bloc:
        raise ValueError(f"{n} éléments ne font pas un nombre entier de blocs de {par_bloc}")
    return n // par_bloc * octets_bloc


def _lire_un(chemin: Path, modele: Gguf, leger: bool = False) -> None:
    with open(chemin, "rb") as f:
        lec = _Lecteur(f, leger)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{chemin.name} n'est pas un fichier GGUF")
        version = lec.lire("<I", 4)
        if version != 3:
            raise ValueError(f"{chemin.name} : GGUF version {version}, seule la version 3 est prise en charge")
        nb_t = lec.lire("<Q", 8)
        nb_kv = lec.lire("<Q", 8)
        meta: dict[str, Any] = {}
        for _ in range(nb_kv):
            cle = lec.chaine()
            meta[cle] = lec.valeur(lec.lire("<I", 4))
        infos = []
        for _ in range(nb_t):
            nom = lec.chaine()
            nd = lec.lire("<I", 4)
            dims = tuple(lec.lire("<Q", 8) for _ in range(nd))
            infos.append((nom, dims, lec.lire("<I", 4), lec.lire("<Q", 8)))
        align = int(meta.get("general.alignment", 32))
        debut = (f.tell() + align - 1) // align * align
    # Les clés du premier fichier font foi (les suivants répètent souvent l'essentiel)
    for cle, v in meta.items():
        modele.meta.setdefault(cle, v)
    for nom, dims, type_t, off in infos:
        try:
            taille = _taille(type_t, dims)
        except ValueError as e:
            raise ValueError(f"{chemin.name} : tenseur {nom} : {e}") from None
        modele.tenseurs[nom] = Tenseur(nom, dims, type_t, debut + off, chemin, taille)


def morceaux(chemin: str | os.PathLike) -> list[Path]:
    """Tous les fichiers d'un modèle : le fichier lui-même, ou les N morceaux « …-0000k-of-0000N.gguf »."""
    chemin = Path(chemin).expanduser()
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", chemin.name)
    if not m:
        return [chemin]
    total = int(m.group(3))
    return [chemin.with_name(f"{m.group(1)}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]


def ouvrir(chemin: str | os.PathLike, leger: bool = False) -> Gguf:
    """Ouvre un GGUF. Si c'est le morceau 1 d'un ensemble « -0000N-of-0000M », ouvre tous les morceaux.
    leger=True : les longs tableaux de l'en-tête (tokeniseur) ne sont pas décodés (lister des modèles en ~0,1 s)."""
    fichiers = morceaux(chemin)
    manquants = [p.name for p in fichiers if not p.exists()]
    if manquants and len(fichiers) == 1:
        raise FileNotFoundError(f"fichier introuvable : {fichiers[0]}")
    if manquants:
        raise FileNotFoundError(f"morceaux manquants : {', '.join(manquants)}")
    modele = Gguf(fichiers)
    for p in fichiers:
        _lire_un(p, modele, leger)
    separer_fusions(modele)
    return modele


# Tenseur fusionné « [a | b] » → (a, b, clé de l'en-tête qui donne le nombre de lignes de b, sous <architecture>.)
FUSIONS: dict[str, tuple[str, str, str]] = {
    "attn_qkv_gate": ("attn_qkv", "attn_gate", "ssm.inner_size"),                    # porte du GDN : Hv · Dv lignes
    "ssm_beta_alpha": ("ssm_beta", "ssm_alpha", "ssm.time_step_rank"),               # alpha : Hv lignes
    "hc_attn_down_inject": ("hc_attn_down", "hc_attn_inject", "hyper_connection.count"),   # inject : HC lignes
    "hc_ffn_down_inject": ("hc_ffn_down", "hc_ffn_inject", "hyper_connection.count"),
}
_FUSIONNE = re.compile(r"^(blk\.\d+\.)([a-z_]+)\.weight$")


def separer_fusions(modele: Gguf) -> None:
    """Remplace chaque tenseur fusionné de FUSIONS par ses deux parties (voir l'en-tête du module). Un tenseur dont
    l'en-tête ne permet pas le partage (clé absente, nombre de lignes incohérent) est laissé tel quel."""
    arch = modele.meta.get("general.architecture", "")
    for nom in [n for n in modele.tenseurs if (m := _FUSIONNE.match(n)) and m.group(2) in FUSIONS]:
        prefixe, cle = _FUSIONNE.match(nom).groups()
        a, b, nombre = FUSIONS[cle]
        t = modele.tenseurs[nom]
        n_b = modele.meta.get(f"{arch}.{nombre}")
        if n_b is None or len(t.dims) != 2:
            continue
        lignes, n_b = int(t.dims[1]), int(n_b)
        n_a = lignes - n_b
        if n_a <= 0 or n_b <= 0 or t.nb_octets % lignes:
            continue
        par_ligne = t.nb_octets // lignes
        nom_a, nom_b = f"{prefixe}{a}.weight", f"{prefixe}{b}.weight"
        if nom_a in modele.tenseurs or nom_b in modele.tenseurs:
            continue
        del modele.tenseurs[nom]
        modele.tenseurs[nom_a] = Tenseur(nom_a, (t.dims[0], n_a), t.type, t.offset, t.fichier, n_a * par_ligne)
        modele.tenseurs[nom_b] = Tenseur(nom_b, (t.dims[0], n_b), t.type, t.offset + n_a * par_ligne, t.fichier,
                                         n_b * par_ligne)
