# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Fabrique de GGUF miniatures à poids aléatoires (lot S4, docs/multiplateforme.md § 10.1 et § 11) : de quoi tester le
moteur sans les vrais modèles, en quelques Mo, sur un exécuteur d'intégration continue de 14 à 16 Go.

  fabriquer(architecture, formats, dossier, **tailles) -> Path
      Écrit une miniature dans `dossier` et rend son chemin. `formats` : un format ggml (« Q4_K »), une liste (les
      matrices les prennent tour à tour, dans l'ordre du fichier), ou « tous » (les formats que quants.py décode).
  planifier(architecture, formats, **tailles) -> Plan
      La même miniature sans l'écrire : clés typées (Valeur) et tenseurs (TenseurEcrit, octets compris).
  ecrire(chemin, meta, tenseurs) -> Path
      L'écrivain GGUF version 3, le pendant de lumen_moteur/gguf.py (alignement et bourrage de ggml).
  entete(chemin) -> Entete
      Les TYPES des clés (u32, f32, tableau de chaînes…), que gguf.py ne garde pas, et la liste des tenseurs ; lit
      l'en-tête seulement, jamais les poids.
  ranger(dossier, *ggufs)
      Fin d'un groupe de tests : referme les GGUF ouverts et efface le dossier temporaire, même sous Windows.

Ce qu'une miniature reprend du vrai modèle (en-têtes des modèles de l'utilisateur, relevés pour le § 8) :
  - les mêmes noms de tenseurs, couche par couche (attention complète ou GDN, fenêtre glissante, couches bouclées,
    couche MTP…), avec les formes du vrai modèle à dimensions réduites ; les normes, biais et petits tenseurs gardent
    le format du vrai modèle (F32 le plus souvent), les matrices prennent les formats demandés ;
  - les mêmes clés {architecture}.* et tokenizer.*, avec les mêmes types ; parmi les general.*, celles qui décrivent
    le modèle (type, nom, réglages d'échantillonnage…), pas la provenance (licence, dépôt, imatrix) ;
  - un petit vocabulaire cohérent (tokenizer.ggml.*) : BPE par octets (gpt2) avec les 256 octets dans l'ordre de
    GPT-2, des fusions apprises sur un court texte et les jetons spéciaux du vrai modèle ; pour gemma4, la disposition
    du vrai vocabulaire (spéciaux aux mêmes numéros, 256 jetons d'octets, pièces « ▁mot ») ; pour gemma3, celle d'un
    SentencePiece (« llama ») : spéciaux aux numéros de Gemma 3, octets <0xNN>, pièces « ▁mot » à scores, sans
    fusions ; pour bert, le WordPiece tel que llama.cpp le range (« ▁mot » en début de mot) ;
  - le gabarit de discussion : celui du vrai modèle s'il est sur la machine (VRAIS), relu à la volée dans son en-tête et
    jamais recopié dans le dépôt ; sinon (intégration continue, qwen3, qwen3moe, gemma3) un gabarit minimal écrit pour la
    fabrique (GABARITS_MAISON), qui ne reprend que la structure des jetons utile aux tests : rôles, jetons de début et
    de fin, réflexion et outils quand la famille en a. gabarit="maison" l'impose même si le vrai modèle est là.

Les poids des formats quantifiés sont des octets aléatoires, sauf les échelles fp16 de chaque bloc (d, dmin, m…),
tirées entre la moitié et la totalité d'un ordre de grandeur choisi pour que les poids décodés restent sous ~1 en
valeur absolue : jamais de NaN ni d'infini. Tout est déterministe (graine tirée du nom de l'architecture).

qwen4exp : le diagnostic du catalogue refusait toute autre valeur que celles de Flash-Next (catalogue.FLASH_NEXT), écrites en dur
dans nos blocs (plongement 2560, 24 têtes de 256 dont 2 de clés, GDN de 6144 avec un état de 128 en 16 groupes et
48 rangs, hyper-connexions 4 × 320, indexeur 4 × 128) ; il refuse aussi un tokeniseur autre que le BPE gpt2
« qwen35 », un indexeur de pas autre que 0 ou 4, un tenseur manquant et un format que quants.py ne décode pas. Ces
dimensions sont donc gardées, et une couche pèse à elle seule de 70 à 110 millions de poids (attn_qkv 2560 × 10240,
attn_q 2560 × 12288, ple_key 2560 × 10240…). La miniature réduit ce que le diagnostic laisse libre : 2 couches au
lieu de 48 (une GDN, puis une à attention complète qui porte aussi le PLE, comme blk.1 du vrai modèle),
full_attention_interval 2 au lieu de 4, 4 experts de 256 au lieu de 512 de 640, un vocabulaire et des tables PLE de
quelques centaines d'entrées. Il faut alors des formats de ~2 bits pour rester sous 50 Mo : 47 Mo en IQ1_M, IQ2_XXS,
Q2_0 et IQ1_S. Une couche seule tient en Q2_0 (GDN : 26 Mo ; attention complète et PLE : 33 Mo), pas en Q4_K (52 Mo).

Ligne de commande : .venv/bin/python tests/fabrique.py ARCHITECTURE FORMAT[,FORMAT…] DOSSIER [taille=valeur …]
"""
from __future__ import annotations

import gc
import os
import struct
import sys
import zlib
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import regex

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lumen_moteur.catalogue import FLASH_NEXT as DIMENSIONS  # noqa: E402
from lumen_moteur.gguf import TYPES, ouvrir  # noqa: E402
from lumen_moteur.quants import DECODEURS  # noqa: E402
from lumen_moteur.tokeniseur import PRE_DECOUPAGE  # noqa: E402

NUMEROS = {nom: numero for numero, (nom, _, _) in TYPES.items()}
# Les formats que quants.py sait décoder, dans l'ordre de la table de gguf.py
FORMATS = tuple(nom for _, (nom, _, _) in sorted(TYPES.items()) if nom in DECODEURS)


# ==================================================================================================================
# Écrivain GGUF version 3 (le format est décrit en tête de lumen_moteur/gguf.py)

# Types des valeurs de l'en-tête (mêmes numéros que gguf.py)
U8, I8, U16, I16, U32, I32, F32, BOOL, CHAINE, TABLEAU, U64, I64, F64 = range(13)
_STRUCT = {U8: "B", I8: "b", U16: "H", I16: "h", U32: "I", I32: "i", F32: "f", BOOL: "?", U64: "Q", I64: "q",
           F64: "d"}
NOMS_TYPES = {U8: "u8", I8: "i8", U16: "u16", I16: "i16", U32: "u32", I32: "i32", F32: "f32", BOOL: "bool",
              CHAINE: "chaîne", TABLEAU: "tableau", U64: "u64", I64: "i64", F64: "f64"}


@dataclass(frozen=True)
class Valeur:
    """Une valeur typée de l'en-tête. `elements` : type des éléments d'un tableau (TABLEAU), sinon None."""
    type: int
    valeur: Any
    elements: int | None = None


@dataclass
class TenseurEcrit:
    nom: str
    dims: tuple[int, ...]          # de la plus rapide (ne0) à la plus lente, comme dans gguf.py
    format: str                    # nom ggml : « F32 », « Q4_K »…
    octets: Any                    # bytes, memoryview ou tableau NumPy d'octets

    @property
    def nb_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def nb_octets(self) -> int:
        return taille_octets(self.format, self.dims)


def taille_octets(format: str, dims: tuple[int, ...]) -> int:
    """Octets d'un tenseur ; erreur si une ligne (ne0) ne fait pas un nombre entier de blocs, comme dans ggml."""
    if format not in NUMEROS:
        raise ValueError(f"format inconnu : {format}")
    _, par_bloc, octets_bloc = TYPES[NUMEROS[format]]
    if dims[0] % par_bloc:
        raise ValueError(f"{format} : une ligne de {dims[0]} poids ne fait pas un nombre entier de blocs de {par_bloc}")
    n = 1
    for d in dims:
        n *= d
    return n // par_bloc * octets_bloc


def _chaine(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _encoder(v: Valeur) -> bytes:
    if v.type in _STRUCT:
        return struct.pack("<" + _STRUCT[v.type], v.valeur)
    if v.type == CHAINE:
        return _chaine(v.valeur)
    if v.type != TABLEAU:
        raise ValueError(f"type de valeur GGUF inconnu : {v.type}")
    tete = struct.pack("<IQ", v.elements, len(v.valeur))
    if v.elements in _STRUCT:
        return tete + struct.pack(f"<{len(v.valeur)}{_STRUCT[v.elements]}", *v.valeur)
    if v.elements == CHAINE:
        return tete + b"".join(_chaine(s) for s in v.valeur)
    raise ValueError("tableau de tableaux : aucun modèle n'en a, l'écrivain ne les prend pas")


def _arrondi(n: int, pas: int) -> int:
    return (n + pas - 1) // pas * pas


def ecrire(chemin, meta: dict[str, Valeur], tenseurs: Iterable[TenseurEcrit]):
    """
    Écrit un GGUF version 3 : en-tête (clés dans l'ordre de `meta`, puis infos des tenseurs), bourrage jusqu'à
    l'alignement (general.alignment, 32 par défaut), puis les données, chaque tenseur complété de zéros jusqu'à
    l'alignement suivant (comme gguf_write de ggml : le fichier finit donc aligné).
    `chemin` : un chemin (rendu en Path) ou un flux binaire ouvert (io.BytesIO…, rendu tel quel).
    """
    tenseurs = list(tenseurs)
    alignement = int(meta["general.alignment"].valeur) if "general.alignment" in meta else 32
    if alignement <= 0 or alignement & (alignement - 1):
        raise ValueError(f"alignement {alignement} : une puissance de 2 est attendue (comme dans ggml)")
    tete = bytearray(b"GGUF")
    tete += struct.pack("<IQQ", 3, len(tenseurs), len(meta))
    for cle, v in meta.items():
        tete += _chaine(cle) + struct.pack("<I", v.type) + _encoder(v)
    decalage, vus = 0, set()
    for t in tenseurs:
        if t.nom in vus:
            raise ValueError(f"tenseur en double : {t.nom}")
        vus.add(t.nom)
        taille = t.nb_octets
        if len(memoryview(t.octets).cast("B")) != taille:
            raise ValueError(f"{t.nom} : {len(memoryview(t.octets).cast('B'))} octets donnés, {taille} attendus")
        tete += _chaine(t.nom) + struct.pack("<I", len(t.dims)) + struct.pack(f"<{len(t.dims)}Q", *t.dims)
        tete += struct.pack("<IQ", NUMEROS[t.format], decalage)
        decalage += _arrondi(taille, alignement)
    tete += bytes(_arrondi(len(tete), alignement) - len(tete))

    def morceaux():
        yield tete
        for t in tenseurs:
            donnees = memoryview(t.octets).cast("B")
            yield donnees
            yield bytes(_arrondi(len(donnees), alignement) - len(donnees))

    def vider(f):
        for m in morceaux():
            f.write(m)

    if hasattr(chemin, "write"):
        vider(chemin)
        return chemin
    chemin = Path(chemin)
    if _meme_contenu(chemin, morceaux()):        # miniature déterministe déjà écrite : on n'y touche pas
        return chemin
    with open(chemin, "wb") as f:
        vider(f)
    return chemin


def _meme_contenu(chemin: Path, morceaux: Iterable) -> bool:
    """Le fichier existe-t-il déjà avec exactement ces octets ? Sous Windows, un GGUF encore projeté en mémoire par un
    modèle ouvert (gguf.ouvrir) ne peut pas être tronqué : open(…, "wb") y échoue (EINVAL, ERROR_USER_MAPPED_FILE),
    alors que les tests réécrivent souvent la même miniature, à l'identique, dans le dossier de leur module."""
    try:
        with open(chemin, "rb") as f:
            for m in morceaux:
                if f.read(len(m)) != m:
                    return False
            return f.read(1) == b""
    except OSError:
        return False


@dataclass
class Entete:
    cles: dict[str, tuple[int, int | None]]                 # clé → (type, type des éléments si tableau)
    tenseurs: dict[str, tuple[tuple[int, ...], str]]        # nom → (dims, format)


def entete(chemin: str | Path) -> Entete:
    """Types des clés et tenseurs d'un fichier GGUF, en sautant les valeurs (tokeniseur compris) et les poids."""
    cles, tenseurs = {}, {}
    with open(chemin, "rb") as f:
        def lire(fmt):
            n = struct.calcsize(fmt)
            b = f.read(n)
            if len(b) != n:
                raise ValueError("fichier GGUF tronqué")
            return struct.unpack(fmt, b)[0]

        def sauter(type_v):
            if type_v in _STRUCT:
                f.seek(struct.calcsize("<" + _STRUCT[type_v]), 1)
            elif type_v == CHAINE:
                f.seek(lire("<Q"), 1)
            elif type_v == TABLEAU:
                elements, n = lire("<I"), lire("<Q")
                if elements in _STRUCT:
                    f.seek(n * struct.calcsize("<" + _STRUCT[elements]), 1)
                else:
                    for _ in range(n):
                        sauter(elements)
            else:
                raise ValueError(f"type de valeur GGUF inconnu : {type_v}")

        if f.read(4) != b"GGUF" or lire("<I") != 3:
            raise ValueError(f"{Path(chemin).name} n'est pas un GGUF version 3")
        nb_t, nb_kv = lire("<Q"), lire("<Q")
        for _ in range(nb_kv):
            cle = f.read(lire("<Q")).decode("utf-8")
            type_v = lire("<I")
            elements = None
            if type_v == TABLEAU:
                position = f.tell()
                elements = lire("<I")
                f.seek(position)
            cles[cle] = (type_v, elements)
            sauter(type_v)
        for _ in range(nb_t):
            nom = f.read(lire("<Q")).decode("utf-8")
            dims = tuple(lire("<Q") for _ in range(lire("<I")))
            type_t = lire("<I")
            lire("<Q")
            tenseurs[nom] = (dims, TYPES.get(type_t, (f"type{type_t}",))[0])
    return Entete(cles, tenseurs)


# ==================================================================================================================
# Poids aléatoires

# Échelles fp16 de chaque format à blocs : (décalage dans le bloc, ordre de grandeur). L'échelle est tirée entre la
# moitié et la totalité de l'ordre de grandeur (négatif : un minimum m, retranché). Ordres choisis d'après les
# formules de quants.py pour que |poids| reste sous ~1 : par exemple Q4_K, d·s·q avec s ≤ 63 et q ≤ 15, d ≈ 2⁻¹⁰.
ECHELLES = {
    "Q4_0": [(0, 2**-4)], "Q4_1": [(0, 2**-5), (2, -2**-2)], "Q5_0": [(0, 2**-5)], "Q5_1": [(0, 2**-6), (2, -2**-2)],
    "Q8_0": [(0, 2**-8)], "Q8_1": [(0, 2**-8)], "Q2_0": [(0, 2**-3)],
    "Q2_K": [(80, 2**-6), (82, 2**-6)], "Q3_K": [(108, 2**-8)], "Q4_K": [(0, 2**-10), (2, 2**-8)],
    "Q5_K": [(0, 2**-11), (2, 2**-8)], "Q6_K": [(208, 2**-12)],
    "IQ4_NL": [(0, 2**-8)], "IQ4_XS": [(0, 2**-12)],
    "IQ2_XXS": [(0, 2**-8)], "IQ2_XS": [(0, 2**-8)], "IQ2_S": [(0, 2**-8)], "IQ3_XXS": [(0, 2**-9)],
    "IQ3_S": [(0, 2**-9)], "IQ1_S": [(0, 2**-5)],
    "IQ1_M": [],                   # d est réparti sur les 4 quartets hauts des échelles : voir poids_aleatoires
    "MXFP4": [],                   # échelle E8M0 d'un octet (pas un fp16) : voir poids_aleatoires
}


def _f16(valeurs: np.ndarray) -> np.ndarray:
    """float → octets fp16 little-endian, (n,) → (n, 2)."""
    return np.ascontiguousarray(valeurs.astype("<f2")).view(np.uint8).reshape(-1, 2)


def _valeurs(nom: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Valeurs float32 d'un tenseur non quantifié : autour de 1 pour une norme ou un facteur, petites sinon."""
    x = rng.standard_normal(n, dtype=np.float32)
    if "norm" in nom or "scale" in nom:
        return np.float32(1) + np.float32(0.05) * x
    return np.float32(0.05) * x


def poids_aleatoires(format: str, dims: tuple[int, ...], rng: np.random.Generator, nom: str = "") -> np.ndarray:
    """Octets aléatoires d'un tenseur (tableau uint8 à plat), décodables sans NaN ni infini."""
    n = 1
    for d in dims:
        n *= d
    if format in ("F32", "F16", "BF16"):
        x = _valeurs(nom, n, rng)
        if format == "F32":
            return np.ascontiguousarray(x.astype("<f4")).view(np.uint8)
        if format == "F16":
            return np.ascontiguousarray(x.astype("<f2")).view(np.uint8)
        u = x.view(np.uint32)                                  # BF16 : arrondi au plus proche, pair en cas d'égalité
        return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype("<u2").view(np.uint8)
    if format not in ECHELLES:
        raise ValueError(f"format {format} : pas de tirage aléatoire (quants.py ne le décode pas)")
    _, par_bloc, octets_bloc = TYPES[NUMEROS[format]]
    blocs = rng.integers(0, 256, size=(taille_octets(format, dims) // octets_bloc, octets_bloc), dtype=np.uint8)
    nb = blocs.shape[0]
    for decalage, ordre in ECHELLES[format]:
        blocs[:, decalage : decalage + 2] = _f16(ordre * rng.uniform(0.5, 1.0, nb))
    if format == "Q8_1":                                       # s = d·Σq, comme quantize_row_q8_1 de ggml
        d = np.ascontiguousarray(blocs[:, 0:2]).view("<f2").astype(np.float32)[:, 0]
        somme = blocs[:, 4:36].view(np.int8).astype(np.float32).sum(axis=1)
        blocs[:, 2:4] = _f16(d * somme)
    if format == "IQ1_M":                                      # d fp16 = quartets hauts des 4 mots u16 des échelles
        bits = _f16(2**-5 * rng.uniform(0.5, 1.0, nb)).view("<u2")[:, 0].astype(np.uint16)
        sc = np.ascontiguousarray(blocs[:, 48:56]).view("<u2").copy()
        for k in range(4):
            sc[:, k] = (sc[:, k] & 0x0FFF) | (((bits >> (4 * k)) & 0xF) << 12)
        blocs[:, 48:56] = sc.view(np.uint8)
    if format == "MXFP4":                                      # e (E8M0) : 2^(e − 128) entre 2⁻¹⁰ et 2⁻⁴, |w| < 0,75
        blocs[:, 0] = rng.integers(118, 125, size=nb)
    return blocs.reshape(-1)


# ==================================================================================================================
# Vocabulaires

# Normal, inconnu, contrôle, défini par l'utilisateur, inutilisé, octet (tokenizer.ggml.token_type, comme llama.cpp)
NORMAL, INCONNU, CONTROLE, UTILISATEUR, INUTILISE, OCTET = 1, 2, 3, 4, 5, 6

TEXTE = (
    "Bonjour ! Je suis Lumen, une intelligence artificielle qui tourne sur votre ordinateur, sans compte et sans "
    "nuage. Le moteur de Lumen lit les modèles GGUF sur Mac, Windows et Linux : il décode les poids, applique "
    "l'attention, puis choisit le mot suivant. Les modèles miniatures ont des poids aléatoires ; ils ne disent rien "
    "de sensé, mais ils se lisent, se décodent et se découpent comme les vrais.\n\n"
    "The quick brown fox jumps over the lazy dog. Hello world, how are you today? I think, therefore I am. "
    "The model reads the file, then the tokenizer splits the text into tokens.\n\n"
    "def bonjour(nom: str) -> str:\n    return f\"Bonjour {nom} !\"\n\nfor i in range(10):\n    print(i * 2)\n\n"
    "Le café de l'été est servi à 8 h 30, où ça ? À Paris, en 2026. Œuvre, élève, cœur, déjà, très, après.\n"
    "Les tests tournent sur le processeur ; la puce graphique reste libre pour les mesures.\n"
)


@dataclass
class Vocab:
    jetons: list[str]
    types: list[int]
    fusions: list[str] | None = None
    scores: list[float] | None = None

    def id(self, jeton: str) -> int:
        return self.jetons.index(jeton)


def _ordre_octets() -> tuple[dict[int, str], list[str]]:
    """Table de GPT-2 (octet → caractère imprimable) et l'ordre des 256 premiers jetons des vocabulaires gpt2."""
    imprimables = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    table, suivant = {}, 0
    for o in range(256):
        if o in imprimables:
            table[o] = chr(o)
        else:
            table[o] = chr(256 + suivant)
            suivant += 1
    ordre = imprimables + [o for o in range(256) if o not in imprimables]
    return table, [table[o] for o in ordre]


def _apprendre_bpe(morceaux: list[tuple[str, ...]], nb: int) -> list[tuple[str, str]]:
    """Fusions BPE apprises sur des morceaux (suites de symboles) : la paire la plus fréquente d'abord, déterministe."""
    compte = Counter(morceaux)
    mots = {m: list(m) for m in compte}
    fusions: list[tuple[str, str]] = []
    while len(fusions) < nb:
        paires: Counter = Counter()
        for m, n in compte.items():
            s = mots[m]
            for i in range(len(s) - 1):
                paires[s[i], s[i + 1]] += n
        if not paires:
            break
        a, b = min(paires, key=lambda p: (-paires[p], p))
        fusions.append((a, b))
        for m, s in mots.items():
            nouveau, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    nouveau.append(a + b)
                    i += 2
                else:
                    nouveau.append(s[i])
                    i += 1
            mots[m] = nouveau
    return fusions


def _ajouter(vocab: Vocab, jetons: Iterable[str], type_j: int = NORMAL) -> None:
    vus = set(vocab.jetons)
    for j in jetons:
        if j not in vus:
            vocab.jetons.append(j)
            vocab.types.append(type_j)
            vus.add(j)


def vocab_gpt2(speciaux: list[tuple[str, int]], nb_fusions: int = 200, inutilises: int = 0) -> Vocab:
    """BPE par octets : 256 octets (ordre de GPT-2), jetons des fusions, spéciaux du vrai modèle, puis bourrage."""
    table, base = _ordre_octets()
    decoupe = regex.compile(PRE_DECOUPAGE["qwen35"])
    morceaux = [tuple(table[o] for o in m.encode("utf-8")) for m in decoupe.findall(TEXTE)]
    fusions = _apprendre_bpe(morceaux, nb_fusions)
    vocab = Vocab(list(base), [NORMAL] * len(base), [f"{a} {b}" for a, b in fusions])
    _ajouter(vocab, (a + b for a, b in fusions))
    for jeton, type_j in speciaux:
        vocab.jetons.append(jeton)
        vocab.types.append(type_j)
    for _ in range(inutilises):
        vocab.jetons.append(f"[PAD{len(vocab.jetons)}]")
        vocab.types.append(INUTILISE)
    return vocab


def vocab_gemma4(nb_fusions: int = 200) -> Vocab:
    """Disposition du vocabulaire de Gemma 4 : spéciaux aux mêmes numéros (0 à 106), 256 jetons d'octets « <0xNN> »,
    pièces de type SentencePiece (« ▁ » pour l'espace) et leurs fusions, puis les jetons d'image, d'audio, de vidéo."""
    places = {0: ("<pad>", CONTROLE), 1: ("<eos>", CONTROLE), 2: ("<bos>", CONTROLE), 3: ("<unk>", CONTROLE),
              4: ("<mask>", CONTROLE), 5: ("[multimodal]", NORMAL), 46: ("<|tool>", CONTROLE),
              47: ("<tool|>", CONTROLE), 48: ("<|tool_call>", UTILISATEUR), 49: ("<tool_call|>", UTILISATEUR),
              50: ("<|tool_response>", UTILISATEUR), 51: ("<tool_response|>", UTILISATEUR),
              52: ('<|"|>', UTILISATEUR), 98: ("<|think|>", CONTROLE), 100: ("<|channel>", UTILISATEUR),
              101: ("<channel|>", UTILISATEUR), 105: ("<|turn>", CONTROLE), 106: ("<turn|>", CONTROLE)}
    vocab, inutilise = Vocab([], []), 0
    for i in range(107):
        jeton, type_j = places.get(i, (f"<unused{inutilise}>", NORMAL))
        inutilise += i not in places
        vocab.jetons.append(jeton)
        vocab.types.append(type_j)
    for o in range(256):
        vocab.jetons.append(f"<0x{o:02X}>")
        vocab.types.append(OCTET)
    texte = TEXTE.replace(" ", "▁")
    morceaux = [tuple(m) for m in regex.findall(r"▁?[^▁\n]+|\n+|▁+", texte)]
    _ajouter(vocab, sorted(set(texte)))
    fusions = _apprendre_bpe(morceaux, nb_fusions)
    _ajouter(vocab, (a + b for a, b in fusions))
    vocab.fusions = [f"{a} {b}" for a, b in fusions]
    for jeton in ("<|image>", "<|audio>", "<|image|>", "<|audio|>", "<image|>", "<audio|>", "<|video|>"):
        vocab.jetons.append(jeton)
        vocab.types.append(CONTROLE)
    vocab.scores = [-1000.0] * len(vocab.jetons)
    return vocab


def vocab_gemma3(nb_fusions: int = 200) -> Vocab:
    """Disposition du vocabulaire de Gemma 3 (SentencePiece, tokenizer.ggml.model « llama ») : spéciaux aux mêmes
    numéros (<pad> 0, <eos> 1, <bos> 2, <unk> 3, <mask> 4, <start_of_turn> 105, <end_of_turn> 106), 256 jetons
    d'octets « <0xNN> », puis des pièces « ▁mot » avec leurs scores (les pièces d'une fusion apprise tôt ont un meilleur
    score ; les caractères seuls viennent après), sans tokenizer.ggml.merges, et les jetons d'image à la fin."""
    places = {0: ("<pad>", CONTROLE), 1: ("<eos>", CONTROLE), 2: ("<bos>", CONTROLE), 3: ("<unk>", INCONNU),
              4: ("<mask>", UTILISATEUR), 5: ("[multimodal]", NORMAL), 105: ("<start_of_turn>", CONTROLE),
              106: ("<end_of_turn>", CONTROLE)}           # contrôle, comme dans les vrais GGUF
    vocab, inutilise = Vocab([], []), 0
    for i in range(107):
        jeton, type_j = places.get(i, (f"<unused{inutilise}>", UTILISATEUR))
        inutilise += i not in places
        vocab.jetons.append(jeton)
        vocab.types.append(type_j)
    for o in range(256):
        vocab.jetons.append(f"<0x{o:02X}>")
        vocab.types.append(OCTET)
    scores = [0.0] * len(vocab.jetons)
    texte = TEXTE.replace(" ", "▁")
    morceaux = [tuple(m) for m in regex.findall(r"▁?[^▁\n]+|\n+|▁+", texte)]
    fusions = _apprendre_bpe(morceaux, nb_fusions)
    pieces = list(dict.fromkeys(a + b for a, b in fusions))
    caracteres = [c for c in sorted(set(texte)) if c not in pieces]
    avant = len(vocab.jetons)
    _ajouter(vocab, pieces + caracteres)
    scores += [-float(k) for k in range(len(vocab.jetons) - avant)]
    for jeton in ("<start_of_image>", "<end_of_image>", "<image_soft_token>"):
        vocab.jetons.append(jeton)
        vocab.types.append(UTILISATEUR)
        scores.append(0.0)
    vocab.scores = scores
    return vocab


def vocab_bert() -> Vocab:
    """WordPiece rangé comme llama.cpp le convertit : [PAD], [unusedN], [UNK] (100), [CLS], [SEP], [MASK], puis les
    pièces : « ▁x » en début de mot, « x » à l'intérieur (l'ancien « ##x »)."""
    jetons = ["[PAD]"] + [f"[unused{k}]" for k in range(99)] + ["[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    jetons += [f"[unused{k}]" for k in range(99, 104)]
    vocab = Vocab(jetons, [CONTROLE if j in ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]") else NORMAL
                           for j in jetons])
    mots = regex.findall(r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]", TEXTE.lower())
    lettres = sorted(set("".join(mots)))
    _ajouter(vocab, ("▁" + c for c in lettres))
    _ajouter(vocab, lettres)
    _ajouter(vocab, ("▁" + m for m in mots if len(m) > 1))
    _ajouter(vocab, (m[-k:] for m in mots for k in (2, 3) if len(m) > k + 1))
    vocab.scores = [-1000.0] * len(vocab.jetons)
    return vocab


# Jetons spéciaux des vrais modèles, dans leur ordre (type 3 : contrôle, 4 : défini par l'utilisateur)
QWEN2_SPECIAUX = [(j, CONTROLE) for j in (
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>",
    "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
    "<|image_pad|>", "<|video_pad|>")] + [("<tool_call>", UTILISATEUR), ("</tool_call>", UTILISATEUR)] + [
    (j, CONTROLE) for j in ("<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>",
                            "<|file_sep|>")]
QWEN3_SPECIAUX = QWEN2_SPECIAUX + [(j, UTILISATEUR) for j in ("<tool_response>", "</tool_response>", "<think>",
                                                              "</think>")]
QWEN35_SPECIAUX = QWEN3_SPECIAUX + [(j, CONTROLE) for j in (
    "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>",
    "<|audio_pad|>")]
LLAMA3_SPECIAUX = [(j, CONTROLE) for j in (
    "<|begin_of_text|>", "<|end_of_text|>", "<|reserved_special_token_0|>", "<|reserved_special_token_1|>",
    "<|finetune_right_pad_id|>", "<|reserved_special_token_2|>", "<|start_header_id|>", "<|end_header_id|>",
    "<|eom_id|>", "<|eot_id|>", "<|python_tag|>", *(f"<|reserved_special_token_{k}|>" for k in range(3, 8)))]
_INKLING2_NOMMES = {199998: "<|unused|>", 199999: "<|endoftext|>", 200000: "<|message_user|>",
                    200001: "<|message_model|>", 200002: "<|message_system|>", 200003: "<|message_tool|>",
                    200004: "<|content_text|>", 200005: "<|content_image|>", 200006: "<|content_model_end_sampling|>",
                    200008: "<|content_thinking|>", 200010: "<|end_message|>", 200022: "<|content_tool_error|>",
                    200024: "<|content_xml|>", 200028: "<|begin_of_text|>", 200049: "<|content_invoke_tool_json|>",
                    200057: "<|content_invoke_tool_text|>"}
INKLING2_SPECIAUX = [(_INKLING2_NOMMES.get(i, f"<|unused_{i}|>"), CONTROLE) for i in range(199998, 200058)]


# DeepSeek V4.1 : début, fin et vide aux mêmes numéros que dans l'ordre des tables (l'Engram compte sur le jeton 2)
DEEPSEEK_SPECIAUX = [("<｜begin▁of▁sentence｜>", CONTROLE), ("<｜end▁of▁sentence｜>", CONTROLE), ("<｜▁pad▁｜>", CONTROLE),
                     ("<｜User｜>", UTILISATEUR), ("<｜Assistant｜>", UTILISATEUR), ("<think>", UTILISATEUR),
                     ("</think>", UTILISATEUR), ("｜DSML｜", UTILISATEUR)]


# Vrais modèles de l'utilisateur (relevé du § 8) dont une miniature reprend l'en-tête : seul leur gabarit de discussion
# est relu, dans l'en-tête, quand ils sont sur la machine. qwen3 et qwen3moe : aucun.
BLOBS = Path(os.environ.get("OLLAMA_MODELS", "~/.ollama/models")).expanduser() / "blobs"
_FLASH_NEXT = Path("~/modeles-geants/flash-next-q2_0").expanduser()
VRAIS = {
    "llama": [BLOBS / "sha256-a83740b3417dcc247e31437fb3982a0424221d7656b9a5d5fb74276cc0729d38"],
    "qwen2": [BLOBS / "sha256-3f77a775700ba9f211e46a69538e15ab9324609e02c7bd395a994c5d1c4139f6"],
    "qwen35": [BLOBS / "sha256-ebbc66b45cf36bf47dc052d560337ff047a8b4eef851c8919d83d623703b6aa4"],
    "gemma4": [BLOBS / "sha256-59656d7494d6376ca97e9e20b64ea2e16cd97f12ec6d47bfccba91cb785b5134"],
    "gemma4-moe": [BLOBS / "sha256-3c13133469e431312fffb8b1d9c85ae42199e6bb5746ea1da84e8ddf2097d73c"],
    "inkling2_loop": [BLOBS / "sha256-36e99f1f56ca33cb356f19d7e3822938f65af1cde978ad13170238928d4c955f"],
    "nomic-bert": [BLOBS / "sha256-970aa74c0a90ef7482477cf803618e776e173c007bf957f635f1015bfcfef0e6"],
    "clip": [BLOBS / "sha256-c9a09064683620bea3d3bfed5d4462e1a97a7d2fff7e5045d6862a0a85eeb5b5"],
    "qwen4exp": [_FLASH_NEXT / f"Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-0000{k}-of-00002.gguf" for k in (1, 2)],
}


@lru_cache(maxsize=None)
def gabarit_du_vrai(cle: str) -> str | None:
    """tokenizer.chat_template du vrai modèle `cle` (VRAIS), lu dans son en-tête (lecture légère : ni tokeniseur ni
    poids), ou None s'il n'est pas sur la machine."""
    fichiers = VRAIS.get(cle)
    if not fichiers or not all(f.exists() for f in fichiers):
        return None
    try:
        g = ouvrir(fichiers[0], leger=True)
    except (OSError, ValueError):
        return None
    g.fermer()
    return g.meta.get("tokenizer.chat_template")


# Gabarits minimaux écrits pour la fabrique : la structure des jetons de chaque famille, rien de plus. Variables
# comprises (celles que gabarit.py transmet) : messages, tools, add_generation_prompt, enable_thinking, bos_token.
_CHATML = r"""{%- macro tour(role, texte) -%}{{ '<|im_start|>' ~ role ~ '\n' ~ texte ~ '<|im_end|>\n' }}{%- endmacro -%}
{%- set debut = 1 if messages and messages[0].role == 'system' else 0 -%}
{%- if tools -%}
  {%- set liste = namespace(texte=(messages[0].content ~ '\n\n' if debut else '') ~ 'Outils :\n<tools>') -%}
  {%- for outil in tools -%}{%- set liste.texte = liste.texte ~ '\n' ~ (outil | tojson) -%}{%- endfor -%}
  {{- tour('system', liste.texte ~ '\n</tools>\nAppel : <tool_call>{"name": …, "arguments": …}</tool_call>') -}}
{%- elif debut -%}
  {{- tour('system', messages[0].content) -}}
{%- endif -%}
{%- for m in messages[debut:] -%}
  {%- if m.role == 'tool' -%}
    {{- tour('user', '<tool_response>\n' ~ m.content ~ '\n</tool_response>') -}}
  {%- elif m.role == 'assistant' -%}
    {%- set reponse = namespace(texte='') -%}
    {%- if reflexion and m.reasoning_content -%}
      {%- set reponse.texte = '<think>\n' ~ m.reasoning_content ~ '\n</think>\n\n' -%}
    {%- endif -%}
    {%- set reponse.texte = reponse.texte ~ (m.content or '') -%}
    {%- for appel in m.tool_calls or [] -%}
      {%- set f = appel.function or appel -%}
      {%- set reponse.texte = reponse.texte ~ '\n<tool_call>\n' ~ ({'name': f.name, 'arguments': f.arguments} | tojson)
          ~ '\n</tool_call>' -%}
    {%- endfor -%}
    {{- tour('assistant', reponse.texte) -}}
  {%- else -%}
    {{- tour(m.role, m.content) -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<|im_start|>assistant\n' -}}
  {%- if reflexion and enable_thinking is defined and not enable_thinking -%}
    {{- '<think>\n\n</think>\n\n' -}}
  {%- endif -%}
{%- endif -%}"""

_LLAMA3 = r"""{%- macro tete(role) -%}{{ '<|start_header_id|>' ~ role ~ '<|end_header_id|>\n\n' }}{%- endmacro -%}
{{- bos_token -}}
{%- set debut = 1 if messages and messages[0].role == 'system' else 0 -%}
{%- if debut or tools -%}
  {{- tete('system') ~ (messages[0].content if debut else '') -}}
  {%- for outil in tools or [] -%}{{- '\nOutil : ' ~ (outil | tojson) -}}{%- endfor -%}
  {{- '<|eot_id|>' -}}
{%- endif -%}
{%- for m in messages[debut:] -%}
  {%- if m.role == 'tool' -%}
    {{- tete('ipython') ~ m.content ~ '<|eot_id|>' -}}
  {%- elif m.role == 'assistant' and m.tool_calls -%}
    {{- tete('assistant') -}}
    {%- for appel in m.tool_calls -%}
      {%- set f = appel.function or appel -%}
      {{- '<|python_tag|>' ~ ({'name': f.name, 'parameters': f.arguments} | tojson) -}}
    {%- endfor -%}
    {{- '<|eom_id|>' -}}
  {%- else -%}
    {{- tete(m.role) ~ (m.content or '') ~ '<|eot_id|>' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- tete('assistant') -}}{%- endif -%}"""

_GEMMA4 = r"""{{- bos_token -}}
{%- set debut = 1 if messages and messages[0].role == 'system' else 0 -%}
{%- set reflechir = enable_thinking is defined and enable_thinking -%}
{%- if debut or tools or reflechir -%}
  {{- '<|turn>system\n' ~ ('<|think|>' if reflechir else '') ~ (messages[0].content if debut else '') -}}
  {%- for outil in tools or [] -%}{{- '<|tool>' ~ (outil | tojson) ~ '<tool|>' -}}{%- endfor -%}
  {{- '<turn|>\n' -}}
{%- endif -%}
{%- for m in messages[debut:] -%}
  {%- if m.role == 'tool' -%}
    {{- '<|turn>user\n<|tool_response>' ~ m.content ~ '<tool_response|><turn|>\n' -}}
  {%- else -%}
    {{- '<|turn>' ~ ('model' if m.role == 'assistant' else m.role) ~ '\n' -}}
    {%- if m.reasoning_content -%}{{- '<|channel>' ~ m.reasoning_content ~ '<channel|>' -}}{%- endif -%}
    {{- m.content or '' -}}
    {%- for appel in m.tool_calls or [] -%}
      {%- set f = appel.function or appel -%}
      {{- '<|tool_call>' ~ ({'name': f.name, 'arguments': f.arguments} | tojson) ~ '<tool_call|>' -}}
    {%- endfor -%}
    {{- '<turn|>\n' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|turn>model\n' -}}{%- endif -%}"""

# Gemma 3 : pas de rôle système (son texte ouvre le premier tour de l'utilisateur), rôles « user » et « model »
_GEMMA3 = r"""{{- bos_token -}}
{%- set debut = 1 if messages and messages[0].role == 'system' else 0 -%}
{%- for m in messages[debut:] -%}
  {{- '<start_of_turn>' ~ ('model' if m.role == 'assistant' else 'user') ~ '\n' -}}
  {%- if loop.first and debut -%}{{- messages[0].content ~ '\n\n' -}}{%- endif -%}
  {{- (m.content or '') ~ '<end_of_turn>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<start_of_turn>model\n' -}}{%- endif -%}"""

_INKLING2 = r"""{%- macro message(genre, texte) -%}
  {{- '<|message_' ~ genre ~ '|>' ~ texte ~ '<|end_message|>' -}}
{%- endmacro -%}
{%- set debut = 1 if messages and messages[0].role == 'system' else 0 -%}
{%- if debut or tools -%}
  {%- set liste = namespace(texte='<|content_text|>' ~ (messages[0].content if debut else '')) -%}
  {%- for outil in tools or [] -%}{%- set liste.texte = liste.texte ~ '\n' ~ (outil | tojson) -%}{%- endfor -%}
  {{- message('system', liste.texte) -}}
{%- endif -%}
{%- for m in messages[debut:] -%}
  {%- if m.role == 'assistant' -%}
    {%- set reponse = namespace(texte='') -%}
    {%- if m.reasoning_content -%}{%- set reponse.texte = '<|content_thinking|>' ~ m.reasoning_content -%}{%- endif -%}
    {%- if m.content -%}{%- set reponse.texte = reponse.texte ~ '<|content_text|>' ~ m.content -%}{%- endif -%}
    {%- for appel in m.tool_calls or [] -%}
      {%- set f = appel.function or appel -%}
      {%- set reponse.texte = reponse.texte ~ '<|content_invoke_tool_json|>'
          ~ ({'name': f.name, 'arguments': f.arguments} | tojson) -%}
    {%- endfor -%}
    {{- message('model', reponse.texte) -}}
  {%- else -%}
    {{- message(m.role, '<|content_text|>' ~ m.content) -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|message_model|>' -}}{%- endif -%}"""

_DEEPSEEK41 = r"""{{- bos_token -}}
{%- for m in messages -%}
  {%- if m.role == 'system' -%}{{- m.content -}}
  {%- elif m.role == 'assistant' -%}
    {{- '<｜Assistant｜>' ~ ('<think>' ~ m.reasoning_content if m.reasoning_content else '') ~ '</think>' ~ (m.content or '') -}}
    {{- '<｜end▁of▁sentence｜>' -}}
  {%- elif m.role == 'tool' -%}{{- '<｜User｜><tool_result>' ~ m.content ~ '</tool_result>' -}}
  {%- else -%}{{- '<｜User｜>' ~ m.content -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<｜Assistant｜>' ~ ('<think>' if enable_thinking is not defined or enable_thinking else '</think>') -}}
{%- endif -%}"""

GABARITS_MAISON = {
    "llama": _LLAMA3,
    "qwen2": "{%- set reflexion = false -%}\n" + _CHATML,
    **{cle: "{%- set reflexion = true -%}\n" + _CHATML for cle in ("qwen3", "qwen35", "qwen4exp")},
    "gemma4": _GEMMA4,
    "gemma4-moe": _GEMMA4,
    "gemma3": _GEMMA3,
    "inkling2_loop": _INKLING2,
    "deepseek41": _DEEPSEEK41,
}


def gabarit_pour(cle: str, choix: str | None = None) -> tuple[str, str]:
    """(gabarit, source) de la famille `cle` : choix=None, celui du vrai modèle s'il est là, sinon le nôtre ;
    choix="maison", toujours le nôtre. source : chemin du vrai modèle, ou « maison »."""
    if choix not in (None, "maison"):
        raise ValueError(f"gabarit « {choix} » : None (le vrai s'il est là) ou « maison » attendu")
    vrai = gabarit_du_vrai(cle) if choix is None else None
    if vrai is not None:
        return vrai, str(VRAIS[cle][0])
    return GABARITS_MAISON[cle], "maison"


# ==================================================================================================================
# Architectures : clés typées et carte des tenseurs

class _Cles(dict):
    """Clés de l'en-tête, dans l'ordre d'écriture, avec leur type GGUF."""

    def u32(self, cle, v): self[cle] = Valeur(U32, int(v))
    def i32(self, cle, v): self[cle] = Valeur(I32, int(v))
    def f32(self, cle, v): self[cle] = Valeur(F32, float(v))
    def texte(self, cle, v): self[cle] = Valeur(CHAINE, str(v))
    def oui_non(self, cle, v): self[cle] = Valeur(BOOL, bool(v))
    def tab(self, cle, elements, vs): self[cle] = Valeur(TABLEAU, list(vs), elements)

    def gabarit(self, famille):
        """tokenizer.chat_template à sa place ; le texte est choisi par planifier (vrai modèle ou gabarit maison)."""
        self["tokenizer.chat_template"] = Valeur(CHAINE, "")
        self.famille_gabarit = famille


class _Carte(list):
    """Tenseurs d'une miniature, dans l'ordre du fichier : (nom, dims, format imposé ou None = formats demandés).
    valeurs : nom → contenu des tenseurs d'entiers, qui ne se tirent pas au hasard."""

    def __init__(self):
        super().__init__()
        self.valeurs: dict[str, np.ndarray] = {}

    def entiers(self, nom, valeurs):
        v = np.ascontiguousarray(valeurs, np.int64)
        self.f(nom, *reversed(v.shape), format="I64")
        self.valeurs[nom] = v.reshape(-1).view(np.uint8)

    def q(self, nom, *dims): self.append((nom, tuple(int(d) for d in dims), None))
    def f(self, nom, *dims, format="F32"): self.append((nom, tuple(int(d) for d in dims), format))


def _general(c: _Cles, arch: str, type_: str | None = "model", echantillonnage: dict | None = None) -> None:
    c.texte("general.architecture", arch)
    if type_:
        c.texte("general.type", type_)
    for cle, (type_v, v) in (echantillonnage or {}).items():
        c[f"general.sampling.{cle}"] = Valeur(type_v, v)
    c.texte("general.name", f"Miniature {arch} (poids aléatoires)")


def _tokeniseur_gpt2(c: _Cles, vocab: Vocab, pre: str, ids: dict[str, str]) -> None:
    c.texte("tokenizer.ggml.model", "gpt2")
    c.texte("tokenizer.ggml.pre", pre)
    c.tab("tokenizer.ggml.tokens", CHAINE, vocab.jetons)
    c.tab("tokenizer.ggml.token_type", I32, vocab.types)
    c.tab("tokenizer.ggml.merges", CHAINE, vocab.fusions)
    for cle, jeton in ids.items():
        c.u32(f"tokenizer.ggml.{cle}_token_id", vocab.id(jeton))


def _fin(c: _Cles) -> None:
    """general.quantization_version et general.file_type (ce dernier recalculé par planifier d'après les formats ;
    déjà posé plus haut, il garde sa place)."""
    c.u32("general.quantization_version", 2)
    c.u32("general.file_type", 0)


def _transformeur(arch: str, t: dict) -> tuple[_Cles, _Carte]:
    """llama, qwen2, qwen3 et qwen3moe : le transformeur classique (attention groupée, SwiGLU ou experts)."""
    E, F, H, Hkv, D, L = t["plongement"], t["ff"], t["tetes"], t["tetes_kv"], t["dim_tete"], t["couches"]
    moe = arch == "qwen3moe"
    c = _Cles()
    _general(c, arch)
    if arch == "llama":
        c.texte("general.size_label", "")
    c.u32(f"{arch}.block_count", L)
    c.u32(f"{arch}.context_length", t["contexte"])
    c.u32(f"{arch}.embedding_length", E)
    c.u32(f"{arch}.feed_forward_length", F)
    c.u32(f"{arch}.attention.head_count", H)
    c.u32(f"{arch}.attention.head_count_kv", Hkv)
    c.f32(f"{arch}.rope.freq_base", 500000.0 if arch == "llama" else 1000000.0)
    c.f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5 if arch == "llama" else 1e-6)
    if moe:
        c.u32(f"{arch}.expert_used_count", t["experts_actifs"])
    if arch != "qwen2":
        c.u32(f"{arch}.attention.key_length", D)
        c.u32(f"{arch}.attention.value_length", D)
    if moe:
        c.u32(f"{arch}.expert_count", t["experts"])
        c.u32(f"{arch}.expert_feed_forward_length", t["ff_expert"])
    if arch == "llama":
        vocab = vocab_gpt2(LLAMA3_SPECIAUX, t["fusions"])
        c.u32("llama.vocab_size", len(vocab.jetons))
        c.u32("llama.rope.dimension_count", D)
        _tokeniseur_gpt2(c, vocab, "llama-bpe", {"bos": "<|begin_of_text|>", "eos": "<|eot_id|>",
                                                  "padding": "<|eot_id|>"})
        c.gabarit("llama")
    else:
        c.u32("general.file_type", 0)                         # à sa place chez Qwen : avant le tokeniseur
        qwen3 = arch in ("qwen3", "qwen3moe")
        vocab = vocab_gpt2(QWEN3_SPECIAUX if qwen3 else QWEN2_SPECIAUX, t["fusions"], inutilises=3)
        _tokeniseur_gpt2(c, vocab, "qwen2", {"eos": "<|im_end|>", "padding": "<|endoftext|>" if qwen3 else "<|im_end|>",
                                             "bos": "<|endoftext|>"})
        c.oui_non("tokenizer.ggml.add_bos_token", False)
        c.gabarit("qwen3" if qwen3 else "qwen2")
    _fin(c)
    V = len(vocab.jetons)
    carte = _Carte()
    carte.q("token_embd.weight", E, V)
    if arch == "llama":
        carte.f("rope_freqs.weight", D // 2)
    for l in range(L):
        b = f"blk.{l}."
        carte.f(b + "attn_norm.weight", E)
        carte.q(b + "attn_q.weight", E, H * D)
        carte.q(b + "attn_k.weight", E, Hkv * D)
        carte.q(b + "attn_v.weight", E, Hkv * D)
        if arch == "qwen2":
            carte.f(b + "attn_q.bias", H * D)
            carte.f(b + "attn_k.bias", Hkv * D)
            carte.f(b + "attn_v.bias", Hkv * D)
        if arch in ("qwen3", "qwen3moe"):
            carte.f(b + "attn_q_norm.weight", D)
            carte.f(b + "attn_k_norm.weight", D)
        carte.q(b + "attn_output.weight", H * D, E)
        carte.f(b + "ffn_norm.weight", E)
        if moe:
            N, Fe = t["experts"], t["ff_expert"]
            carte.f(b + "ffn_gate_inp.weight", E, N)
            carte.q(b + "ffn_gate_exps.weight", E, Fe, N)
            carte.q(b + "ffn_up_exps.weight", E, Fe, N)
            carte.q(b + "ffn_down_exps.weight", Fe, E, N)
        else:
            carte.q(b + "ffn_gate.weight", E, F)
            carte.q(b + "ffn_up.weight", E, F)
            carte.q(b + "ffn_down.weight", F, E)
    carte.f("output_norm.weight", E)
    carte.q("output.weight", E, V)
    return c, carte


def _sections_rope(dim_rope: int) -> list[int]:
    """Sections du RoPE multiple de Qwen3.8 ([11, 11, 10, 0] pour 64 dimensions tournées), à l'échelle."""
    n = dim_rope // 2
    a = round(n * 11 / 32)
    return [a, a, n - 2 * a, 0]


def _qwen35(t: dict) -> tuple[_Cles, _Carte]:
    """qwen35 (Qwen3.8 27B et 9B) : GDN sur 3 couches sur 4, attention complète (avec porte) sur la 4e, couche MTP
    (nextn) en dernier, à attention complète."""
    E, F, H, Hkv, D = t["plongement"], t["ff"], t["tetes"], t["tetes_kv"], t["dim_tete"]
    S, G, R, K, intervalle = t["etat"], t["groupes"], t["rangs"], t["noyau"], t["intervalle"]
    I = t["interieur"] or R * S
    L, mtp = t["couches"], t["mtp"]
    vocab = vocab_gpt2(QWEN35_SPECIAUX, t["fusions"], inutilises=3)
    c = _Cles()
    _general(c, "qwen35", echantillonnage={"top_k": (I32, 20), "top_p": (F32, 0.95), "temp": (F32, 1.0)})
    c.texte("general.size_label", "")
    a = "qwen35."
    c.u32(a + "block_count", L + mtp)
    c.u32(a + "context_length", t["contexte"])
    c.u32(a + "embedding_length", E)
    c.u32(a + "feed_forward_length", F)
    c.u32(a + "attention.head_count", H)
    c.u32(a + "attention.head_count_kv", Hkv)
    c.tab(a + "rope.dimension_sections", I32, _sections_rope(D // 4))
    c.f32(a + "rope.freq_base", 10000000.0)
    c.f32(a + "attention.layer_norm_rms_epsilon", 1e-6)
    c.u32(a + "attention.key_length", D)
    c.u32(a + "attention.value_length", D)
    c.u32(a + "nextn_predict_layers", mtp)
    c.u32(a + "ssm.conv_kernel", K)
    c.u32(a + "ssm.state_size", S)
    c.u32(a + "ssm.group_count", G)
    c.u32(a + "ssm.time_step_rank", R)
    c.u32(a + "ssm.inner_size", I)
    c.u32(a + "full_attention_interval", intervalle)
    c.u32(a + "rope.dimension_count", D // 4)
    _tokeniseur_gpt2(c, vocab, "qwen35", {"eos": "<|im_end|>", "padding": "<|vision_pad|>", "bos": "<|endoftext|>"})
    _fin(c)
    c.gabarit("qwen35")
    V = len(vocab.jetons)
    carte = _Carte()
    carte.q("token_embd.weight", E, V)
    for l in range(L + mtp):
        b = f"blk.{l}."
        carte.f(b + "attn_norm.weight", E)
        if l < L and (l + 1) % intervalle:                    # GDN (gated delta net)
            carte.q(b + "attn_qkv.weight", E, 2 * G * S + I)
            carte.q(b + "attn_gate.weight", E, I)
            carte.f(b + "ssm_a", R)
            carte.q(b + "ssm_alpha.weight", E, R)
            carte.q(b + "ssm_beta.weight", E, R)
            carte.f(b + "ssm_conv1d.weight", K, 2 * G * S + I)
            carte.f(b + "ssm_dt.bias", R)
            carte.f(b + "ssm_norm.weight", S)
            carte.q(b + "ssm_out.weight", I, E)
        else:                                                  # attention complète : requête et porte, normes q/k
            carte.q(b + "attn_q.weight", E, 2 * H * D)
            carte.q(b + "attn_k.weight", E, Hkv * D)
            carte.q(b + "attn_v.weight", E, Hkv * D)
            carte.f(b + "attn_q_norm.weight", D)
            carte.f(b + "attn_k_norm.weight", D)
            carte.q(b + "attn_output.weight", H * D, E)
        carte.f(b + "post_attention_norm.weight", E)
        carte.q(b + "ffn_gate.weight", E, F)
        carte.q(b + "ffn_up.weight", E, F)
        carte.q(b + "ffn_down.weight", F, E)
        if l >= L:                                             # couche de prédiction multi-jetons
            carte.q(b + "nextn.eh_proj.weight", 2 * E, E)
            carte.f(b + "nextn.enorm.weight", E)
            carte.f(b + "nextn.hnorm.weight", E)
            carte.f(b + "nextn.shared_head_norm.weight", E)
    carte.f("output_norm.weight", E)
    carte.q("output.weight", E, V)
    return c, carte


def _qwen35moe(t: dict) -> tuple[_Cles, _Carte]:
    """qwen35moe (Qwen3.5-397B-A17B, lot G1) : le mélangeur de qwen35 (GDN sur 3 couches sur 4, attention complète à
    porte sur la 4e), et à la place du FFN un bloc d'experts (routeur F32, experts ffn_*_exps, expert partagé
    ffn_*_shexp sous porte sigmoïde ffn_gate_inp_shexp). Les experts ont les formats du vrai modèle (formats_experts :
    porte, haut, bas ; bas en IQ3_S sur les couches de couches_bas_iq3, comme 4 couches sur 60 du vrai) : il faut alors
    plongement et ff_expert multiples de 256."""
    E, H, Hkv, D = t["plongement"], t["tetes"], t["tetes_kv"], t["dim_tete"]
    S, G, R, K, intervalle = t["etat"], t["groupes"], t["rangs"], t["noyau"], t["intervalle"]
    I = t["interieur"] or R * S
    L, N, k, Fe, Fs = t["couches"], t["experts"], t["experts_actifs"], t["ff_expert"], t["ff_partage"]
    fg, fu, fd = t["formats_experts"]
    vocab = vocab_gpt2(QWEN35_SPECIAUX, t["fusions"], inutilises=3)
    c = _Cles()
    _general(c, "qwen35moe", echantillonnage={"top_k": (I32, 20), "top_p": (F32, 0.95), "temp": (F32, 0.6)})
    c.texte("general.size_label", "")
    a = "qwen35moe."
    c.u32(a + "block_count", L)
    c.u32(a + "context_length", t["contexte"])
    c.u32(a + "embedding_length", E)
    c.u32(a + "attention.head_count", H)
    c.u32(a + "attention.head_count_kv", Hkv)
    c.tab(a + "rope.dimension_sections", I32, _sections_rope(D // 4))
    c.f32(a + "rope.freq_base", 10000000.0)
    c.f32(a + "attention.layer_norm_rms_epsilon", 1e-6)
    c.u32(a + "expert_count", N)
    c.u32(a + "expert_used_count", k)
    c.u32(a + "attention.key_length", D)
    c.u32(a + "attention.value_length", D)
    c.u32(a + "expert_feed_forward_length", Fe)
    c.u32(a + "expert_shared_feed_forward_length", Fs)
    c.u32(a + "ssm.conv_kernel", K)
    c.u32(a + "ssm.state_size", S)
    c.u32(a + "ssm.group_count", G)
    c.u32(a + "ssm.time_step_rank", R)
    c.u32(a + "ssm.inner_size", I)
    c.u32(a + "full_attention_interval", intervalle)
    c.u32(a + "rope.dimension_count", D // 4)
    _tokeniseur_gpt2(c, vocab, "qwen35", {"eos": "<|im_end|>", "padding": "<|vision_pad|>", "bos": "<|endoftext|>"})
    _fin(c)
    c.gabarit("qwen35")
    V = len(vocab.jetons)
    carte = _Carte()
    carte.q("output.weight", E, V)
    carte.f("output_norm.weight", E)
    carte.q("token_embd.weight", E, V)
    for l in range(L):
        b = f"blk.{l}."
        carte.f(b + "attn_norm.weight", E)
        if (l + 1) % intervalle:                               # GDN (gated delta net)
            carte.q(b + "attn_gate.weight", E, I)
            carte.q(b + "attn_qkv.weight", E, 2 * G * S + I)
            carte.f(b + "ssm_a", R)
            carte.q(b + "ssm_alpha.weight", E, R)
            carte.q(b + "ssm_beta.weight", E, R)
            carte.f(b + "ssm_conv1d.weight", K, 2 * G * S + I)
            carte.f(b + "ssm_dt.bias", R)
            carte.f(b + "ssm_norm.weight", S)
            carte.q(b + "ssm_out.weight", I, E)
        else:                                                  # attention complète : requête et porte, normes q/k
            carte.q(b + "attn_k.weight", E, Hkv * D)
            carte.f(b + "attn_k_norm.weight", D)
            carte.q(b + "attn_output.weight", H * D, E)
            carte.q(b + "attn_q.weight", E, 2 * H * D)
            carte.f(b + "attn_q_norm.weight", D)
            carte.q(b + "attn_v.weight", E, Hkv * D)
        carte.f(b + "ffn_down_exps.weight", Fe, E, N, format="IQ3_S" if l in t["couches_bas_iq3"] else fd)
        carte.q(b + "ffn_down_shexp.weight", Fs, E)
        carte.f(b + "ffn_gate_exps.weight", E, Fe, N, format=fg)
        carte.f(b + "ffn_gate_inp.weight", E, N)
        carte.f(b + "ffn_gate_inp_shexp.weight", E)
        carte.q(b + "ffn_gate_shexp.weight", E, Fs)
        carte.f(b + "ffn_up_exps.weight", E, Fe, N, format=fu)
        carte.q(b + "ffn_up_shexp.weight", E, Fs)
        carte.f(b + "post_attention_norm.weight", E)
    return c, carte


def _gemma4(t: dict) -> tuple[_Cles, _Carte]:
    """gemma4, dense (12B) ou à experts (26B-A4B, experts > 0) : 5 couches à fenêtre glissante pour 1 globale ; les
    couches globales ont des têtes plus larges et pas de attn_v (les valeurs sont les clés) ; sortie liée aux
    plongements (pas de output.weight)."""
    E, F, H, L, motif = t["plongement"], t["ff"], t["tetes"], t["couches"], t["motif"]
    Dg, Ds, N = t["dim_tete"], t["dim_tete_swa"], t["experts"]
    fenetre = [(l + 1) % motif != 0 for l in range(L)]
    kv = [t["tetes_kv"] if f else t["tetes_kv_global"] for f in fenetre]
    vocab = vocab_gemma4(t["fusions"])
    c = _Cles()
    _general(c, "gemma4")
    c.texte("general.size_label", "")
    a = "gemma4."
    c.u32(a + "block_count", L)
    c.u32(a + "context_length", t["contexte"])
    c.u32(a + "embedding_length", E)
    c.u32(a + "feed_forward_length", F)
    c.u32(a + "attention.head_count", H)
    c.tab(a + "attention.head_count_kv", I32, kv)
    c.f32(a + "rope.freq_base", 1000000.0)
    c.f32(a + "rope.freq_base_swa", 10000.0)
    c.f32(a + "attention.layer_norm_rms_epsilon", 1e-6)
    if N:
        c.u32(a + "expert_count", N)
        c.u32(a + "expert_used_count", t["experts_actifs"])
    c.u32(a + "attention.key_length", Dg)
    c.u32(a + "attention.value_length", Dg)
    c.f32(a + "final_logit_softcapping", 30.0)
    c.u32(a + "attention.sliding_window", t["fenetre"])
    c.u32(a + "attention.shared_kv_layers", 0)
    c.u32(a + "embedding_length_per_layer_input", 0)
    c.tab(a + "attention.sliding_window_pattern", BOOL, fenetre)
    c.u32(a + "attention.key_length_swa", Ds)
    c.u32(a + "attention.value_length_swa", Ds)
    if N:
        c.u32(a + "expert_feed_forward_length", t["ff_expert"])
    c.u32(a + "rope.dimension_count", Dg)
    c.u32(a + "rope.dimension_count_swa", Ds)
    if not N:                                                  # 12B : fins d'image et d'audio jamais produites
        c.tab("tokenizer.ggml.suppress_tokens", I32, [vocab.id("<audio|>"), vocab.id("<image|>")])
    c.texte("tokenizer.ggml.model", "gemma4")
    c.tab("tokenizer.ggml.tokens", CHAINE, vocab.jetons)
    c.tab("tokenizer.ggml.scores", F32, vocab.scores)
    c.tab("tokenizer.ggml.token_type", I32, vocab.types)
    c.tab("tokenizer.ggml.merges", CHAINE, vocab.fusions)
    for cle, jeton in (("bos", "<bos>"), ("eos", "<eos>"), ("unknown", "<unk>"), ("padding", "<pad>"),
                       ("mask", "<mask>")):
        c.u32(f"tokenizer.ggml.{cle}_token_id", vocab.id(jeton))
    c.gabarit("gemma4-moe" if N else "gemma4")
    c.oui_non("tokenizer.ggml.add_space_prefix", False)
    c.oui_non("tokenizer.ggml.add_bos_token", True)
    _fin(c)
    carte = _Carte()
    carte.f("output_norm.weight", E)
    carte.f("rope_freqs.weight", Dg // 2)
    carte.q("token_embd.weight", E, len(vocab.jetons))
    for l in range(L):
        b, D = f"blk.{l}.", (Ds if fenetre[l] else Dg)
        carte.q(b + "attn_k.weight", E, kv[l] * D)
        carte.f(b + "attn_k_norm.weight", D)
        carte.f(b + "attn_norm.weight", E)
        carte.q(b + "attn_output.weight", H * D, E)
        carte.q(b + "attn_q.weight", E, H * D)
        carte.f(b + "attn_q_norm.weight", D)
        if fenetre[l]:
            carte.q(b + "attn_v.weight", E, kv[l] * D)
        carte.q(b + "ffn_down.weight", F, E)
        if N:
            Fe = t["ff_expert"]
            carte.f(b + "ffn_down_exps.scale", N)
            carte.q(b + "ffn_down_exps.weight", Fe, E, N)
        carte.q(b + "ffn_gate.weight", E, F)
        if N:
            carte.f(b + "ffn_gate_inp.scale", E)
            carte.f(b + "ffn_gate_inp.weight", E, N)
            carte.q(b + "ffn_gate_up_exps.weight", E, 2 * Fe, N)
        carte.f(b + "ffn_norm.weight", E)
        carte.q(b + "ffn_up.weight", E, F)
        carte.f(b + "layer_output_scale.weight", 1)
        carte.f(b + "post_attention_norm.weight", E)
        carte.f(b + "post_ffw_norm.weight", E)
        if N:
            carte.f(b + "post_ffw_norm_1.weight", E)
            carte.f(b + "post_ffw_norm_2.weight", E)
            carte.f(b + "pre_ffw_norm_2.weight", E)
    return c, carte


def _gemma3(t: dict) -> tuple[_Cles, _Carte]:
    """gemma3 (Gemma 3 270M, 1B, 4B, 12B, 27B ; texte) : les clés et tenseurs d'un GGUF converti par llama.cpp. Pas de
    clé de motif (llama.cpp le fixe : 5 couches à fenêtre glissante, puis 1 globale) ; têtes de largeur key_length
    (H·D ≠ E) ; normes q et k par tête et normes après l'attention et après le FFN ; sortie liée aux plongements ;
    echelle_rope > 0 : interpolation linéaire des couches globales (rope.scaling, Gemma 3 4B à 27B : facteur 8)."""
    E, F, H, Hkv, D, L = t["plongement"], t["ff"], t["tetes"], t["tetes_kv"], t["dim_tete"], t["couches"]
    vocab = vocab_gemma3(t["fusions"])
    c = _Cles()
    _general(c, "gemma3")
    c.texte("general.size_label", "")
    a = "gemma3."
    c.u32(a + "context_length", t["contexte"])
    c.u32(a + "embedding_length", E)
    c.u32(a + "block_count", L)
    c.u32(a + "feed_forward_length", F)
    c.u32(a + "attention.head_count", H)
    c.f32(a + "attention.layer_norm_rms_epsilon", 1e-6)
    c.u32(a + "attention.key_length", D)
    c.u32(a + "attention.value_length", D)
    c.u32("general.file_type", 0)                             # à sa place chez Gemma 3 : avant la RoPE
    c.f32(a + "rope.freq_base", 1000000.0)
    c.u32(a + "attention.sliding_window", t["fenetre"])
    c.u32(a + "attention.head_count_kv", Hkv)
    if t["echelle_rope"]:
        c.texte(a + "rope.scaling.type", "linear")
        c.f32(a + "rope.scaling.factor", float(t["echelle_rope"]))
    c.u32("general.quantization_version", 2)
    c.texte("tokenizer.ggml.model", "llama")
    c.texte("tokenizer.ggml.pre", "default")
    c.tab("tokenizer.ggml.tokens", CHAINE, vocab.jetons)
    c.tab("tokenizer.ggml.scores", F32, vocab.scores)
    c.tab("tokenizer.ggml.token_type", I32, vocab.types)
    for cle, jeton in (("bos", "<bos>"), ("eos", "<eos>"), ("unknown", "<unk>"), ("padding", "<pad>")):
        c.u32(f"tokenizer.ggml.{cle}_token_id", vocab.id(jeton))
    c.oui_non("tokenizer.ggml.add_bos_token", True)
    c.oui_non("tokenizer.ggml.add_eos_token", False)
    c.gabarit("gemma3")
    c.oui_non("tokenizer.ggml.add_space_prefix", False)
    carte = _Carte()
    carte.q("token_embd.weight", E, len(vocab.jetons))
    for l in range(L):
        b = f"blk.{l}."
        carte.q(b + "attn_k.weight", E, Hkv * D)
        carte.f(b + "attn_k_norm.weight", D)
        carte.f(b + "attn_norm.weight", E)
        carte.q(b + "attn_output.weight", H * D, E)
        carte.q(b + "attn_q.weight", E, H * D)
        carte.f(b + "attn_q_norm.weight", D)
        carte.q(b + "attn_v.weight", E, Hkv * D)
        carte.q(b + "ffn_down.weight", F, E)
        carte.q(b + "ffn_gate.weight", E, F)
        carte.f(b + "ffn_norm.weight", E)
        carte.q(b + "ffn_up.weight", E, F)
        carte.f(b + "post_attention_norm.weight", E)
        carte.f(b + "post_ffw_norm.weight", E)
    carte.f("output_norm.weight", E)
    return c, carte


def _inkling2_loop(t: dict) -> tuple[_Cles, _Carte]:
    """inkling2_loop (Inkling-2-Mini) : experts, couches bouclées [loop.start, loop.end), attention relative à fenêtre
    sur 5 couches sur 6 (la 6e, globale, a des normes d'entrée et des projections de convolution à la place de
    attn_norm), convolutions courtes, requêtes de résidu par blocs ; vocabulaire complété jusqu'à vocab_size."""
    E, H, Hkv, D, L = t["plongement"], t["tetes"], t["tetes_kv"], t["dim_tete"], t["couches"]
    N, Fe, motif, bloc = t["experts"], t["ff_expert"], t["motif"], t["bloc_residu"]
    debut, fin, Gr, Rl, Lc = t["boucle_debut"], t["boucle_fin"], t["rang_boucle"], t["relatif"], t["noyau"]
    fenetre = [(l + 1) % motif != 0 for l in range(L)]
    vocab = vocab_gpt2(INKLING2_SPECIAUX, t["fusions"])
    V = _arrondi(len(vocab.jetons), 64)
    c = _Cles()
    _general(c, "inkling2_loop", echantillonnage={"temp": (F32, 1.0)})
    c.texte("general.size_label", "")
    a = "inkling2_loop."
    c.u32(a + "block_count", L)
    c.u32(a + "context_length", t["contexte"])
    c.u32(a + "embedding_length", E)
    c.u32(a + "feed_forward_length", Fe)
    c.tab(a + "attention.head_count", I32, [H] * L)
    c.tab(a + "attention.head_count_kv", I32, [Hkv] * L)
    c.f32(a + "attention.layer_norm_rms_epsilon", 1e-6)
    c.u32(a + "expert_count", N)
    c.u32(a + "expert_used_count", t["experts_actifs"])
    c.u32(a + "attention.key_length", D)
    c.u32(a + "attention.value_length", D)
    c.u32(a + "loop.count", t["tours"])
    c.u32(a + "loop.start", debut)
    c.u32(a + "loop.end", fin)
    c.u32(a + "loop.gate_rank", Gr)
    c.u32(a + "vocab_size", V)
    c.u32(a + "vocab_size_unpadded", len(vocab.jetons))
    c.u32(a + "expert_feed_forward_length", Fe)
    c.u32(a + "attention.key_length_swa", D)
    c.u32(a + "attention.value_length_swa", D)
    c.u32(a + "rope.dimension_count", 0)
    c.u32(a + "attention.sliding_window", t["fenetre"])
    c.tab(a + "attention.sliding_window_pattern", BOOL, fenetre)
    c.u32(a + "shortconv.l_cache", Lc)
    c.f32(a + "expert_weights_scale", 8.0)
    c.f32(a + "activation.situ_beta", 4.0)
    c.f32(a + "activation.situ_linear_beta", 25.0)
    c.u32(a + "attn_res.block_size", bloc)
    c.f32(a + "final_logit_softcapping", 30.0)
    c.u32(a + "attention.relative_length", Rl)
    c.u32(a + "attention.relative_extent", t["fenetre"])
    c.f32(a + "attention.qk_clip", 22.627416610717773)
    c.f32(a + "attention.relative_clip", 8.0)
    c.u32(a + "attention.log_scale_floor", 8192)
    c.f32(a + "attention.log_scale_alpha", 0.1)
    _tokeniseur_gpt2(c, vocab, "inkling2", {"eos": "<|content_model_end_sampling|>", "padding": "<|endoftext|>",
                                            "eot": "<|content_model_end_sampling|>"})
    c.oui_non("tokenizer.ggml.add_bos_token", False)
    c.oui_non("tokenizer.ggml.add_eos_token", False)
    c.gabarit("inkling2_loop")
    c.oui_non("tokenizer.ggml.clean_spaces", False)
    _fin(c)
    c.oui_non(a + "loop.varying", False)
    carte = _Carte()
    carte.q("output.weight", E, V)
    carte.f("output_norm.weight", E)
    carte.f("output_res_query.weight", E)
    carte.q("token_embd.weight", E, V)
    carte.f("token_embd_norm.weight", E)
    for l in range(L):
        b = f"blk.{l}."
        carte.q(b + "attn_gate.weight", E, H * D)
        carte.q(b + "attn_k.weight", E, Hkv * D)
        carte.f(b + "attn_k_conv.weight", Lc, Hkv * D)
        if fenetre[l]:
            carte.f(b + "attn_norm.weight", E)
        else:                                                  # couche globale
            carte.q(b + "attn_k_conv_proj.weight", E, Lc * Hkv)
            carte.f(b + "attn_k_inp_norm.weight", E)
            carte.f(b + "attn_q_inp_norm.weight", E)
            carte.q(b + "attn_v_conv_proj.weight", E, Lc * Hkv)
            carte.f(b + "attn_v_inp_norm.weight", E)
        carte.q(b + "attn_output.weight", H * D, E)
        carte.f(b + "attn_post_conv.weight", Lc, E)
        carte.q(b + "attn_q.weight", E, H * D)
        carte.f(b + "attn_q_clip.weight", D, H)
        carte.q(b + "attn_rel.weight", E, H * Rl)
        carte.f(b + "attn_rel_bias.weight", Rl, t["fenetre"])
        carte.f(b + "attn_rel_clip.weight", Rl, H)
        if l:                                                  # requête de résidu : 3 colonnes en fin de bloc
            carte.f(b + "attn_res_query.weight", *((E, 3) if (l + 1) % bloc == 0 else (E,)))
        carte.q(b + "attn_sink_proj.weight", E, H)
        carte.q(b + "attn_v.weight", E, Hkv * D)
        carte.f(b + "attn_v_conv.weight", Lc, Hkv * D)
        carte.f(b + "exp_probs_b.bias", N)
        carte.q(b + "ffn_down_exps.weight", Fe, E, N)
        carte.f(b + "ffn_gate_inp.weight", E, N)
        carte.q(b + "ffn_gate_up_exps.weight", E, 2 * Fe, N)
        carte.f(b + "ffn_norm.weight", E)
        carte.f(b + "ffn_post_conv.weight", Lc, E)
        carte.f(b + "ffn_res_query.weight", E)
        if debut <= l < fin:                                   # couches bouclées : contrôleurs de chaque tour
            carte.f(b + "loop_msg_query.weight", E, 4)
            for x in ("q", "k", "ffn", "v"):
                carte.q(b + f"loop_{x}_ctrl_down.weight", 2 * E, Gr)
                carte.q(b + f"loop_{x}_ctrl_forget.weight", Gr, E)
                carte.q(b + f"loop_{x}_ctrl_gain.weight", Gr, E)
    return c, carte


def _qwen4exp(t: dict) -> tuple[_Cles, _Carte]:
    """qwen4exp (Qwen3.8-Flash-Next et CYBER-FROST) : hyper-connexions sur toutes les couches, experts et expert
    partagé, GDN ou attention complète avec indexeur (QSA) une couche sur `intervalle`, PLE sur certaines couches.
    Les dimensions imposées par le diagnostic (catalogue.DIMENSIONS) sont celles du vrai modèle : voir l'en-tête."""
    E, H, Hkv, D = t["plongement"], t["tetes"], t["tetes_kv"], t["dim_tete"]
    S, G, R, I, K = t["etat"], t["groupes"], t["rangs"], t["interieur"], t["noyau"]
    hc, rhc, Hi, Di = t["hc"], t["rang_hc"], t["tetes_index"], t["dim_index"]
    L, intervalle, N, Fe, Fs = t["couches"], t["intervalle"], t["experts"], t["ff_expert"], t["ff_partage"]
    ple = [l for l in t["couches_ple"] if l < L]
    tailles_ple = list(t["vocab_ple"])
    vocab = vocab_gpt2(QWEN35_SPECIAUX, t["fusions"], inutilises=3)
    c = _Cles()
    _general(c, "qwen4exp", echantillonnage={"top_k": (I32, 20), "top_p": (F32, 0.95), "temp": (F32, 1.0)})
    c.texte("general.size_label", "")
    a = "qwen4exp."
    c.u32(a + "block_count", L)
    c.u32(a + "context_length", t["contexte"])
    c.u32(a + "embedding_length", E)
    c.u32(a + "attention.head_count", H)
    c.u32(a + "attention.head_count_kv", Hkv)
    c.tab(a + "rope.dimension_sections", I32, [11, 11, 10, 0])
    c.f32(a + "rope.freq_base", 10000000.0)
    c.f32(a + "attention.layer_norm_rms_epsilon", 1e-6)
    c.u32(a + "expert_count", N)
    c.u32(a + "expert_used_count", t["experts_actifs"])
    c.u32(a + "attention.key_length", D)
    c.u32(a + "attention.value_length", D)
    c.u32(a + "expert_feed_forward_length", Fe)
    c.u32(a + "expert_shared_feed_forward_length", Fs)
    c.u32(a + "ssm.conv_kernel", K)
    c.u32(a + "ssm.state_size", S)
    c.u32(a + "ssm.group_count", G)
    c.u32(a + "ssm.time_step_rank", R)
    c.u32(a + "ssm.inner_size", I)
    c.u32(a + "full_attention_interval", intervalle)
    c.u32(a + "rope.dimension_count", 64)
    c.u32(a + "hyper_connection.count", hc)
    c.u32(a + "hyper_connection.low_rank", rhc)
    c.u32(a + "attention.indexer.head_count", Hi)
    c.u32(a + "attention.indexer.key_length", Di)
    c.u32(a + "attention.indexer.top_k", 64)
    c.tab(a + "attention.compress_ratios", I32, [0 if (l + 1) % intervalle else 4 for l in range(L)])
    c.tab(a + "ple.layers", I32, ple)
    c.u32(a + "ple.ngram_size", 3)
    c.u32(a + "ple.heads_per_ngram", len(tailles_ple) // 2)
    c.u32(a + "ple.conv_kernel", K)
    c.u32(a + "ple.eos_token_id", vocab.id("<|endoftext|>"))
    c.u32(a + "embedding_length_per_layer_input", t["dim_ple"])
    c.tab(a + "ple.layer_multipliers", U64, [23703573157769, 20109073645365, 8052911324071])
    c.tab(a + "ple.head_offsets", U64, [sum(tailles_ple[:k]) for k in range(len(tailles_ple))])
    c.tab(a + "ple.head_vocab_sizes", U64, tailles_ple)
    _tokeniseur_gpt2(c, vocab, "qwen35", {"eos": "<|im_end|>", "padding": "<|endoftext|>", "bos": "<|endoftext|>"})
    c.oui_non("tokenizer.ggml.add_bos_token", False)
    c.gabarit("qwen4exp")
    c.u32(a + "ple.image_token_id", vocab.id("<|image_pad|>"))
    _fin(c)
    carte = _Carte()
    carte.q("output.weight", E, len(vocab.jetons))
    carte.q("output_hc_down.weight", hc * E, rhc)
    carte.f("output_hc_norm.weight", hc * E)
    carte.q("output_hc_up.weight", rhc, hc * E)
    carte.q("token_embd.weight", E, len(vocab.jetons))
    for l in range(L):
        b = f"blk.{l}."
        if (l + 1) % intervalle:                               # GDN
            carte.q(b + "attn_gate.weight", E, I)
            carte.q(b + "attn_qkv.weight", E, 2 * G * S + I)
        carte.q(b + "ffn_down_exps.weight", Fe, E, N)
        carte.q(b + "ffn_down_shexp.weight", Fs, E)
        carte.q(b + "ffn_gate_exps.weight", E, Fe, N)
        carte.q(b + "ffn_gate_inp.weight", E, N)
        carte.f(b + "ffn_gate_inp_shexp.weight", E, format="BF16")
        carte.q(b + "ffn_gate_shexp.weight", E, Fs)
        carte.q(b + "ffn_up_exps.weight", E, Fe, N)
        carte.q(b + "ffn_up_shexp.weight", E, Fs)
        for x in ("attn", "ffn"):
            carte.q(b + f"hc_{x}_down.weight", hc * E, rhc)
            carte.q(b + f"hc_{x}_inject.weight", hc * E, hc)
            carte.f(b + f"hc_{x}_norm.weight", hc * E)
            carte.q(b + f"hc_{x}_up.weight", rhc, hc * E)
        if l in ple:
            carte.f(b + "ple_conv1d.weight", K, hc * E, format="F16")
            carte.q(b + "ple_key.weight", E, hc * E)
            carte.f(b + "ple_norm_conv.weight", hc * E)
            carte.f(b + "ple_norm_key.weight", hc * E)
            carte.f(b + "ple_norm_query.weight", hc * E)
            carte.q(b + "ple_value.weight", E, E)
        if (l + 1) % intervalle:
            carte.f(b + "ssm_a", R)
            carte.q(b + "ssm_alpha.weight", E, R)
            carte.q(b + "ssm_beta.weight", E, R)
            carte.f(b + "ssm_conv1d.weight", K, 2 * G * S + I)
            carte.f(b + "ssm_dt.bias", R)
            carte.f(b + "ssm_norm.weight", S)
            carte.q(b + "ssm_out.weight", I, E)
        else:                                                  # QSA : attention complète et son indexeur
            carte.q(b + "attn_k.weight", E, Hkv * D)
            carte.f(b + "attn_k_norm.weight", D)
            carte.q(b + "attn_output.weight", H * D, E)
            carte.q(b + "attn_q.weight", E, 2 * H * D)
            carte.f(b + "attn_q_norm.weight", D)
            carte.q(b + "attn_v.weight", E, Hkv * D)
            carte.f(b + "indexer.k_norm.weight", Di)
            carte.q(b + "indexer.k_proj.weight", E, Di)
            carte.f(b + "indexer.q_norm.weight", Di)
            carte.q(b + "indexer.q_proj.weight", E, Hi * Di)
    if ple:
        carte.q("per_layer_token_embd.weight", t["dim_ple"], sum(tailles_ple))
    return c, carte


def _premiers(n: int, depuis: int) -> list[int]:
    """Les n premiers nombres premiers à partir de `depuis`."""
    trouves = []
    while len(trouves) < n:
        if all(depuis % k for k in range(2, int(depuis ** 0.5) + 1)):
            trouves.append(depuis)
        depuis += 1
    return trouves


def _deepseek41(t: dict) -> tuple[_Cles, _Carte]:
    """deepseek41 (DeepSeek-V4.1-Flash) : quatre copies du flux, attention à une clé (fenêtre glissante et positions
    comprimées choisies par un indexeur), experts à notes √softplus, table Engram. `ratios` : compression de chaque
    couche (0, 2 ou 1) ; `sources`, `indexees` : les couches qui compriment, et celles qui choisissent ; `demi` : format des
    tenseurs que le vrai fichier garde en BF16."""
    E, H, D, Rp = t["plongement"], t["tetes"], t["dim_tete"], t["dim_rope"]
    G, Rq, Ro, Hi, Di = t["groupes"], t["rang_q"], t["rang_o"], t["tetes_index"], t["dim_index"]
    ratios, N, Fe = list(t["ratios"]), t["experts"], t["ff_expert"]
    L, hc, engram, te, de, ordre = len(ratios), 4, list(t["couches_engram"]), t["tetes_engram"], t["dim_engram"], 4
    vocab = vocab_gpt2(DEEPSEEK_SPECIAUX, t["fusions"], inutilises=3)
    V = len(vocab.jetons)
    c = _Cles()
    _general(c, "deepseek41", echantillonnage={"top_p": (F32, 0.95), "temp": (F32, 1.0)})
    a = "deepseek41."
    for cle, v in {
        "block_count": L, "context_length": t["contexte"], "embedding_length": E, "attention.head_count": H,
        "attention.head_count_kv": 1, "attention.key_length": D, "attention.value_length": D,
        "rope.dimension_count": Rp, "expert_count": N, "expert_used_count": t["experts_actifs"],
        "expert_shared_count": 1, "expert_feed_forward_length": Fe, "expert_gating_func": 4,
        "attention.q_lora_rank": Rq, "attention.output_group_count": G, "attention.output_lora_rank": Ro,
        "attention.sliding_window": t["fenetre"], "attention.indexer.head_count": Hi,
        "attention.indexer.key_length": Di, "attention.indexer.top_k": t["choisis"],
        "attention.candidate_block_size": t["bloc"], "attention.candidate_topk_blocks": t["blocs_candidats"],
        "attention.candidate_source_layer_id": t["candidate"], "hyper_connection.count": hc,
        "hyper_connection.sinkhorn_iterations": 20, "rope.scaling.original_context_length": 65536,
        "engram_head_dim": de, "engram_n_heads": te, "engram_max_ngram_size": ordre, "engram_vocab_size": 64,
        "engram_compressed_vocab_size": V // 2, "engram_pad_token_id": 2,
    }.items():
        c.u32(a + cle, v)
    for cle, v in {"rope.freq_base": 10000.0, "attention.compress_rope_freq_base": 160000.0, "rope.scaling.factor": 16.0,
                   "rope.scaling.yarn_beta_fast": 32.0, "rope.scaling.yarn_beta_slow": 1.0,
                   "attention.layer_norm_rms_epsilon": 1e-20, "expert_weights_scale": 1.5,
                   "hyper_connection.epsilon": 1e-6}.items():
        c.f32(a + cle, v)
    c.texte(a + "rope.scaling.type", "yarn")
    c.texte(a + "expert_scoring_func", "sqrtsoftplus")
    c.oui_non(a + "expert_weights_norm", True)
    c.oui_non(a + "engram.present", True)
    c.tab(a + "swiglu_clamp_exp", F32, [t["borne"]] * L)
    c.tab(a + "swiglu_clamp_shexp", F32, [t["borne"]] * L)
    c.tab(a + "attention.compress_ratios", I32, ratios + [0, 0, 0])
    c.tab(a + "kv_source_layer_ids", I32, list(t["sources"]))
    c.tab(a + "index_source_layer_ids", I32, list(t["indexees"]))
    c.tab(a + "engram.layer_ids", I32, engram)
    _tokeniseur_gpt2(c, vocab, "joyai-llm", {"bos": DEEPSEEK_SPECIAUX[0][0], "eos": DEEPSEEK_SPECIAUX[1][0],
                                             "padding": DEEPSEEK_SPECIAUX[1][0]})
    c.oui_non("tokenizer.ggml.add_bos_token", False)
    c.gabarit("deepseek41")
    _fin(c)
    carte = _Carte()
    carte.q("output.weight", E, V)
    carte.f("output_norm.weight", E)
    carte.q("token_embd.weight", E, V)
    n = len(engram)
    premiers = np.array(_premiers(n * (ordre - 1) * te, 53)).reshape(n, -1)
    if n:
        carte.entiers("engram_token_map.weight", np.arange(V) * 7 % (V // 2))
        carte.entiers("engram_multipliers.weight", np.arange(1, n * ordre + 1).reshape(n, ordre) * 0x3779B97F4A7C15 // (n * ordre) | 1)
        carte.entiers("engram_primes.weight", premiers)
        carte.entiers("engram_offsets.weight", np.cumsum(premiers, axis=1) - premiers)
    for l in range(L):
        b = f"blk.{l}."
        carte.f(b + "attn_norm.weight", E)
        carte.f(b + "ffn_norm.weight", E)
        carte.q(b + "attn_q_a.weight", E, Rq)
        carte.f(b + "attn_q_a_norm.weight", Rq)
        carte.q(b + "attn_q_b.weight", Rq, H * D)
        carte.q(b + "attn_kv.weight", E, D)
        carte.f(b + "attn_kv_a_norm.weight", D)
        carte.f(b + "attn_sinks.weight", H)
        carte.q(b + "attn_output_a.weight", H * D // G, Ro, G)
        carte.q(b + "attn_output_b.weight", G * Ro, E)
        for x in ("attn", "ffn"):
            carte.f(b + f"hc_{x}_fn.weight", hc * E, (2 + hc) * hc)
            carte.f(b + f"hc_{x}_base.weight", (2 + hc) * hc)
            carte.f(b + f"hc_{x}_scale.weight", 3)
        if l in t["sources"]:
            carte.f(b + "attn_compressor_norm.weight", D)
            carte.f(b + "attn_compressor_kv.weight", E, D, format=t["demi"])
            if ratios[l] > 1:
                carte.f(b + "attn_compressor_gate.weight", E, D, format=t["demi"])
            carte.f(b + "indexer.k_norm.weight", Di)
            carte.f(b + "indexer.attn_k.weight", D, Di, format=t["demi"])
        if l in t["indexees"]:
            carte.f(b + "indexer.proj.weight", E, Hi, format=t["demi"])
            carte.f(b + "indexer.attn_q_b.weight", Rq, Hi * Di, format=t["demi"])
        if l in engram:
            carte.f(b + "engram_k.weight", E, hc, format=t["demi"])
            carte.f(b + "engram_q.weight", E, hc, format=t["demi"])
            carte.q(b + "engram_wkv.weight", (ordre - 1) * te * de, (hc + 1) * E)
            carte.f(b + "engram_embd.weight", de, int(premiers[engram.index(l)].sum()), format="IQ4_NL")
        carte.f(b + "ffn_gate_inp.weight", E, N, format=t["demi"])
        carte.f(b + "exp_probs_b.bias", N)
        for x, e, s in (("gate", E, Fe), ("down", Fe, E), ("up", E, Fe)):
            carte.q(b + f"ffn_{x}_exps.weight", e, s, N)
            carte.q(b + f"ffn_{x}_shexp.weight", e, s)
    return c, carte


def _nomic_bert(t: dict) -> tuple[_Cles, _Carte]:
    """nomic-bert (nomic-embed-text v1.5) : encodeur à attention bidirectionnelle, pour les plongements."""
    E, F, H, L = t["plongement"], t["ff"], t["tetes"], t["couches"]
    vocab = vocab_bert()
    c = _Cles()
    _general(c, "nomic-bert", type_=None)
    a = "nomic-bert."
    c.u32(a + "block_count", L)
    c.u32(a + "context_length", t["contexte"])
    c.u32(a + "embedding_length", E)
    c.u32(a + "feed_forward_length", F)
    c.u32(a + "attention.head_count", H)
    c.f32(a + "attention.layer_norm_epsilon", 1e-12)
    c.u32("general.file_type", 0)
    c.oui_non(a + "attention.causal", False)
    c.u32(a + "pooling_type", 1)
    c.f32(a + "rope.freq_base", 1000.0)
    c.u32("tokenizer.ggml.token_type_count", 2)
    c.u32("tokenizer.ggml.bos_token_id", vocab.id("[CLS]"))
    c.u32("tokenizer.ggml.eos_token_id", vocab.id("[SEP]"))
    c.texte("tokenizer.ggml.model", "bert")
    c.tab("tokenizer.ggml.tokens", CHAINE, vocab.jetons)
    c.tab("tokenizer.ggml.scores", F32, vocab.scores)
    c.tab("tokenizer.ggml.token_type", I32, vocab.types)
    c.u32("tokenizer.ggml.unknown_token_id", vocab.id("[UNK]"))
    c.u32("tokenizer.ggml.seperator_token_id", vocab.id("[SEP]"))
    c.u32("tokenizer.ggml.padding_token_id", vocab.id("[PAD]"))
    c.u32("tokenizer.ggml.cls_token_id", vocab.id("[CLS]"))
    c.u32("tokenizer.ggml.mask_token_id", vocab.id("[MASK]"))
    carte = _Carte()
    carte.f("token_embd_norm.bias", E)
    carte.f("token_embd_norm.weight", E)
    carte.f("token_types.weight", E, 2)
    carte.q("token_embd.weight", E, len(vocab.jetons))
    for l in range(L):
        b = f"blk.{l}."
        carte.q(b + "attn_qkv.weight", E, 3 * E)
        carte.q(b + "attn_output.weight", E, E)
        carte.q(b + "ffn_up.weight", E, F)
        carte.q(b + "ffn_gate.weight", E, F)
        carte.q(b + "ffn_down.weight", F, E)
        carte.f(b + "attn_output_norm.bias", E)
        carte.f(b + "attn_output_norm.weight", E)
        carte.f(b + "layer_output_norm.bias", E)
        carte.f(b + "layer_output_norm.weight", E)
    return c, carte


def _clip(t: dict) -> tuple[_Cles, _Carte]:
    """Projecteur de vision « qwen3vl_merger » de qwen35 (mmproj) : ViT puis fusion 2 × 2 des pièces et projection
    vers le plongement du modèle de texte (`projection`)."""
    E, F, H, L = t["plongement"], t["ff"], t["tetes"], t["couches"]
    P, m, Pd = t["piece"], t["fusion"], t["projection"]
    positions = (t["image"] // P) ** 2
    c = _Cles()
    _general(c, "clip", type_="mmproj",
             echantillonnage={"top_k": (I32, 20), "top_p": (F32, 0.95), "temp": (F32, 1.0)})
    c.texte("general.size_label", "")
    c.u32("general.file_type", 0)
    v = "clip.vision."
    c.oui_non("clip.has_vision_encoder", True)
    c.u32(v + "projection_dim", Pd)
    c.u32(v + "image_size", t["image"])
    c.u32(v + "patch_size", P)
    c.u32(v + "embedding_length", E)
    c.u32(v + "feed_forward_length", F)
    c.u32(v + "block_count", L)
    c.u32(v + "attention.head_count", H)
    c.tab(v + "image_mean", F32, [0.5, 0.5, 0.5])
    c.tab(v + "image_std", F32, [0.5, 0.5, 0.5])
    c.texte("clip.projector_type", "qwen3vl_merger")
    c.oui_non("clip.use_gelu", True)
    c.u32(v + "spatial_merge_size", m)
    c.f32(v + "attention.layer_norm_epsilon", 1e-6)
    c.tab(v + "is_deepstack_layers", BOOL, [False] * L)
    c.u32("general.quantization_version", 2)
    carte = _Carte()
    for l in range(L):
        b = f"v.blk.{l}."
        carte.f(b + "attn_out.bias", E)
        carte.q(b + "attn_out.weight", E, E)
        carte.f(b + "attn_qkv.bias", 3 * E)
        carte.q(b + "attn_qkv.weight", E, 3 * E)
        carte.f(b + "ffn_up.bias", F)
        carte.q(b + "ffn_up.weight", E, F)
        carte.f(b + "ffn_down.bias", E)
        carte.q(b + "ffn_down.weight", F, E)
        carte.f(b + "ln1.bias", E)
        carte.f(b + "ln1.weight", E)
        carte.f(b + "ln2.bias", E)
        carte.f(b + "ln2.weight", E)
    carte.f("mm.0.bias", m * m * E)
    carte.q("mm.0.weight", m * m * E, m * m * E)
    carte.f("mm.2.bias", Pd)
    carte.q("mm.2.weight", m * m * E, Pd)
    carte.f("v.post_ln.bias", E)
    carte.f("v.post_ln.weight", E)
    carte.f("v.patch_embd.bias", E)
    carte.f("v.patch_embd.weight", P, P, 3, E)
    carte.f("v.patch_embd.weight.1", P, P, 3, E)
    carte.f("v.position_embd.weight", E, positions)
    return c, carte


_TRANSFORMEUR = dict(couches=2, plongement=256, ff=512, tetes=4, tetes_kv=2, dim_tete=64, contexte=4096, fusions=200)
_EXPERTS = dict(experts=4, experts_actifs=2, ff_expert=256)
# Tailles par défaut de chaque miniature ; toutes peuvent être changées par **tailles
DEFAUTS: dict[str, dict] = {
    "llama": dict(_TRANSFORMEUR),
    "qwen2": dict(_TRANSFORMEUR),
    "qwen3": dict(_TRANSFORMEUR),
    "qwen3moe": dict(_TRANSFORMEUR, **_EXPERTS),
    "qwen35": dict(_TRANSFORMEUR, couches=4, mtp=1, intervalle=4, etat=64, groupes=2, rangs=4, interieur=0, noyau=4),
    "qwen35moe": dict(_TRANSFORMEUR, couches=8, intervalle=4, etat=64, groupes=2, rangs=4, interieur=0, noyau=4,
                      experts=8, experts_actifs=3, ff_expert=256, ff_partage=128,
                      formats_experts=("IQ2_S", "IQ2_S", "IQ2_S"), couches_bas_iq3=(0,)),
    "gemma4": dict(_TRANSFORMEUR, couches=6, motif=6, tetes=2, tetes_kv=2, tetes_kv_global=1, dim_tete=256,
                   dim_tete_swa=128, fenetre=64, **dict(_EXPERTS, experts=0)),
    "gemma3": dict(_TRANSFORMEUR, couches=7, dim_tete=96, fenetre=32, echelle_rope=0),
    "inkling2_loop": dict(_TRANSFORMEUR, couches=9, motif=3, bloc_residu=3, boucle_debut=3, boucle_fin=6, tours=3,
                          rang_boucle=64, relatif=16, fenetre=64, noyau=4, **_EXPERTS),
    "qwen4exp": dict(
        contexte=4096, fusions=200, couches=2, intervalle=2, couches_ple=(1,), experts=4, experts_actifs=2,
        ff_expert=256, ff_partage=256, dim_ple=DIMENSIONS["embedding_length"] // 16,
        vocab_ple=(61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137),
        plongement=DIMENSIONS["embedding_length"], tetes=DIMENSIONS["attention.head_count"],
        tetes_kv=DIMENSIONS["attention.head_count_kv"], dim_tete=DIMENSIONS["attention.key_length"],
        etat=DIMENSIONS["ssm.state_size"], groupes=DIMENSIONS["ssm.group_count"],
        rangs=DIMENSIONS["ssm.time_step_rank"],
        interieur=DIMENSIONS["ssm.inner_size"], noyau=DIMENSIONS["ssm.conv_kernel"],
        hc=DIMENSIONS["hyper_connection.count"], rang_hc=DIMENSIONS["hyper_connection.low_rank"],
        tetes_index=DIMENSIONS["attention.indexer.head_count"], dim_index=DIMENSIONS["attention.indexer.key_length"]),
    "deepseek41": dict(
        contexte=4096, fusions=200, plongement=256, tetes=4, dim_tete=128, dim_rope=64, groupes=2, rang_q=256, rang_o=128,
        tetes_index=32, dim_index=128, ratios=(0, 2, 2, 2, 2, 1, 1, 1), sources=(1, 3, 5), indexees=(1, 3, 5, 6),
        candidate=5, choisis=6, bloc=8, blocs_candidats=2, fenetre=8, experts=12, experts_actifs=3, ff_expert=256, borne=10.0,
        couches_engram=(1, 3), tetes_engram=8, dim_engram=32, demi="BF16"),
    "nomic-bert": dict(couches=2, plongement=256, ff=512, tetes=4, contexte=512),
    "clip": dict(couches=2, plongement=256, ff=512, tetes=4, image=64, piece=16, fusion=2, projection=256),
}
_CONSTRUCTEURS = {"llama": lambda t: _transformeur("llama", t), "qwen2": lambda t: _transformeur("qwen2", t),
                  "qwen3": lambda t: _transformeur("qwen3", t), "qwen3moe": lambda t: _transformeur("qwen3moe", t),
                  "qwen35": _qwen35, "qwen35moe": _qwen35moe, "gemma4": _gemma4, "gemma3": _gemma3, "inkling2_loop": _inkling2_loop,
                  "qwen4exp": _qwen4exp, "deepseek41": _deepseek41,
                  "nomic-bert": _nomic_bert, "clip": _clip}
ARCHITECTURES = tuple(_CONSTRUCTEURS)

# general.file_type (llama_ftype de llama.cpp) du format principal ; Q2_0 : 41, comme Qwen3.8-Flash-Next GSQ-RCO
FTYPES = {"F32": 0, "F16": 1, "Q4_0": 2, "Q4_1": 3, "Q8_0": 7, "Q5_0": 8, "Q5_1": 9, "Q2_K": 10, "Q3_K": 12,
          "Q4_K": 15, "Q5_K": 17, "Q6_K": 18, "IQ2_XXS": 19, "IQ2_XS": 20, "IQ3_XXS": 23, "IQ1_S": 24, "IQ4_NL": 25,
          "IQ3_S": 26, "IQ2_S": 28, "IQ4_XS": 30, "IQ1_M": 31, "BF16": 32, "Q2_0": 41}


# ==================================================================================================================
# Plan et fabrication

@dataclass
class Plan:
    architecture: str
    formats: tuple[str, ...]
    meta: dict[str, Valeur]
    tenseurs: list[TenseurEcrit] = field(default_factory=list)
    replis: dict[str, str] = field(default_factory=dict)      # tenseur → format pris faute de place pour le demandé
    imposes: set[str] = field(default_factory=set)           # tenseurs au format du vrai modèle (normes, biais…)
    source_gabarit: str | None = None                        # chemin du vrai modèle, « maison », ou None (aucun)

    @property
    def nb_octets(self) -> int:
        return sum(_arrondi(t.nb_octets, 32) for t in self.tenseurs)


def _formats(formats) -> tuple[str, ...]:
    if isinstance(formats, str):
        formats = FORMATS if formats.lower() == "tous" else (formats,)
    formats = tuple(f.upper() for f in formats)
    inconnus = [f for f in formats if f not in DECODEURS]
    if not formats or inconnus:
        raise ValueError(f"formats {inconnus or '(aucun)'} : à choisir parmi {', '.join(FORMATS)}")
    return formats


# Repli d'un format dont les blocs ne divisent pas une ligne, comme llama-quantize (Q4_K → Q5_0, Q6_K → Q8_0…) ; les
# formats de ~2 bits se replient sur Q2_0 (blocs de 64) pour que la miniature reste petite. F16 convient toujours.
REPLIS = {**{f: "Q2_0" for f in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K")}, "Q2_0": "IQ4_NL",
          **{f: "IQ4_NL" for f in ("IQ3_XXS", "IQ3_S", "Q3_K", "IQ4_XS")}, "Q4_K": "Q5_0", "Q5_K": "Q5_1",
          "Q6_K": "Q8_0"}


def _bloc(format: str) -> int:
    return TYPES[NUMEROS[format]][1]


def _choisir(formats: tuple[str, ...], i: int, ne0: int) -> tuple[str, bool]:
    """Format de la i-ième matrice : formats[i] à tour de rôle ; si ses blocs ne divisent pas une ligne (ne0), le
    suivant des formats demandés qui convient, sinon le repli de formats[i] (REPLIS). Rend (format, pris tel quel)."""
    for k in range(len(formats)):
        f = formats[(i + k) % len(formats)]
        if ne0 % _bloc(f) == 0:
            return f, k == 0
    f = formats[i % len(formats)]
    while ne0 % _bloc(f):
        f = REPLIS.get(f, "F16")
    return f, False


def _etiquette(n: int) -> str:
    for seuil, unite in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= seuil:
            return f"{n / seuil:.1f}{unite}"
    return str(n)


def planifier(architecture: str, formats="Q8_0", graine: int | None = None, gabarit: str | None = None,
              **tailles) -> Plan:
    """Clés et tenseurs (octets aléatoires compris) d'une miniature, sans rien écrire. gabarit : None (celui du vrai
    modèle s'il est sur la machine, sinon le nôtre) ou « maison » (toujours le nôtre)."""
    if architecture not in _CONSTRUCTEURS:
        raise ValueError(f"architecture « {architecture} » inconnue de la fabrique : {', '.join(ARCHITECTURES)}")
    formats = _formats(formats)
    inconnues = sorted(set(tailles) - set(DEFAUTS[architecture]))
    if inconnues:
        connues = ", ".join(DEFAUTS[architecture])
        raise TypeError(f"{architecture} : tailles inconnues {inconnues} (connues : {connues})")
    t = dict(DEFAUTS[architecture], **tailles)
    meta, carte = _CONSTRUCTEURS[architecture](t)
    rng = np.random.default_rng(zlib.crc32(architecture.encode()) if graine is None else graine)
    plan = Plan(architecture, formats, meta)
    if getattr(meta, "famille_gabarit", None):
        texte, plan.source_gabarit = gabarit_pour(meta.famille_gabarit, gabarit)
        meta["tokenizer.chat_template"] = Valeur(CHAINE, texte)
    i, comptes, total = 0, Counter(), 0
    for nom, dims, impose in carte:
        if impose is None:
            fmt, demande = _choisir(formats, i, dims[0])
            i += 1
            comptes[fmt] += 1
            if not demande:
                plan.replis[nom] = fmt
        else:
            fmt = impose
            plan.imposes.add(nom)
        octets = carte.valeurs[nom] if nom in carte.valeurs else poids_aleatoires(fmt, dims, rng, nom)
        plan.tenseurs.append(TenseurEcrit(nom, dims, fmt, octets))
        total += plan.tenseurs[-1].nb_elements
    principal = next((f for f, _ in comptes.most_common() if f in FTYPES), "F32")
    meta["general.file_type"] = Valeur(U32, FTYPES[principal])
    if "general.size_label" in meta:
        meta["general.size_label"] = Valeur(CHAINE, _etiquette(total))
    return plan


def _nom_fichier(architecture: str, formats: tuple[str, ...], tailles: dict, graine, gabarit) -> str:
    suffixe = "-".join(f.lower() for f in formats) if len(formats) <= 3 else f"{len(formats)}formats"
    empreinte = zlib.crc32(repr((formats, sorted(tailles.items()), graine, gabarit)).encode())
    variante = "-moe" if architecture == "gemma4" and tailles.get("experts") else ""
    return f"{architecture}{variante}-{suffixe}-{empreinte:08x}.gguf"


def fabriquer(architecture: str, formats, dossier: str | Path, graine: int | None = None, gabarit: str | None = None,
              **tailles) -> Path:
    """Écrit une miniature dans `dossier` (créé au besoin) et rend son chemin (arguments : voir planifier)."""
    plan = planifier(architecture, formats, graine, gabarit, **tailles)
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    nom = _nom_fichier(architecture, plan.formats, tailles, graine, gabarit)
    return ecrire(dossier / nom, plan.meta, plan.tenseurs)


def ranger(dossier, *ggufs) -> None:
    """Fin d'un groupe de tests : referme les GGUF ouverts (gguf.ouvrir) puis efface leur dossier temporaire
    (tempfile.TemporaryDirectory). Les architectures ouvertes par les tests forment des cycles de références
    (fermetures, tête MTP…) qui gardent des vues sur les projections jusqu'au passage du ramasse-miettes : on le lance
    d'abord, sinon fermer() échoue (BufferError) et, sous Windows, un fichier encore projeté ne s'efface pas
    (WinError 32). Une vue qui survit quand même garde sa projection ; sous Windows, son fichier reste alors dans le
    dossier temporaire du système, sans faire échouer les tests."""
    gc.collect()
    for g in ggufs:
        try:
            g.fermer()
        except BufferError:
            pass
    try:
        dossier.cleanup()
    except OSError:
        if os.name != "nt":
            raise


def _principal(arguments: list[str]) -> int:
    if len(arguments) < 3:
        print(__doc__.split("Ligne de commande : ")[1].strip(), file=sys.stderr)
        return 2
    architecture, formats, dossier, *reste = arguments
    tailles = {}
    for r in reste:
        cle, _, valeur = r.partition("=")
        tailles[cle] = int(valeur)
    chemin = fabriquer(architecture, formats if formats.lower() == "tous" else formats.split(","), dossier, **tailles)
    print(f"{chemin} ({chemin.stat().st_size / 1e6:.1f} Mo)")
    return 0


if __name__ == "__main__":
    sys.exit(_principal(sys.argv[1:]))
