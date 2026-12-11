# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
États de conversation gardés sur le disque d'un démarrage du moteur à l'autre (décembre 2026, branche opti-cache ;
docs/mlx-et-ssd.md § 14). Le générateur (generateur.py) y range deux genres d'états :

  socle          l'état à la fin des consignes et des outils d'une requête (ou à la fin de leur partie stable, juste
                 avant la mémoire de l'utilisateur : « lumen_socle ») : le début commun à toutes les conversations
                 d'un même mode ;
  conversation   l'état d'une conversation au début de sa dernière réponse : la requête suivante de cette conversation,
                 même après un arrêt du moteur (inactivité, « Décharger », arrêt de Lumen), reprend là au lieu de tout
                 relire (15 000 jetons : 3 à 4 minutes de relecture avant).

Un fichier par état, dans le dossier du générateur (LUMEN_ETAT_DIR, sinon ~/.lumen, /moteur/instantanes) :

  <genre>-<empreinte>.etat     MAGIQUE (8 o), longueur de l'en-tête (8 o, petit-boutiste), en-tête JSON (format,
                               genre, signature, modèle, longueur, description de l'état, tableaux : nom, type, forme,
                               début, octets), puis, chacun au début d'un bloc de ALIGNE octets, les jetons (int32) et les
                               tableaux tels quels (float16 / float32 : valeurs exactes), puis FIN (8 o).

  - Écriture sûre : un fichier caché « .<nom>.tmp », écrit puis synchronisé (fsync), renommé à la fin ; un fichier
    tronqué (arrêt brutal) n'a pas la bonne taille ni FIN : ignoré et effacé. Les « .tmp » d'une écriture interrompue
    sont effacés au démarrage suivant.
  - Écriture par morceaux (MORCEAU_ECRITURE) : entre deux, `attendre()` peut mettre l'écriture en pause (une génération
    commence : le SSD sert aux experts) ou l'abandonner (Abandon : le fichier temporaire est effacé).
  - Signature : celle que donne le générateur (format, modèle, sources du moteur qui calculent les états) ; un fichier
    d'une autre signature n'est jamais relu (il reste compté dans la place, et part le premier s'il ne sert plus).
  - Place bornée par genre : nombre de fichiers et octets (LIMITES par défaut, réglables), les moins récemment servis
    partent d'abord (date du fichier : remise à l'heure à chaque relecture).
  - Une conversation : son nouvel état remplace les plus anciens de la même conversation (ceux dont les jetons sont un
    début des siens), sauf des « jalons » espacés d'au moins `espacement` jetons (jalons au plus) : un allègement de
    l'historique par Lumen (src/lib/historique.ts) reprend au dernier jalon avant ce qui a changé.

Rien n'importe MLX ici : les tableaux arrivent en NumPy (ou sont convertis par `materialiser`, fourni par le
générateur, qui tient alors le verrou du calcul).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

FORMAT = "lumen-etat-2"
MAGIQUE = b"LUMENET2"
FIN = b"LUMENFIN"
ALIGNE = 16384                  # chaque tableau commence au début d'un bloc (lectures directes, sans recopie)
MORCEAU_ECRITURE = 32 << 20     # octets écrits entre deux appels à attendre() (≈ 10 ms de SSD)
SUFFIXE = ".etat"
GENRES = ("socle", "conversation")

GIO = 1 << 30


class Abandon(Exception):
    """L'écriture en cours est abandonnée (arrêt pressé, état évincé) : rien n'est gardé."""


def sans_cache_systeme(f) -> None:
    """macOS : les octets lus ou écrits ne restent pas dans le cache du système (F_NOCACHE) : un état n'est relu
    qu'une fois, et le Mac échange déjà sur le disque ; 0,3 à 0,6 Gio de plus dans le cache du système chasseraient de
    la mémoire ce qui sert au calcul (pages de la table n-gram, par exemple)."""
    try:
        import fcntl
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
    except (ImportError, OSError):
        pass


def _aligner(n: int) -> int:
    return -(-int(n) // ALIGNE) * ALIGNE


def _type(a) -> str:
    """Nom NumPy du type d'un tableau NumPy ou MLX (« float16 », « float32 », « int32 »…)."""
    t = str(getattr(a, "dtype", ""))
    return t.rsplit(".", 1)[-1]


def _forme(a) -> list[int]:
    return [int(x) for x in getattr(a, "shape", ())]


def _octets(a) -> int:
    return int(np.prod(_forme(a), dtype=np.int64)) * np.dtype(_type(a)).itemsize


@dataclass
class Entree:
    """Un état sur le disque (en-tête seulement : ses tableaux restent sur le disque jusqu'à `lire`)."""
    fichier: Path
    genre: str
    signature: str
    modele: str                     # le modèle seul (sans les sources) : préparer à nouveau un socle périmé
    longueur: int
    ids: np.ndarray                 # int32
    octets: int                     # taille du fichier
    utilise: float                  # date du fichier (dernière écriture ou relecture)
    entete: dict = field(default_factory=dict, repr=False)

    def debut_de(self, ids: np.ndarray) -> bool:
        """Ses jetons sont-ils le début de `ids` (et pas tous : il reste au moins un jeton à lire) ?"""
        n = self.longueur
        return n <= len(ids) - 1 and np.array_equal(self.ids, ids[:n])


def nom_fichier(genre: str, signature: str, ids: Iterable[int]) -> str:
    h = hashlib.sha256(f"{FORMAT}|{genre}|{signature}|".encode())
    h.update(np.asarray(list(ids), dtype=np.int32).tobytes())
    return f"{genre}-{h.hexdigest()[:32]}{SUFFIXE}"


def lire_entete(fichier: Path) -> Entree | None:
    """L'en-tête d'un fichier d'état, ou None s'il n'en est pas un (ou s'il est tronqué)."""
    try:
        st = fichier.stat()
        with open(fichier, "rb") as f:
            if f.read(8) != MAGIQUE:
                return None
            (n,) = struct.unpack("<Q", f.read(8))
            if n > 1 << 24:
                return None
            entete = json.loads(f.read(n).decode())
            if entete.get("format") != FORMAT or int(entete.get("fin", -1)) != st.st_size:
                return None
            f.seek(st.st_size - len(FIN))
            if f.read(len(FIN)) != FIN:
                return None
            f.seek(int(entete["ids_debut"]))
            ids = np.fromfile(f, dtype=np.int32, count=int(entete["n_ids"]))
        if len(ids) != int(entete["longueur"]):
            return None
        return Entree(fichier, str(entete["genre"]), str(entete["signature"]), str(entete.get("modele", "")),
                      int(entete["longueur"]), ids, int(st.st_size), float(st.st_mtime), entete)
    except (OSError, ValueError, KeyError, TypeError):
        return None


class CacheDisque:
    """Les états d'un dossier (voir l'en-tête). Sûr entre fils : un verrou garde l'index (les écritures se font hors
    de lui)."""

    def __init__(self, dossier: str | os.PathLike, limites: dict[str, tuple[int, int]] | None = None,
                 journal: Callable[[str], None] = print, espacement: int = 0, jalons: int = 0):
        self.dossier = Path(dossier).expanduser()
        self.limites = dict(limites or {})               # genre → (fichiers, octets) ; absent : sans limite
        self.journal = journal
        self.espacement, self.jalons = int(espacement), int(jalons)
        self._verrou = threading.Lock()
        self._index: dict[Path, Entree] = {}
        self.lus = self.ecrits = 0
        self.octets_lus = self.octets_ecrits = 0
        self.temps_lecture = self.temps_ecriture = 0.0
        self._charge = False

    # ---------- index

    def charger(self) -> None:
        """Lit les en-têtes du dossier (une fois) ; efface les fichiers temporaires et les fichiers illisibles."""
        if self._charge:
            return
        self._charge = True
        if not self.dossier.is_dir():
            return
        for f in self.dossier.iterdir():
            if f.name.startswith(".") and f.name.endswith(".tmp"):
                f.unlink(missing_ok=True)                # écriture interrompue par un arrêt brutal
                continue
            if f.suffix != SUFFIXE:
                continue
            e = lire_entete(f)
            if e is None:
                self.journal(f"cache disque : {f.name} illisible ou tronqué, effacé")
                f.unlink(missing_ok=True)
                continue
            self._index[f] = e

    def entrees(self, signature: str | None = None, genre: str | None = None) -> list[Entree]:
        """Les états connus (de cette signature, de ce genre), du plus récemment servi au plus ancien."""
        self.charger()
        with self._verrou:
            liste = [e for e in self._index.values() if (signature is None or e.signature == signature)
                     and (genre is None or e.genre == genre)]
        return sorted(liste, key=lambda e: e.utilise, reverse=True)

    def meilleure(self, ids, signature: str, plus_que: int = 0, genres: Iterable[str] = GENRES) -> Entree | None:
        """L'état le plus long de cette signature dont les jetons commencent `ids` (et qui en laisse au moins un à
        lire), s'il dépasse `plus_que` jetons ; sinon None."""
        ids = np.asarray(ids, dtype=np.int64)
        genres = set(genres)
        meilleure = None
        for e in self.entrees(signature):
            if e.genre in genres and e.longueur > max(plus_que, meilleure.longueur if meilleure else 0) \
                    and e.debut_de(ids):
                meilleure = e
        return meilleure

    def octets(self, genre: str | None = None) -> int:
        return sum(e.octets for e in self.entrees(genre=genre))

    def stats(self) -> dict:
        es = self.entrees()
        return {"dossier": str(self.dossier), "fichiers": len(es),
                "octets": int(sum(e.octets for e in es)),
                "par_genre": {g: {"fichiers": sum(1 for e in es if e.genre == g),
                                  "octets": int(sum(e.octets for e in es if e.genre == g)),
                                  "limite": list(self.limites.get(g, (0, 0)))} for g in GENRES},
                "lus": self.lus, "octets_lus": self.octets_lus, "temps_lecture_s": round(self.temps_lecture, 2),
                "ecrits": self.ecrits, "octets_ecrits": self.octets_ecrits,
                "temps_ecriture_s": round(self.temps_ecriture, 2)}

    # ---------- lecture

    def lire(self, e: Entree) -> tuple[dict[str, np.ndarray], dict]:
        """Les tableaux (NumPy) et la description de l'état d'une entrée ; la date du fichier est remise à l'heure
        (le plus récemment servi reste). Lève OSError ou ValueError si le fichier a changé ou est abîmé."""
        t0 = time.perf_counter()
        tableaux = {}
        with open(e.fichier, "rb") as f:
            sans_cache_systeme(f)
            for nom, type_, forme, debut, octets in e.entete["tableaux"]:
                a = np.empty(forme, dtype=np.dtype(type_))
                if a.nbytes != octets:
                    raise ValueError(f"{nom} : {a.nbytes} octets au lieu de {octets}")
                tableaux[nom] = a
                if not octets:
                    continue
                f.seek(debut)
                if f.readinto(memoryview(a).cast("B")) != octets:
                    raise ValueError(f"{nom} : fichier tronqué")
        try:
            os.utime(e.fichier)
            e.utilise = time.time()
        except OSError:
            pass
        dt = time.perf_counter() - t0
        with self._verrou:
            self.lus += 1
            self.octets_lus += e.octets
            self.temps_lecture += dt
        return tableaux, e.entete.get("etat", {})

    # ---------- écriture

    def ecrire(self, genre: str, signature: str, modele: str, ids, tableaux: dict, meta: dict,
               attendre: Callable[[], None] | None = None,
               materialiser: Callable[[object], np.ndarray] | None = None) -> Entree | None:
        """Écrit un état (voir l'en-tête) et rend son entrée, ou None s'il y est déjà ou s'il dépasse à lui seul la
        place de son genre. tableaux : {nom: tableau NumPy, ou MLX avec `materialiser`} ; attendre : appelée entre deux
        morceaux (pause, ou Abandon) ; materialiser(a) → tableau NumPy contigu (sinon np.ascontiguousarray). Lève
        Abandon (rien n'est gardé) ; une erreur du disque (OSError) est notée au journal et rend None."""
        if genre not in GENRES:
            raise ValueError(f"genre « {genre} » inconnu")
        self.charger()
        ids = np.asarray(list(ids), dtype=np.int32)
        nom = nom_fichier(genre, signature, ids)
        final = self.dossier / nom
        with self._verrou:
            if final in self._index:
                return None
        # Disposition : en-tête, jetons, tableaux, chacun aligné ; l'en-tête connaît toutes les places d'avance
        liste = [(k, _type(a), _forme(a), _octets(a)) for k, a in tableaux.items()]
        for k, t, _, _ in liste:
            if t not in ("float16", "float32", "bfloat16", "int32", "uint8", "uint32", "int64"):
                raise ValueError(f"{k} : type {t} non prévu sur le disque")
        entete = {"format": FORMAT, "genre": genre, "signature": signature, "modele": modele,
                  "longueur": int(len(ids)), "n_ids": int(len(ids)), "etat": meta, "ecrit": time.time()}

        def disposer(taille_entete: int) -> tuple[int, list, int]:
            pos = _aligner(16 + taille_entete)
            ids_debut = pos
            pos = _aligner(pos + ids.nbytes)
            places = []
            for k, t, forme, octets in liste:
                places.append([k, t, forme, pos, octets])
                pos = _aligner(pos + octets)
            return ids_debut, places, pos + len(FIN)

        taille = 4096
        while True:                                      # la taille de l'en-tête change les places : point fixe
            ids_debut, places, fin = disposer(taille)
            entete.update(ids_debut=ids_debut, tableaux=places, fin=fin)
            brut = json.dumps(entete, ensure_ascii=False).encode()
            if len(brut) <= taille:
                break
            taille = _aligner(len(brut))
        limite = self.limites.get(genre)
        if limite is not None and fin > limite[1]:
            self.journal(f"cache disque : état de {len(ids)} jetons non écrit ({fin / GIO:.2f} Gio, plus que "
                         f"{limite[1] / GIO:.2f} Gio pour les « {genre} »)")
            return None
        mater = materialiser or (lambda a: np.ascontiguousarray(a))
        tmp = self.dossier / f".{nom}.tmp"
        t0 = time.perf_counter()
        ecrit_s = 0.0
        try:
            self.dossier.mkdir(parents=True, exist_ok=True)
            with open(tmp, "wb") as f:
                sans_cache_systeme(f)
                f.write(MAGIQUE + struct.pack("<Q", len(brut)) + brut)
                f.seek(ids_debut)
                f.write(ids.tobytes())
                for (k, _, _, debut, octets), a in zip(places, tableaux.values()):
                    if attendre is not None:
                        attendre()
                    n = mater(a)
                    if n.nbytes != octets or not n.flags.c_contiguous:
                        raise ValueError(f"{k} : {n.nbytes} octets au lieu de {octets}")
                    if not octets:
                        continue
                    vue = memoryview(n).cast("B")
                    f.seek(debut)
                    for i in range(0, octets, MORCEAU_ECRITURE):
                        if i and attendre is not None:
                            attendre()
                        t1 = time.perf_counter()
                        f.write(vue[i : i + MORCEAU_ECRITURE])
                        ecrit_s += time.perf_counter() - t1
                    del n, vue
                f.seek(fin - len(FIN))
                f.write(FIN)
                f.flush()
                t1 = time.perf_counter()
                os.fsync(f.fileno())
                ecrit_s += time.perf_counter() - t1
            os.replace(tmp, final)
        except Abandon:
            tmp.unlink(missing_ok=True)
            raise
        except (OSError, ValueError) as e:
            tmp.unlink(missing_ok=True)
            self.journal(f"cache disque : état de {len(ids)} jetons non écrit : {e}")
            return None
        e = lire_entete(final)
        if e is None:
            final.unlink(missing_ok=True)
            self.journal(f"cache disque : {nom} relu illisible après l'écriture, effacé")
            return None
        with self._verrou:
            self._index[final] = e
            self.ecrits += 1
            self.octets_ecrits += e.octets
            self.temps_ecriture += ecrit_s
        e.entete["duree_s"] = round(time.perf_counter() - t0, 3)
        e.entete["disque_s"] = round(ecrit_s, 3)
        if genre == "conversation":
            self._remplacer(e)
        self.evincer()
        return e

    def _remplacer(self, neuve: Entree) -> None:
        """Les états plus anciens de la même conversation (leurs jetons commencent ceux de `neuve`) partent, sauf des
        jalons : la conversation est découpée en tranches de `espacement` jetons ; dans chaque tranche d'avant celle
        de `neuve`, l'état le plus long reste (les `jalons` tranches les plus proches au plus). Les états écrits tour
        après tour (quelques centaines de jetons d'écart) laissent ainsi un jalon toutes les ≈ `espacement` jetons."""
        ids = neuve.ids.astype(np.int64)
        chaine = [e for e in self.entrees(neuve.signature, "conversation")
                  if e.fichier != neuve.fichier and e.longueur < neuve.longueur and e.debut_de(ids)]
        gardes: dict[int, Entree] = {}
        if self.espacement > 0 and self.jalons > 0:
            derniere = neuve.longueur // self.espacement
            for e in chaine:
                t = e.longueur // self.espacement
                if t < derniere and (t not in gardes or e.longueur > gardes[t].longueur):
                    gardes[t] = e
            for t in sorted(gardes)[: max(0, len(gardes) - self.jalons)]:
                del gardes[t]
        restent = {id(e) for e in gardes.values()}
        for e in chaine:
            if id(e) not in restent:
                self.retirer(e)

    def retirer(self, e: Entree) -> None:
        with self._verrou:
            self._index.pop(e.fichier, None)
        try:
            e.fichier.unlink(missing_ok=True)
        except OSError:
            pass

    def evincer(self) -> list[Entree]:
        """Place bornée (voir l'en-tête) : par genre, les moins récemment servis partent tant que le nombre de fichiers
        ou les octets dépassent la limite (le plus récent reste s'il tient seul). Rend les entrées effacées."""
        partis = []
        for genre, (fichiers, octets) in self.limites.items():
            total, n = 0, 0
            for e in self.entrees(genre=genre):
                if n < fichiers and total + e.octets <= octets:
                    total += e.octets
                    n += 1
                    continue
                self.retirer(e)
                partis.append(e)
        return partis
