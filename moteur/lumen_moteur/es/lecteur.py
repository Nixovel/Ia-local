# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
r"""
Lecteur disque multiplateforme (docs/multiplateforme.md § 5, lot S2).

Lecteur(chemin) lit des plages d'un fichier (un GGUF) directement dans une mémoire donnée (l'arène des experts), sans
garder les octets dans le cache de fichiers du système : la RAM sert à l'arène, pas à des copies des experts.

  - macOS : os.preadv + fcntl(F_NOCACHE), exactement ce que faisait cache_experts.py. Aucune contrainte d'alignement.
  - Linux : os.preadv. Par défaut, posix_fadvise(POSIX_FADV_RANDOM) à l'ouverture (pas de lecture anticipée au-delà de
    l'expert) et posix_fadvise(POSIX_FADV_DONTNEED) après chaque lecture (les pages lues quittent le cache, et ne
    poussent pas les pages anonymes vers l'échange disque). En option (direct=True) : O_DIRECT, qui ne passe pas du
    tout par le cache, mais exige décalage, taille et adresse alignés (512 o ou 4 Kio selon le disque : 4 Kio ici).
  - Windows : Python n'y a ni os.pread ni os.preadv. ctypes vers kernel32 : CreateFileW(FILE_FLAG_NO_BUFFERING |
    FILE_FLAG_OVERLAPPED), puis ReadFile avec une structure OVERLAPPED qui porte le décalage, et GetOverlappedResult.
    Sans tampon, décalage, taille et adresse sont des multiples du secteur (4 096 o). Chemins longs : préfixe « \\?\ ».
    Aucun import de fcntl hors macOS.

Lectures directes (direct=True ; par défaut sous Windows, seul moyen d'y contourner le cache) :
  - lire() accepte toute plage : si la plage ou l'adresse de destination n'est pas alignée, la plage alignée qui
    l'englobe passe par un tampon aligné propre à chaque fil (« tampon de rebond »), puis la partie utile est copiée ;
  - lire_aligne() lit la plage alignée qui englobe la demande DIRECTEMENT dans la destination (alignée, assez grande)
    et rend le décalage utile : les octets demandés commencent à destination[utile]. Pas de copie : c'est la voie du
    PC, où le calcul reçoit un décalage en octets dans la place.
  Les tampons alignés (tampon_aligne) viennent de la mémoire anonyme du système (mmap : alignée sur la page, 4 Kio au
  moins ; 64 Kio sous Windows, comme VirtualAlloc), sinon d'un décalage dans un tampon plus grand.

Fils : os.preadv et les appels ctypes relâchent le GIL, la copie depuis le tampon de rebond aussi (ctypes.memmove) :
8 à 16 fils saturent un NVMe. Le lecteur a son réservoir de fils (soumettre, lire_plusieurs), créé à la première
demande ; lire() peut aussi être appelé depuis d'autres fils (cache_experts.py a les siens).

Erreurs (toutes dérivent d'ErreurLecteur, donc d'OSError) : FichierAbsent (aussi FileNotFoundError), LectureIncomplete
(plage au-delà de la fin du fichier, fichier raccourci depuis l'ouverture), AlignementImpossible (destination mal
alignée ou trop petite, lecture directe refusée par le système). Arguments faux (décalage négatif, destination en
lecture seule ou trop petite pour lire) : ValueError.

Banc, à lancer plus tard sur un vrai modèle, SSD au repos : python -m lumen_moteur.es.lecteur FICHIER [--fils 16]
"""
from __future__ import annotations

import ctypes
import errno
import functools
import mmap
import operator
import os
import stat
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait

SECTEUR = 4096             # alignement des lectures directes : convient aux disques à secteurs de 512 o et de 4 Kio
FILS = 16                  # taille du réservoir par défaut (8 à 16 fils saturent un NVMe)
MORCEAU = 1 << 30          # au plus 1 Gio par appel système (macOS refuse une lecture de plus de 2 Gio)
REBOND = 8 << 20           # tampon de rebond : au plus 8 Mio par fil (une plage plus longue passe en plusieurs fois)
F_NOCACHE = 48             # macOS : fcntl.F_NOCACHE


# ---------- erreurs

class ErreurLecteur(OSError):
    """Erreur de lecture sur le disque, avec un message en français."""


class FichierAbsent(ErreurLecteur, FileNotFoundError):
    """Le fichier (ou son dossier) n'existe pas."""


class LectureIncomplete(ErreurLecteur):
    """Moins d'octets que demandé : plage au-delà de la fin du fichier, ou fichier raccourci depuis l'ouverture."""


class AlignementImpossible(ErreurLecteur):
    """Lecture alignée impossible : destination mal alignée ou trop petite, lecture directe refusée par le système."""


# ---------- mémoire

def _haut(n: int, a: int) -> int:
    return -(-n // a) * a


def plage_alignee(decalage: int, taille: int, alignement: int = SECTEUR) -> tuple[int, int]:
    """(début, longueur) de la plus petite plage alignée sur `alignement` qui englobe [decalage, decalage + taille)."""
    debut = decalage - decalage % alignement
    return debut, _haut(decalage + taille, alignement) - debut


def _vue(destination) -> memoryview:
    """La destination vue comme des octets modifiables et contigus."""
    try:
        vue = destination if isinstance(destination, memoryview) else memoryview(destination)
    except TypeError:
        raise TypeError("destination : une mémoire est attendue (memoryview, bytearray, tableau NumPy…)") from None
    if vue.readonly:
        raise ValueError("destination en lecture seule : il faut une mémoire modifiable (bytearray, tableau NumPy…)")
    if not vue.c_contiguous:
        raise ValueError("destination non contiguë")
    return vue if vue.format == "B" and vue.ndim == 1 else vue.cast("B")


def _adresse(vue: memoryview) -> int:
    """Adresse du premier octet d'une mémoire modifiable (non vide)."""
    ancre = ctypes.c_char.from_buffer(vue)
    adresse = ctypes.addressof(ancre)
    del ancre                                       # rend la mémoire (un mmap ne se ferme pas tant qu'elle est tenue)
    return adresse


def _copier(destination: memoryview, source: memoryview) -> None:
    """destination[:len(source)] = source, GIL relâché (ctypes.memmove) : les fils copient en parallèle."""
    if len(source):
        a, b = ctypes.c_char.from_buffer(destination), ctypes.c_char.from_buffer(source)
        ctypes.memmove(ctypes.addressof(a), ctypes.addressof(b), len(source))
        del a, b


def tampon_aligne(taille: int, alignement: int = SECTEUR) -> memoryview:
    """Un tampon de `taille` octets (mis à zéro) dont l'adresse est un multiple de `alignement`. Mémoire anonyme du
    système (alignée sur la page) ; si l'alignement demandé dépasse la page, décalage dans un tampon plus grand. Le
    tampon vit tant que la vue (ou une de ses tranches) existe."""
    n = max(alignement, _haut(taille, alignement))
    m = mmap.mmap(-1, n)
    vue = memoryview(m)
    if _adresse(vue) % alignement == 0:
        return vue[:taille]
    vue.release()
    m.close()
    m = mmap.mmap(-1, n + alignement)
    vue = memoryview(m)
    d = -_adresse(vue) % alignement
    return vue[d : d + taille]


# ---------- macOS, Linux et autres Unix : os.preadv

class _Posix:
    """preadv sur un descripteur de fichier."""

    nom = "POSIX"
    drapeau_direct = 0          # Linux : O_DIRECT
    direct_par_drapeau = False  # Linux : la lecture directe passe par le drapeau d'ouverture

    def __init__(self, chemin: str, sans_cache: bool, direct: bool):
        self.direct = direct
        if direct and self.direct_par_drapeau and not self.drapeau_direct:
            raise AlignementImpossible("lecture directe impossible : ce Python n'a pas os.O_DIRECT")
        try:
            self.fd = os.open(chemin, os.O_RDONLY | (self.drapeau_direct if direct else 0))
        except FileNotFoundError:
            raise FichierAbsent(f"fichier absent : {chemin}") from None
        except OSError as e:
            if direct and e.errno == errno.EINVAL:
                raise AlignementImpossible(f"O_DIRECT refusé par le système de fichiers de {chemin} : "
                                           "relancer sans lecture directe (direct=False)") from None
            raise ErreurLecteur(e.errno, f"ouverture impossible de {chemin} : {e.strerror}") from None
        try:
            info = os.fstat(self.fd)
            if not stat.S_ISREG(info.st_mode):
                raise ErreurLecteur(f"{chemin} n'est pas un fichier ordinaire")
            self.taille = info.st_size
            self.mode = self._preparer(sans_cache, direct)
        except BaseException:
            os.close(self.fd)
            raise

    def _preparer(self, sans_cache: bool, direct: bool) -> str:
        """Réglages après l'ouverture ; rend la description du mode."""
        return f"{self.nom} · preadv" + (", plages alignées" if direct else "")

    def lire(self, decalage: int, vue: memoryview) -> int:
        """Un appel système ; rend le nombre d'octets lus (moins que demandé à la fin du fichier)."""
        try:
            if hasattr(os, "preadv"):
                return os.preadv(self.fd, [vue], decalage)
            donnees = os.pread(self.fd, len(vue), decalage)    # Unix sans preadv : une copie de plus
            vue[: len(donnees)] = donnees
            return len(donnees)
        except OSError as e:
            if self.direct and e.errno == errno.EINVAL:
                raise AlignementImpossible(
                    f"lecture directe refusée par le système au décalage {decalage} ({len(vue)} octets) : décalage, "
                    "taille et adresse doivent être alignés sur le secteur du disque") from None
            raise ErreurLecteur(e.errno, f"lecture impossible au décalage {decalage} : {e.strerror}") from None

    def apres(self, decalage: int, n: int) -> None:
        """Après une lecture réussie de n octets (Linux : les pages quittent le cache)."""

    def fermer(self) -> None:
        os.close(self.fd)


class _Mac(_Posix):
    nom = "macOS"

    def _preparer(self, sans_cache: bool, direct: bool) -> str:
        if not sans_cache:
            return "macOS · preadv (cache de fichiers)"
        import fcntl                                        # seulement ici : fcntl n'existe pas sous Windows
        fcntl.fcntl(self.fd, getattr(fcntl, "F_NOCACHE", F_NOCACHE), 1)
        return "macOS · preadv + F_NOCACHE" + (", plages alignées" if direct else "")


class _Linux(_Posix):
    nom = "Linux"
    drapeau_direct = getattr(os, "O_DIRECT", 0)
    direct_par_drapeau = True

    def _preparer(self, sans_cache: bool, direct: bool) -> str:
        if direct:
            return "Linux · preadv + O_DIRECT"
        self._oublier = sans_cache and hasattr(os, "posix_fadvise")
        if not self._oublier:
            return "Linux · preadv (cache de pages)"
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
        return "Linux · preadv + fadvise(DONTNEED)"

    def apres(self, decalage: int, n: int) -> None:
        if not self.direct and self._oublier and n:
            debut = decalage - decalage % mmap.PAGESIZE       # pages entières : celles du bord aussi
            try:
                os.posix_fadvise(self.fd, debut, _haut(decalage + n, mmap.PAGESIZE) - debut, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass                                          # simple conseil : les octets lus restent justes


# ---------- Windows : ctypes vers kernel32

GENERIC_READ = 0x80000000
FILE_SHARE_READ, FILE_SHARE_WRITE = 0x1, 0x2
OPEN_EXISTING = 3
FILE_ATTRIBUTE_NORMAL = 0x80
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_OVERLAPPED = 0x40000000
ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND, ERROR_ACCESS_DENIED = 2, 3, 5
ERROR_HANDLE_EOF = 38
ERROR_INVALID_PARAMETER = 87
ERROR_IO_PENDING = 997
POIGNEE_INVALIDE = ctypes.c_void_p(-1).value


class OVERLAPPED(ctypes.Structure):
    # Internal, InternalHigh (ULONG_PTR) ; union { Offset, OffsetHigh (DWORD) ; Pointer } ; hEvent (HANDLE)
    _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                ("Offset", ctypes.c_uint32), ("OffsetHigh", ctypes.c_uint32), ("hEvent", ctypes.c_void_p)]


@functools.cache
def _kernel32():
    """kernel32.dll et les signatures dont on se sert (tests/test_lecteur.py le remplace par un faux)."""
    if not hasattr(ctypes, "WinDLL"):
        raise ErreurLecteur("lecture Windows impossible ici : kernel32 n'existe que sous Windows")
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    poignee, dword, booleen = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int
    signatures = {
        "CreateFileW": ([ctypes.c_wchar_p, dword, dword, ctypes.c_void_p, dword, dword, poignee], poignee),
        "ReadFile": ([poignee, ctypes.c_void_p, dword, ctypes.c_void_p, ctypes.POINTER(OVERLAPPED)], booleen),
        "GetOverlappedResult": ([poignee, ctypes.POINTER(OVERLAPPED), ctypes.POINTER(dword), booleen], booleen),
        "CreateEventW": ([ctypes.c_void_p, booleen, booleen, ctypes.c_wchar_p], poignee),
        "GetFileSizeEx": ([poignee, ctypes.POINTER(ctypes.c_int64)], booleen),
        "CloseHandle": ([poignee], booleen),
    }
    for nom, (arguments, retour) in signatures.items():
        f = getattr(k, nom)
        f.argtypes, f.restype = arguments, retour
    return k


def _derniere_erreur() -> int:
    """Code d'erreur Windows de l'appel précédent de ce fil (WinDLL use_last_error ; remplacé avec le faux kernel32)."""
    return ctypes.get_last_error()


def _message_windows(code: int) -> str:
    texte = ctypes.FormatError(code).strip() if hasattr(ctypes, "FormatError") else ""
    return f"{texte} (code {code})" if texte else f"erreur Windows {code}"


def _prefixe_long(chemin_absolu: str) -> str:
    r"""Chemin Windows absolu → forme « \\?\ », qui passe la limite de 260 caractères (MAX_PATH)."""
    if chemin_absolu.startswith(("\\\\?\\", "\\\\.\\")):    # déjà long, ou périphérique
        return chemin_absolu
    if chemin_absolu.startswith("\\\\"):                     # partage réseau \\serveur\partage
        return "\\\\?\\UNC\\" + chemin_absolu[2:]
    return "\\\\?\\" + chemin_absolu


class _Windows:
    """ReadFile à un décalage (OVERLAPPED), sans tampon (FILE_FLAG_NO_BUFFERING) si direct."""

    nom = "Windows"

    def __init__(self, chemin: str, sans_cache: bool, direct: bool):
        self.k = _kernel32()
        self.direct = direct
        drapeaux = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | (FILE_FLAG_NO_BUFFERING if direct else 0)
        chemin = os.fsdecode(chemin)
        h = self.k.CreateFileW(_prefixe_long(os.path.abspath(chemin)), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, None, OPEN_EXISTING, drapeaux, None)
        if h is None or h == POIGNEE_INVALIDE:
            code = _derniere_erreur()
            if code in (ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND):
                raise FichierAbsent(f"fichier absent : {chemin}")
            if code == ERROR_ACCESS_DENIED and os.path.isdir(chemin):
                raise ErreurLecteur(f"{chemin} n'est pas un fichier ordinaire")
            raise ErreurLecteur(f"ouverture impossible de {chemin} : {_message_windows(code)}")
        self.h = h
        taille = ctypes.c_int64()
        if not self.k.GetFileSizeEx(h, ctypes.byref(taille)):
            code = _derniere_erreur()
            self.k.CloseHandle(h)
            raise ErreurLecteur(f"taille illisible de {chemin} : {_message_windows(code)}")
        self.taille = taille.value
        self.mode = "Windows · ReadFile + FILE_FLAG_NO_BUFFERING" if direct else "Windows · ReadFile (cache de Windows)"
        self._local = threading.local()
        self._evenements: list[int] = []
        self._verrou = threading.Lock()

    def _evenement(self) -> int:
        """Un événement par fil : plusieurs lectures en cours sur la même poignée ne se confondent pas."""
        ev = getattr(self._local, "evenement", None)
        if ev is None:
            ev = self.k.CreateEventW(None, True, False, None)          # réarmement manuel, non signalé
            if not ev:
                raise ErreurLecteur(f"CreateEventW : {_message_windows(_derniere_erreur())}")
            with self._verrou:
                self._evenements.append(ev)
            self._local.evenement = ev
        return ev

    def _erreur(self, code: int, decalage: int, n: int) -> ErreurLecteur:
        if code == ERROR_INVALID_PARAMETER and self.direct:
            return AlignementImpossible(
                f"lecture sans tampon refusée par Windows au décalage {decalage} ({n} octets) : décalage, taille et "
                f"adresse doivent être des multiples du secteur ({SECTEUR} o)")
        return ErreurLecteur(f"lecture impossible au décalage {decalage} : {_message_windows(code)}")

    def lire(self, decalage: int, vue: memoryview) -> int:
        n = len(vue)
        ov = OVERLAPPED()
        ov.Offset, ov.OffsetHigh = decalage & 0xFFFFFFFF, decalage >> 32
        ov.hEvent = self._evenement()
        lu = ctypes.c_uint32()
        ancre = ctypes.c_char.from_buffer(vue)          # tient la mémoire jusqu'à la fin de la lecture
        try:
            if not self.k.ReadFile(self.h, ctypes.addressof(ancre), n, None, ctypes.byref(ov)):
                code = _derniere_erreur()
                if code == ERROR_HANDLE_EOF:
                    return 0
                if code != ERROR_IO_PENDING:
                    raise self._erreur(code, decalage, n)
            if not self.k.GetOverlappedResult(self.h, ctypes.byref(ov), ctypes.byref(lu), True):
                code = _derniere_erreur()
                if code == ERROR_HANDLE_EOF:
                    return 0
                raise self._erreur(code, decalage, n)
            return lu.value
        finally:
            del ancre

    def apres(self, decalage: int, n: int) -> None:
        pass

    def fermer(self) -> None:
        for ev in self._evenements:
            self.k.CloseHandle(ev)
        self._evenements.clear()
        self.k.CloseHandle(self.h)


class LecturesGroupees:
    """
    Quelques plages d'un ou plusieurs fichiers lues ENSEMBLE par le fil appelant : chaque ReadFile est lancé sans
    attendre (OVERLAPPED), puis le fil les attend l'un après l'autre et copie leurs octets à leur place.

    Pourquoi : un expert de Flash-Next (trois plages, 1,7 Mio) lu par le réservoir de fils du Lecteur prend 1,2 ms, car
    chaque fil attend le GIL deux fois ; lu ainsi, 0,46 ms (Samsung 990 PRO, Windows 11, 13/12/2026). Pour peu de plages
    attendues tout de suite ; le réservoir reste préférable pour des Gio entiers.

    Les lecteurs doivent être en lecture directe (Windows, sans_cache) ; sinon (autres systèmes), lire() passe par le
    réservoir du premier lecteur. Un seul fil à la fois.
    """

    MAXIMUM = 256                # lectures en vol au plus

    def __init__(self, octets: int = 32 << 20):
        self._tampon = tampon_aligne(octets)
        self._adresse, self._octets = _adresse(self._tampon), len(self._tampon)
        self._ov = (OVERLAPPED * self.MAXIMUM)()
        self._refs = [ctypes.byref(o) for o in self._ov]
        self._evenements: list[int] = []
        self._k = None

    def _preparer(self, k) -> None:
        self._k = k
        for o in self._ov:
            ev = k.CreateEventW(None, True, False, None)
            if not ev:
                raise ErreurLecteur(f"CreateEventW : {_message_windows(_derniere_erreur())}")
            self._evenements.append(ev)
            o.hEvent = ev

    def lire(self, demandes) -> None:
        """demandes : [(lecteur, décalage, taille, adresse en RAM)]. Toutes finies au retour ; en cas d'erreur, lève la
        première une fois les autres finies."""
        demandes = list(demandes)
        if not demandes:
            return
        if not all(isinstance(d[0]._es, _Windows) and d[0].direct for d in demandes):
            futurs = [lec.soumettre(o, n, (ctypes.c_uint8 * n).from_address(a)) for lec, o, n, a in demandes]
            wait(futurs)
            for f in futurs:
                f.result()
            return
        if self._k is None:
            self._preparer(demandes[0][0]._es.k)
        i, erreur = 0, None
        while i < len(demandes):
            lot, pris = [], 0
            while i < len(demandes) and len(lot) < self.MAXIMUM:
                lec, o, n, a = demandes[i]
                lec._verifier(o, n)
                debut, longueur = plage_alignee(o, n, lec.alignement)
                if longueur > self._octets:
                    raise ValueError(f"lecture groupée de {n} octets : au plus {self._octets}")
                if pris + longueur > self._octets:
                    break
                lot.append((lec, o, n, a, debut, longueur, self._adresse + pris))
                pris += longueur
                i += 1
            erreur = self._lot(lot) or erreur
        if erreur is not None:
            raise erreur

    def _lot(self, lot) -> BaseException | None:
        k, erreur, en_vol = self._k, None, []
        for j, (lec, o, n, a, debut, longueur, t) in enumerate(lot):
            ov = self._ov[j]
            ov.Offset, ov.OffsetHigh = debut & 0xFFFFFFFF, debut >> 32
            if not k.ReadFile(lec._es.h, t, longueur, None, self._refs[j]):
                code = _derniere_erreur()
                if code != ERROR_IO_PENDING:
                    erreur = erreur or lec._es._erreur(code, debut, longueur)
                    continue
            en_vol.append(j)
        lu = ctypes.c_uint32()
        for j in en_vol:                             # toutes attendues, même après une erreur : elles écrivent en RAM
            lec, o, n, a, debut, longueur, t = lot[j]
            if not k.GetOverlappedResult(lec._es.h, self._refs[j], ctypes.byref(lu), True):
                erreur = erreur or lec._es._erreur(_derniere_erreur(), debut, longueur)
            elif lu.value < o - debut + n:
                erreur = erreur or lec._incomplete(o, n, max(0, lu.value - (o - debut)))
            elif erreur is None:
                ctypes.memmove(a, t + o - debut, n)
        return erreur

    def fermer(self) -> None:
        for ev in self._evenements:
            self._k.CloseHandle(ev)
        self._evenements, self._k = [], None


# ---------- le lecteur

def _systeme_courant() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux" if sys.platform.startswith("linux") else "posix"


_SYSTEMES = {"macos": _Mac, "linux": _Linux, "windows": _Windows, "posix": _Posix}


class Lecteur:
    """Lit des plages d'un fichier dans une mémoire donnée, sans garder les octets dans le cache du système."""

    def __init__(self, chemin, *, sans_cache: bool = True, direct: bool | None = None, alignement: int = SECTEUR,
                 fils: int = FILS, systeme: str | None = None):
        """sans_cache : ne pas garder les lectures dans le cache de fichiers (CONTOURNER_CACHE_SYSTEME du cache).
        direct : lectures alignées qui contournent tout cache (Linux : O_DIRECT ; Windows : FILE_FLAG_NO_BUFFERING ;
        macOS : F_NOCACHE et plages alignées). Par défaut : oui sous Windows sans cache, non ailleurs.
        alignement : décalages, tailles et adresses des lectures directes, plages de lire_aligne (puissance de 2).
        fils : taille du réservoir (soumettre, lire_plusieurs).
        systeme : « macos », « linux », « windows » ou « posix » (tests) ; par défaut, le système courant."""
        if alignement < 1 or alignement & (alignement - 1):
            raise ValueError(f"alignement de {alignement} octets : une puissance de 2 est attendue")
        if not 1 <= fils <= 64:
            raise ValueError(f"{fils} fils : de 1 à 64 attendus (8 à 16 saturent un NVMe)")
        self.systeme = systeme or _systeme_courant()
        if self.systeme not in _SYSTEMES:
            raise ValueError(f"système inconnu : {systeme!r} (macos, linux, windows ou posix)")
        self.direct = (sans_cache and self.systeme == "windows") if direct is None else bool(direct)
        if self.direct and alignement < 512:
            raise ValueError(f"lecture directe : alignement d'au moins 512 octets (secteur), pas {alignement}")
        self.sans_cache = bool(sans_cache) or self.direct
        self.chemin = os.fspath(chemin)
        self.alignement = alignement
        self.fils = fils
        self._es = _SYSTEMES[self.systeme](self.chemin, self.sans_cache, self.direct)
        self.taille = self._es.taille                # octets du fichier à l'ouverture
        self.mode = self._es.mode                    # description : système, appel, contournement du cache
        self._rebond = max(alignement, REBOND // alignement * alignement)
        self._local = threading.local()              # tampon de rebond de chaque fil
        self._verrou = threading.Lock()
        self._reservoir: ThreadPoolExecutor | None = None
        self._ferme = False

    def __repr__(self) -> str:
        return f"Lecteur({self.chemin!r}, {self.mode}, {self.taille} octets)"

    def __enter__(self) -> Lecteur:
        return self

    def __exit__(self, *_) -> None:
        self.fermer()

    def plage_alignee(self, decalage: int, taille: int) -> tuple[int, int]:
        """(début, longueur) de la plage alignée qui englobe la demande ; longueur : octets à prévoir (lire_aligne)."""
        return plage_alignee(decalage, taille, self.alignement)

    # ---------- lectures

    def lire(self, decalage: int, taille: int, destination) -> None:
        """Lit les `taille` octets du fichier à partir de `decalage` dans destination[:taille]. Les octets suivants de
        la destination ne sont pas touchés."""
        decalage, taille = operator.index(decalage), operator.index(taille)
        self._verifier(decalage, taille)
        vue = _vue(destination)
        if len(vue) < taille:
            raise ValueError(f"destination trop petite : {len(vue)} octets pour en lire {taille}")
        if not taille:
            return
        vue = vue[:taille]
        a = self.alignement
        if self.direct and (decalage % a or taille % a or _adresse(vue) % a):
            self._lire_par_rebond(decalage, taille, vue)
            return
        lu = self._lire_tout(decalage, vue)
        if lu != taille:
            raise self._incomplete(decalage, taille, lu)
        self._es.apres(decalage, taille)

    def lire_aligne(self, decalage: int, taille: int, destination) -> int:
        """Lit la plage alignée qui englobe [decalage, decalage + taille) au début de `destination`, sans copie, et
        rend le décalage utile u : les octets demandés sont destination[u : u + taille]. La destination doit tenir
        plage_alignee(decalage, taille)[1] octets et, en lecture directe, commencer à une adresse alignée
        (tampon_aligne). Les octets de la plage situés après la fin du fichier ne sont pas définis."""
        decalage, taille = operator.index(decalage), operator.index(taille)
        self._verifier(decalage, taille)
        debut, longueur = self.plage_alignee(decalage, taille)
        utile = decalage - debut
        vue = _vue(destination)
        if len(vue) < longueur:
            raise AlignementImpossible(f"destination trop petite pour la plage alignée [{debut}, {debut + longueur}) : "
                                       f"{len(vue)} octets pour {longueur}")
        if not taille:
            return utile
        vue = vue[:longueur]
        if self.direct and _adresse(vue) % self.alignement:
            raise AlignementImpossible(f"destination non alignée : son adresse n'est pas un multiple de "
                                       f"{self.alignement} octets (lecture directe : prendre tampon_aligne)")
        lu = self._lire_tout(debut, vue)
        if lu < utile + taille:
            raise self._incomplete(decalage, taille, max(0, lu - utile))
        self._es.apres(debut, lu)
        return utile

    def _verifier(self, decalage: int, taille: int) -> None:
        if self._ferme:
            raise ErreurLecteur(f"lecteur fermé : {self.chemin}")
        if decalage < 0 or taille < 0:
            raise ValueError(f"décalage ({decalage}) et taille ({taille}) ne peuvent pas être négatifs")
        if decalage + taille > self.taille:
            raise LectureIncomplete(f"lecture incomplète de {self.chemin} : la plage [{decalage}, {decalage + taille}) "
                                    f"dépasse la fin du fichier ({self.taille} octets)")

    def _incomplete(self, decalage: int, taille: int, lu: int) -> LectureIncomplete:
        return LectureIncomplete(f"lecture incomplète de {self.chemin} : {lu} octets lus sur {taille} au décalage "
                                 f"{decalage} (fichier raccourci depuis l'ouverture ?)")

    def _lire_tout(self, decalage: int, vue: memoryview) -> int:
        """Remplit `vue` à partir de `decalage`, par appels d'au plus MORCEAU octets ; s'arrête à la fin du fichier."""
        fait, n = 0, len(vue)
        while fait < n:
            lu = self._es.lire(decalage + fait, vue[fait : fait + min(n - fait, MORCEAU)])
            if lu <= 0:
                break
            fait += lu
            if self.direct and lu % self.alignement:        # lecture directe courte : fin du fichier
                break
        return fait

    def _tampon(self, n: int) -> memoryview:
        """Le tampon de rebond du fil (aligné, au moins n octets ; n ≤ self._rebond)."""
        t = getattr(self._local, "tampon", None)
        if t is None or len(t) < n:
            t = self._local.tampon = tampon_aligne(n, self.alignement)
        return t

    def _lire_par_rebond(self, decalage: int, taille: int, vue: memoryview) -> None:
        """Lecture directe d'une plage ou d'une destination non alignée : la plage alignée qui l'englobe passe par le
        tampon du fil, par morceaux d'au plus REBOND octets, puis la partie utile est copiée."""
        a = self.alignement
        fin = decalage + taille
        pos, fin_alignee = decalage - decalage % a, _haut(fin, a)
        tampon = self._tampon(min(fin_alignee - pos, self._rebond))
        pas = min(len(tampon), self._rebond) // a * a            # au moins a : chaque tour avance
        while pos < fin:
            n = min(fin_alignee - pos, pas)
            lu = self._lire_tout(pos, tampon[:n])
            i, j = max(decalage, pos), min(fin, pos + lu)            # partie utile de ce morceau
            if j > i:
                _copier(vue[i - decalage : j - decalage], tampon[i - pos : j - pos])
            if pos + lu < min(fin, pos + n):
                raise self._incomplete(decalage, taille, max(0, j - decalage))
            pos += n

    # ---------- réservoir de fils

    def _reservoir_fils(self) -> ThreadPoolExecutor:
        with self._verrou:
            if self._ferme:
                raise ErreurLecteur(f"lecteur fermé : {self.chemin}")
            if self._reservoir is None:
                self._reservoir = ThreadPoolExecutor(self.fils, thread_name_prefix="lecteur")
            return self._reservoir

    def soumettre(self, decalage: int, taille: int, destination, *, alignee: bool = False) -> Future:
        """Lecture par le réservoir de fils : Future de lire() (None) ou de lire_aligne() (décalage utile)."""
        return self._reservoir_fils().submit(self.lire_aligne if alignee else self.lire, decalage, taille, destination)

    def lire_plusieurs(self, demandes, *, alignee: bool = False) -> list:
        """Lit en parallèle des (decalage, taille, destination) ; rend les résultats dans l'ordre des demandes. En cas
        d'erreur, attend la fin de toutes les lectures, puis lève la première (dans l'ordre des demandes)."""
        futurs = [self.soumettre(d, t, dest, alignee=alignee) for d, t, dest in demandes]
        wait(futurs)
        return [f.result() for f in futurs]

    def fermer(self) -> None:
        """Attend les lectures du réservoir, puis ferme le fichier. Les autres fils doivent avoir fini leurs lire()."""
        with self._verrou:
            if self._ferme:
                return
            self._ferme = True
            reservoir, self._reservoir = self._reservoir, None
        if reservoir is not None:
            reservoir.shutdown(wait=True)
        self._es.fermer()
        self._local = threading.local()               # rend les tampons de rebond


# ---------- banc (à lancer plus tard : SSD au repos, aucune autre mesure en cours)

def modes_disponibles(systeme: str | None = None) -> list[dict]:
    """Les réglages de Lecteur à comparer sur ce système : le mode par défaut, puis la lecture directe s'il y en a une
    autre (Windows : la lecture sans tampon est déjà le mode par défaut)."""
    s = systeme or _systeme_courant()
    if s == "windows" or (s == "linux" and not hasattr(os, "O_DIRECT")):
        return [{}]
    return [{}, {"direct": True}]


def banc(chemin, *, taille: int = 1_382_400, nombre: int = 4_000, fils: int = FILS, modes: list[dict] | None = None,
         graine: int = 0) -> list[dict]:
    """Débit de lecture de `nombre` plages de `taille` octets prises au hasard (décalages multiples de 32 octets, comme
    les tenseurs d'un GGUF), lues par `fils` fils dans une arène de 64 places, pour chaque mode (arguments de
    Lecteur). Par défaut : un expert de Flash-Next Q2_0 (1 382 400 o), 16 fils.

    À lancer sur un vrai modèle, SSD au repos. Un fichier tout juste écrit ou lu est encore dans le cache du système
    et donne un débit trompeur (sauf en lecture directe)."""
    import random
    import time

    resultats = []
    for options in modes if modes is not None else modes_disponibles():
        with Lecteur(chemin, fils=fils, **options) as lecteur:
            if lecteur.taille < taille:
                raise ValueError(f"{chemin} : {lecteur.taille} octets, moins qu'une lecture ({taille})")
            hasard = random.Random(graine)
            places = min(nombre, 64)
            arene = tampon_aligne(places * taille)

            def demandes(k: int) -> list:
                return [(hasard.randrange((lecteur.taille - taille) // 32 + 1) * 32, taille,
                         arene[(i % places) * taille : (i % places + 1) * taille]) for i in range(k)]

            lecteur.lire_plusieurs(demandes(fils))       # mise en route des fils, non comptée
            liste = demandes(nombre)
            t0 = time.perf_counter()
            lecteur.lire_plusieurs(liste)
            duree = time.perf_counter() - t0
            resultats.append({"mode": lecteur.mode, "options": options, "lectures": nombre,
                              "octets_par_lecture": taille, "fils": fils, "secondes": duree,
                              "go_par_s": nombre * taille / duree / 1e9, "lectures_par_s": nombre / duree})
    return resultats


def _principal(arguments: list[str] | None = None) -> int:
    import argparse
    import json

    p = argparse.ArgumentParser(prog="python -m lumen_moteur.es.lecteur",
                                description="Banc du lecteur disque (lot S2) : débit de lectures au hasard, par mode.")
    p.add_argument("fichier", help="un gros fichier qui n'est pas dans le cache (un vrai modèle, SSD au repos)")
    p.add_argument("--taille", type=int, default=1_382_400, help="octets par lecture (un expert de Flash-Next Q2_0)")
    p.add_argument("--nombre", type=int, default=4_000, help="lectures par mode")
    p.add_argument("--fils", type=int, default=FILS, help="fils de lecture (8 à 16)")
    p.add_argument("--json", action="store_true", help="une ligne JSON par mode")
    a = p.parse_args(arguments)
    for r in banc(a.fichier, taille=a.taille, nombre=a.nombre, fils=a.fils):
        print(json.dumps(r, ensure_ascii=False) if a.json else
              f"{r['mode']} : {r['go_par_s']:.2f} Go/s, {r['lectures_par_s']:.0f} lectures/s "
              f"({r['lectures']} × {r['octets_par_lecture']} o, {r['fils']} fils)")
    return 0


if __name__ == "__main__":
    sys.exit(_principal())
