# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Mémoire du Mac et réglage « auto » du moteur (décembre 2026, branche opti-ecriture ; docs/mlx-et-ssd.md § 15).

En mode « auto », le moteur part du réglage econome et agrandit l'arène des experts (cache sur le SSD, le premier levier
de la vitesse d'écriture : 5,0 → 5,67 Gio = +6 à +8 % de jetons/s, econome → rapide = +28 % mesurés) quand la mémoire du
Mac est VRAIMENT libre, par paliers, jusqu'à la taille du mode rapide ; il la rend dès que la pression monte. Jamais au
prix d'un échange sur le disque provoqué par Lumen : la mémoire des experts est câblée (mx.set_wired_limit), macOS ne
peut ni la compresser ni l'échanger, et le reste du système devrait alors s'échanger à sa place.

  releve()                    un relevé du système (macOS ; None ailleurs) : niveau de pression du noyau
                              (kern.memorystatus_vm_pressure_level : 1 normal, 2 avertissement, 4 critique), mémoire
                              récupérable sans compression ni échange (pages libres, spéculatives, purgeables, et pages
                              inactives adossées à des fichiers), pages échangées sur le disque et pages compressées
                              (compteurs cumulés : c'est leur croissance qui compte, pas l'échange déjà fait par d'autres
                              applications avant), échange utilisé.
  Arbitre                     la décision, sans effet de bord (tests) : à chaque relevé, le bonus d'arène voulu (Gio, au-
                              dessus de l'arène econome), avec hystérésis :
        monter  : seulement si TOUS les relevés des MONTEE_S dernières secondes le permettent (niveau normal, aucun
                  échange ni compression qui grimpe, assez de mémoire récupérable pour le bonus ET MARGE_HAUTE de plus),
                  par paliers de PAS_GIO, jamais moins de PAS_GIO d'un coup, et pas avant ATTENTE_S (doublée à chaque
                  descente forcée, jusqu'à ATTENTE_MAX_S) après une descente ;
        descendre : dès qu'un relevé montre une pression (niveau ≥ 2, échange qui grimpe de plus de ECHANGE_PAGES pages
                  entre deux relevés, ou compression qui grimpe de plus de COMPRESSION_PAGES) : bonus rendu en entier ;
                  sinon, si la mémoire récupérable passe sous MARGE_BASSE, le bonus rendu jusqu'à revenir à MARGE_HAUTE.
                  La descente est urgente (faite entre deux jetons d'une réponse en cours, generateur.py).
  lire_reglages(env)          réglages du mode auto (LUMEN_AUTO_*), pour les essais et les mesures.

Rien n'importe MLX ici.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
import time
from dataclasses import dataclass, field

GIO = 1 << 30
PAS_GIO = 1.0               # l'arène grandit par paliers d'au moins 1 Gio (un redimensionnement relit ce qu'elle garde)
MARGE_HAUTE = 6.0           # Gio récupérables à laisser au système et aux applications après une montée…
MARGE_BASSE = 3.0           # … et en deçà desquels le bonus est rendu (hystérésis : 3 Gio entre les deux)
MONTEE_S = 60.0             # secondes de calme (tous les relevés favorables) avant de monter
ATTENTE_S = 300.0           # après une descente forcée, pas de montée avant tant de secondes…
ATTENTE_MAX_S = 1800.0      # … doublées à chaque nouvelle descente forcée, jusqu'à 30 min
ECHANGE_PAGES = 256         # pages (16 Kio) échangées sur le disque entre deux relevés au-delà desquelles on descend
COMPRESSION_PAGES = 16384   # pages compressées en plus entre deux relevés (256 Mio) au-delà desquelles on descend
PERIODE_S = 5.0             # un relevé toutes les 5 s (2 s quand un bonus est pris : on réagit plus vite)
PERIODE_BONUS_S = 2.0


@dataclass
class Releve:
    t: float
    niveau: int                 # kern.memorystatus_vm_pressure_level : 1 normal, 2 avertissement, 4 critique
    recuperable: int            # octets récupérables sans compresser ni échanger
    echanges: int               # pages échangées sur le disque depuis le démarrage (cumul)
    compressees: int            # pages confiées au compresseur depuis le démarrage (cumul « Compressions »)
    echange_utilise: int = 0    # octets de l'échange occupés (vm.swapusage), pour le journal
    libres: int = 0             # octets de pages libres (pour le journal)

    def vers_dict(self) -> dict:
        return {"niveau": self.niveau, "recuperable_gio": round(self.recuperable / GIO, 2),
                "libres_gio": round(self.libres / GIO, 2), "echange_utilise_gio": round(self.echange_utilise / GIO, 2)}


# ---------------------------------------------------------------------------------------------------------------------
# Relevés (macOS : sysctl et host_statistics64 par ctypes, sans lancer de processus)

class _VmStatistics64(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint32) for n in ("free_count", "active_count", "inactive_count", "wire_count")] + [
        (n, ctypes.c_uint64) for n in ("zero_fill_count", "reactivations", "pageins", "pageouts", "faults",
                                       "cow_faults", "lookups", "hits", "purges")] + [
        (n, ctypes.c_uint32) for n in ("purgeable_count", "speculative_count")] + [
        (n, ctypes.c_uint64) for n in ("decompressions", "compressions", "swapins", "swapouts")] + [
        (n, ctypes.c_uint32) for n in ("compressor_page_count", "throttled_count", "external_page_count",
                                       "internal_page_count")] + [
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64)]


class _XswUsage(ctypes.Structure):
    _fields_ = [("xsu_total", ctypes.c_uint64), ("xsu_avail", ctypes.c_uint64), ("xsu_used", ctypes.c_uint64),
                ("xsu_pagesize", ctypes.c_uint32), ("xsu_encrypted", ctypes.c_bool)]


_LIBC = None


def _libc():
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL(ctypes.util.find_library("c") or "/usr/lib/libSystem.B.dylib", use_errno=True)
    return _LIBC


def _sysctl(nom: str, ctype):
    v = ctype()
    taille = ctypes.c_size_t(ctypes.sizeof(v))
    if _libc().sysctlbyname(nom.encode(), ctypes.byref(v), ctypes.byref(taille), None, ctypes.c_size_t(0)) != 0:
        raise OSError(ctypes.get_errno(), f"sysctl {nom}")
    return v


def releve() -> Releve | None:
    """Un relevé de la mémoire du Mac, ou None (autre système, ou appel refusé)."""
    if sys.platform != "darwin":
        return None
    try:
        libc = _libc()
        page = int(_sysctl("vm.pagesize", ctypes.c_uint64).value) or 16384
        niveau = int(_sysctl("kern.memorystatus_vm_pressure_level", ctypes.c_int).value)
        echange = _sysctl("vm.swapusage", _XswUsage)
        stats = _VmStatistics64()
        n = ctypes.c_uint32(ctypes.sizeof(stats) // 4)
        libc.mach_host_self.restype = ctypes.c_uint32
        # HOST_VM_INFO64 = 4
        if libc.host_statistics64(libc.mach_host_self(), 4, ctypes.byref(stats), ctypes.byref(n)) != 0:
            return None
    except (OSError, AttributeError):
        return None
    # Récupérable sans compression ni échange : libres, spéculatives, purgeables, et les pages inactives adossées à des
    # fichiers (au plus les pages de fichiers : les inactives anonymes devraient être compressées ou échangées)
    inactives_fichiers = min(int(stats.inactive_count), int(stats.external_page_count))
    recuperable = (int(stats.free_count) + int(stats.speculative_count) + int(stats.purgeable_count)
                   + inactives_fichiers) * page
    return Releve(t=time.monotonic(), niveau=niveau, recuperable=recuperable, echanges=int(stats.swapouts),
                  compressees=int(stats.compressions), echange_utilise=int(echange.xsu_used),
                  libres=int(stats.free_count) * page)


# ---------------------------------------------------------------------------------------------------------------------
# Décision (sans effet de bord)

@dataclass
class Reglages:
    pas_gio: float = PAS_GIO
    marge_haute: float = MARGE_HAUTE
    marge_basse: float = MARGE_BASSE
    montee_s: float = MONTEE_S
    attente_s: float = ATTENTE_S
    attente_max_s: float = ATTENTE_MAX_S
    echange_pages: int = ECHANGE_PAGES
    compression_pages: int = COMPRESSION_PAGES


def lire_reglages(env=None) -> Reglages:
    """Réglages du mode auto ; LUMEN_AUTO_MARGE_HAUTE, LUMEN_AUTO_MARGE_BASSE (Gio), LUMEN_AUTO_MONTEE_S,
    LUMEN_AUTO_ATTENTE_S les changent (essais, mesures)."""
    env = os.environ if env is None else env
    r = Reglages()
    for nom, attr in (("LUMEN_AUTO_MARGE_HAUTE", "marge_haute"), ("LUMEN_AUTO_MARGE_BASSE", "marge_basse"),
                      ("LUMEN_AUTO_MONTEE_S", "montee_s"), ("LUMEN_AUTO_ATTENTE_S", "attente_s")):
        v = str(env.get(nom, "") or "").strip()
        if v:
            try:
                setattr(r, attr, float(v))
            except ValueError:
                pass
    return r


@dataclass
class Arbitre:
    """Bonus d'arène voulu (Gio) d'après les relevés successifs (voir l'en-tête). bonus_max : écart entre l'arène du
    mode rapide et celle du mode econome."""
    bonus_max: float
    reglages: Reglages = field(default_factory=Reglages)
    bonus: float = 0.0                          # bonus en place (appliqué par l'appelant : appliquer)
    historique: list = field(default_factory=list)   # (relevé, bonus possible) des MONTEE_S dernières secondes
    precedent: Releve | None = None
    descente_t: float | None = None             # dernière descente forcée (pression)
    attente_s: float = 0.0                      # attente avant la prochaine montée
    raison: str = "démarrage"

    def _pression(self, r: Releve) -> str:
        """La pression montrée par ce relevé (texte), ou ""."""
        if r.niveau >= 2:
            return f"pression du système (niveau {r.niveau})"
        p = self.precedent
        if p is not None:
            if r.echanges - p.echanges > self.reglages.echange_pages:
                return f"échange sur le disque qui grimpe (+{(r.echanges - p.echanges) * 16 // 1024} Mio)"
            if r.compressees - p.compressees > self.reglages.compression_pages:
                return f"compression qui grimpe (+{(r.compressees - p.compressees) * 16 // 1024} Mio)"
        return ""

    def _paliers(self, gio: float) -> float:
        pas = self.reglages.pas_gio
        return max(0.0, min(self.bonus_max, int(max(0.0, gio) / pas) * pas))

    def decider(self, r: Releve) -> tuple[float, bool]:
        """Le bonus voulu après ce relevé, et s'il faut l'appliquer tout de suite (descente urgente)."""
        g = self.reglages
        pression = self._pression(r)
        self.precedent = r
        recuperable = r.recuperable / GIO
        # Bonus possible d'après ce relevé : la mémoire récupérable compte déjà le bonus en place comme occupé
        possible = 0.0 if pression else self._paliers(self.bonus + recuperable - g.marge_haute)
        self.historique.append((r.t, possible))
        # Fenêtre : MONTEE_S, plus deux périodes de relevé (les relevés ne tombent pas pile à MONTEE_S)
        self.historique = [(t, b) for t, b in self.historique if r.t - t <= g.montee_s + 2 * PERIODE_S]
        if self.bonus > 0 and pression:
            self._forcee(r.t, pression)
            return 0.0, True
        if self.bonus > 0 and recuperable < g.marge_basse:
            voulu = self._paliers(self.bonus - (g.marge_haute - recuperable))
            self._forcee(r.t, f"mémoire récupérable sous {g.marge_basse:g} Gio ({recuperable:.1f} Gio)")
            return voulu, True
        # Montée : tous les relevés de la fenêtre la permettent, fenêtre pleine, attente écoulée
        if self.historique and r.t - self.historique[0][0] >= g.montee_s \
                and (self.descente_t is None or r.t - self.descente_t >= self.attente_s):
            sur = min(b for _, b in self.historique)
            if sur >= self.bonus + g.pas_gio:
                self.raison = f"mémoire libre ({recuperable:.1f} Gio récupérables, niveau {r.niveau})"
                return sur, False
        return self.bonus, False

    def _forcee(self, t: float, raison: str) -> None:
        g = self.reglages
        self.attente_s = g.attente_s if self.descente_t is None else min(g.attente_max_s, max(g.attente_s,
                                                                                              2 * self.attente_s))
        self.descente_t = t
        self.historique.clear()
        self.raison = raison

    def appliquer(self, bonus: float) -> None:
        """Le bonus a été mis en place (ou refusé : l'appelant redonne celui en place)."""
        self.bonus = float(bonus)

    def resume(self) -> dict:
        return {"bonus_gio": self.bonus, "bonus_max_gio": round(self.bonus_max, 2), "raison": self.raison,
                "attente_s": round(self.attente_s), "releve": None if self.precedent is None else self.precedent.vers_dict()}


__all__ = ["Arbitre", "Releve", "Reglages", "lire_reglages", "releve"]
