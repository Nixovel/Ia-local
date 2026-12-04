# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Répartition des couches d'un modèle entre la carte graphique et le processeur pour F-ggml (lot P3) : l'équivalent de
num_gpu d'Ollama, calculé d'après la mémoire libre de la carte (ggml_backend_dev_memory) au premier poids chargé
(CalculGgml.poids). Les poids choisis sont copiés une fois dans l'arène de la carte (graphe.AreneCarte), les autres
restent en mmap ; ggml_backend_sched calcule chaque opération là où sont ses poids (voir l'en-tête de graphe.py).

Ce qui va sur la carte
  - les N DERNIÈRES couches (blk.i, i < block_count) : le graphe d'un jeton passe une seule fois du processeur à la
    carte (couches 0 … L−N−1 sur le processeur, puis L−N … L−1 sur la carte) ;
  - la tête de sortie (output.weight, ou la table des mots quand elle sert aussi de sortie) et la norme finale, si elles
    tiennent : elles sont lues à chaque jeton, comme une couche, et prolongent la partie carte du graphe ;
  - les couches MTP (les nextn_predict_layers dernières de block_count) si on le demande (mtp=True : le planificateur,
    placement.planifier_carte, les y met quand la tête sert et qu'elle y paie) : juste après la tête de sortie, qu'elles
    relisent à chaque étape de brouillon, avec le cache KV de leur couche d'attention ; jamais sans la tête de sortie ;
  - pas la table des mots (get_rows ne lit que quelques lignes).
Le nombre de couches, la tête de sortie, les couches MTP et la marge sont choisis par le planificateur au chargement
(placement.planifier_carte : mémoire libre réelle de la carte, budget DXGI sous Windows, débits du micro-banc) ; sans
lui, repartir garde ses règles : la tête de sortie si elle tient, puis autant de couches que la place le permet.
Place laissée libre sur la carte
  - marge pour le contexte CUDA, les noyaux chargés, cuBLAS, les graphes rejoués et les tampons de calcul d'un long
    prompt : LUMEN_GGML_MARGE_CARTE Gio (défaut 1,75, mesuré : voir MARGE_DEFAUT) ;
  - cache KV des couches d'attention de la carte pour LUMEN_GGML_CONTEXTE_CARTE positions (défaut 4 096, en f16) ;
  - états des couches récurrentes (Gated DeltaNet, SSM) : ETAT_RECURRENT par couche.
  Au-delà (long contexte, instantanés), graphe.ReserveCarte range les tenseurs neufs en RAM dès qu'il resterait moins
  de 768 Mio libres sur la carte : sous Windows, le pilote ne refuse pas une allocation de trop, il « déborde » en RAM
  partagée et tout ralentit. Qwen3.8 27B, RTX 5080 (1,26 Gio déjà pris, vus par CUDA) : 50 couches sur 64 et la tête
  de sortie, pic de 15,13 Gio sur 15,89 pendant un prompt de 4 096 jetons ; 51 couches renvoyaient déjà des
  instantanés en RAM sous Lumen (MTP), et 52 montaient à 16,55 Go (nvidia-smi) pendant un long prompt.

Variables d'environnement
  LUMEN_GGML_COUCHES_CARTE   nombre de couches sur la carte au lieu du calcul (0 : aucune ; « tout » : toutes)
  LUMEN_GGML_SORTIE_CARTE    1 / 0 : tête de sortie sur la carte ou non (défaut : oui si elle tient)
  LUMEN_GGML_MARGE_CARTE     Gio laissés libres sur la carte (défaut 1,75)
  LUMEN_GGML_CONTEXTE_CARTE  positions de cache KV prévues pour les couches de la carte (défaut 4 096)
  LUMEN_GGML_LIBRE_CARTE     Mio que nos tenseurs laissent toujours libres sur la carte (défaut 768, graphe.py)
  LUMEN_GGML_PLANIFICATEUR   0 : repartir seul au chargement, sans le planificateur (ni micro-banc, ni tête MTP sur la
                             carte, ni budget DXGI) ; ces variables-ci l'emportent toujours sur ses choix

Compiler ggml avec CUDA sous Windows : outils/compiler_ggml_cuda.ps1 (MSVC + nvcc, dossier build-windows-x64-cuda),
puis LUMEN_CALCUL=ggml-cuda.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, Mapping

COUCHE = re.compile(r"^blk\.(\d+)\.")
GIO = 1 << 30
MIO = 1 << 20
MARGE_DEFAUT = 1.75                   # Gio : mesuré sur le 27B (RTX 5080, Windows), au-delà des poids, du cache et des
                                      # états : contexte CUDA et noyaux chargés ≈ 0,5, cuBLAS et premiers graphes ≈ 0,45,
                                      # graphes rejoués ≈ 0,2, tampons d'un prompt de 4 096 jetons ≈ 0,5 (pic 1,66)
CONTEXTE_DEFAUT = 4096                # positions de cache KV prévues ; au-delà, un cache qui grandit va en RAM plutôt que
                                      # de faire déborder la carte (graphe.ReserveCarte)
ETAT_RECURRENT = 8 * MIO              # par couche GDN ou SSM : l'état (≈ 3,1 Mio pour le 27B) et une part des instantanés
                                      # de conversation du générateur (sur la carte tant qu'elle a de la place, en RAM
                                      # sinon). 27B sous Lumen (MTP actif) : 50 couches 11,1 à 11,7 jetons/s, 51 : 10,2
                                      # (instantanés renvoyés en RAM), 49 : 10,2 à 10,7
PETIT = 1 << 20                       # valeurs : un tenseur plus petit (normes, biais…) est prévu en f32 (F.poids dense)
VAR_COUCHES = "LUMEN_GGML_COUCHES_CARTE"
VAR_SORTIE = "LUMEN_GGML_SORTIE_CARTE"
VAR_MARGE = "LUMEN_GGML_MARGE_CARTE"
VAR_CONTEXTE = "LUMEN_GGML_CONTEXTE_CARTE"
OUI = ("1", "oui", "vrai", "true", "yes")
NON = ("0", "non", "faux", "false", "no")


@dataclass(frozen=True)
class Repartition:
    """Ce qui va sur la carte. noms : les tenseurs à y copier ; octets : leur place prévue (bourrage compris).
    mtp : les couches MTP y sont (octets_mtp de poids, comptés dans octets)."""
    carte: str
    couches: tuple[int, ...]
    nb_couches: int
    sortie: bool
    noms: frozenset
    octets: int
    reserve_kv: int
    marge: int
    libre: int
    totale: int
    impose: bool
    mtp: bool = False
    octets_mtp: int = 0

    def explication(self) -> str:
        n = len(self.couches)
        if not n and not self.sortie:
            return (f"aucune couche sur la carte {self.carte} ({_gio(self.libre)} libres sur {_gio(self.totale)}, "
                    f"marge {_gio(self.marge)})")
        quelles = f"{self.couches[0]}…{self.couches[-1]}" if n else "aucune"
        avec = [t for t, oui in (("tête de sortie", self.sortie), ("tête MTP", self.mtp)) if oui]
        return (f"{n} couches sur {self.nb_couches} sur la carte {self.carte} (blk {quelles}"
                f"{', ' + ' et '.join(avec) + (' comprises' if len(avec) > 1 else ' comprise') if avec else ''}) : "
                f"{_gio(self.octets)} de poids, "
                f"{_gio(self.reserve_kv)} prévus pour le cache et les états, marge {_gio(self.marge)} ; "
                f"{_gio(self.libre)} libres sur {_gio(self.totale)}" + (" (nombre imposé)" if self.impose else ""))

    def vers_dict(self) -> dict:
        return {"carte": self.carte, "couches_carte": len(self.couches), "couches": self.nb_couches,
                "premiere": self.couches[0] if self.couches else None, "sortie_carte": self.sortie,
                "mtp_carte": self.mtp, "octets_mtp": self.octets_mtp,
                "octets_poids": self.octets, "reserve_kv": self.reserve_kv, "marge": self.marge,
                "libre": self.libre, "totale": self.totale, "impose": self.impose}


def _gio(octets: int) -> str:
    return f"{octets / GIO:.1f} Gio".replace(".", ",")


def _flottant(env: Mapping[str, str], cle: str, defaut: float) -> float:
    try:
        return float(str(env.get(cle, "")).strip().replace(",", ".") or defaut)
    except ValueError:
        return defaut


def _elements(t) -> int:
    n = 1
    for d in t.dims:
        n *= int(d)
    return n


def couches_mtp(tenseurs: Mapping[str, object], meta: Mapping) -> list[int]:
    """Numéros des couches MTP (nextn) présentes : les nextn_predict_layers dernières de block_count."""
    arch = str(meta.get("general.architecture", ""))
    total = int(meta.get(f"{arch}.block_count", 0) or 0)
    n = int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
    if n <= 0 or total <= 0:
        return []
    presentes = {int(m.group(1)) for m in map(COUCHE.match, tenseurs) if m}
    return [c for c in range(total - n, total) if c in presentes]


def repartir(tenseurs: Mapping[str, object], meta: Mapping, libre: int, totale: int,
             octets_carte: Callable[[object], int], nom_carte: str = "", environ: Mapping[str, str] | None = None,
             exclus: Callable[[str], bool] | None = None, *, mtp: bool = False, sortie: bool | None = None,
             couches_max: int | None = None, marge: int | None = None) -> Repartition:
    """
    tenseurs : nom → tenseur GGUF (dims dans l'ordre de ggml, nom_type, nb_octets) ; meta : en-tête GGUF ;
    libre, totale : mémoire de la carte (octets) ; octets_carte(t) : place d'un tenseur stocké dans un tampon de la
    carte (lignes quantifiées complétées). exclus(nom) : tenseurs que l'architecture place elle-même (lot P4, qwen4exp :
    experts routés et table n-gram), ni comptés ni copiés ici. Rend la Repartition (voir l'en-tête du module).
    Choix du planificateur (placement.planifier_carte), que les variables d'environnement l'emportent sur eux :
      mtp          couches MTP sur la carte (avec la tête de sortie ; si elles tiennent, avant les couches) ;
      sortie       False : tête de sortie sur le processeur ; True ou None : sur la carte si elle tient ;
      couches_max  au plus ce nombre de couches (toujours dans la place disponible) ;
      marge        octets laissés libres sur la carte (défaut : LUMEN_GGML_MARGE_CARTE, sinon MARGE_DEFAUT Gio).
    """
    env = os.environ if environ is None else environ
    arch = str(meta.get("general.architecture", ""))
    par_couche: dict[int, list[str]] = {}
    for nom in tenseurs:
        if exclus is not None and exclus(nom):
            continue
        m = COUCHE.match(nom)
        if m:
            par_couche.setdefault(int(m.group(1)), []).append(nom)
    nb = int(meta.get(f"{arch}.block_count", 0) or 0) or (max(par_couche) + 1 if par_couche else 0)
    nb -= int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)      # têtes MTP comptées dans block_count (qwen35)
    couches = [c for c in sorted(par_couche) if c < nb]
    mtp_c = [c for c in couches_mtp(tenseurs, meta) if c in par_couche] if mtp else []
    contexte = max(0, int(_flottant(env, VAR_CONTEXTE, CONTEXTE_DEFAUT)))
    if str(env.get(VAR_MARGE, "")).strip() or marge is None:
        marge = int(max(0.0, _flottant(env, VAR_MARGE, MARGE_DEFAUT)) * GIO)
    marge = max(0, int(marge))

    def place(nom: str) -> int:
        t = tenseurs[nom]
        octets = int(octets_carte(t))
        if _elements(t) <= PETIT:                       # norme ou biais : chargé en f32 (F.poids dense)
            octets = max(octets, 4 * _elements(t))
        return octets

    def reserve(c: int) -> int:
        """Cache KV (f16, `contexte` positions) d'une couche d'attention, ou état d'une couche récurrente."""
        k, v = tenseurs.get(f"blk.{c}.attn_k.weight"), tenseurs.get(f"blk.{c}.attn_v.weight")
        if k is not None and v is not None and len(k.dims) == 2 and len(v.dims) == 2:
            return (int(k.dims[1]) + int(v.dims[1])) * 2 * contexte
        if any(".ssm_" in n for n in par_couche[c]):
            return ETAT_RECURRENT
        return 0

    if "output.weight" in tenseurs:
        noms_sortie = ["output.weight"]
    elif "token_embd.weight" in tenseurs:                # plongements liés : la table sert aussi de sortie
        noms_sortie = ["token_embd.weight"]
    else:
        noms_sortie = []
    noms_sortie += [n for n in ("output_norm.weight", "output_norm.bias") if n in tenseurs]
    # mélangeur final des hyper-connexions (qwen4exp) : il tient lieu de norme de sortie
    noms_sortie += sorted(n for n in tenseurs if n.startswith("output_hc_"))

    impose_couches = str(env.get(VAR_COUCHES, "")).strip().lower()
    n_impose: int | None = None
    if impose_couches in ("tout", "toutes", "all"):
        n_impose = len(couches)
    elif impose_couches.lstrip("-").isdigit():
        n_impose = max(0, min(len(couches), int(impose_couches)))
    impose_sortie = str(env.get(VAR_SORTIE, "")).strip().lower()
    # LUMEN_GGML_SORTIE_CARTE=1 la force ; le planificateur ne peut que l'écarter (sortie=False)
    sortie_voulue = True if impose_sortie in OUI else False if (impose_sortie in NON or sortie is False) else None
    plafond = len(couches) if couches_max is None else max(0, int(couches_max))

    budget = libre - marge
    choisis: list[int] = []
    noms: list[str] = []
    octets = kv = 0
    sortie_carte = False
    octets_sortie = sum(place(n) for n in noms_sortie) if noms_sortie else 0
    if noms_sortie and sortie_voulue is not False:
        if sortie_voulue or (n_impose is not None and n_impose > 0) or (n_impose is None
                                                                         and octets_sortie <= budget):
            sortie_carte = True
            noms += noms_sortie
            octets += octets_sortie
    # Couches MTP : relues à chaque étape de brouillon avec la tête de sortie, donc seulement avec elle
    sur_carte_mtp, octets_mtp = False, 0
    if mtp_c and (sortie_carte or not noms_sortie):
        poids_m = sum(place(n) for c in mtp_c for n in par_couche[c])
        kv_m = sum(reserve(c) for c in mtp_c)
        if n_impose is not None or octets + kv + poids_m + kv_m <= budget:
            sur_carte_mtp, octets_mtp = True, poids_m
            noms += [n for c in mtp_c for n in par_couche[c]]
            octets += poids_m
            kv += kv_m
    for c in reversed(couches):
        poids_c = sum(place(n) for n in par_couche[c])
        kv_c = reserve(c)
        if n_impose is not None:
            if len(choisis) >= n_impose:
                break
        elif len(choisis) >= plafond or octets + kv + poids_c + kv_c > budget:
            break
        choisis.append(c)
        noms += par_couche[c]
        octets += poids_c
        kv += kv_c
    choisis.sort()
    return Repartition(carte=nom_carte, couches=tuple(choisis), nb_couches=len(couches), sortie=sortie_carte,
                       noms=frozenset(noms), octets=octets, reserve_kv=kv, marge=marge, libre=int(libre),
                       totale=int(totale), impose=n_impose is not None, mtp=sur_carte_mtp, octets_mtp=octets_mtp)


__all__ = ["Repartition", "couches_mtp", "repartir", "VAR_CONTEXTE", "VAR_COUCHES", "VAR_MARGE", "VAR_SORTIE"]
