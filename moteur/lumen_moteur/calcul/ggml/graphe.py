# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Moteur de graphes de F-ggml (lot C2, docs/multiplateforme.md § 4 et § 11) : ce qui se cache derrière les opérations de
CalculGgml (calcul.py). Processeur seulement dans ce lot ; l'ordonnanceur multi-puces est en place pour la carte.

Modèle paresseux, comme MLX
  Chaque opération de F crée un Noeud Python (type, forme, une fonction qui construira le tenseur ggml, ses sources)
  et rend une poignée Tenseur. Rien n'est calculé avant vers_numpy, calculer ou calculer_async : on construit alors
  UN graphe ggml avec tout ce qui manque, on le calcule, et l'on garde (« matérialise ») :
    - les tenseurs demandés ;
    - les tenseurs de ce graphe que le Python tient encore (poignée vivante : états de couches, cache KV…).
  Un tenseur matérialisé devient une feuille (Stockage + décalage + pas) et lâche son graphe : le suivant repart de
  lui. Les vues (reshape, permute, vue) d'un tenseur matérialisé sont des feuilles tout de suite, sans calcul.
  Matérialiser coûte une copie (ggml_cpy dans un Stockage neuf), sauf pour une vue d'une feuille existante :
  set_rows écrit sur place dans le cache KV, et son résultat EST le cache (aucune copie).

Mémoire
  Stockage   mémoire d'un seul tenant et son tampon ggml : RAM alignée prise dans une réserve (blocs réutilisés), ou
             mémoire d'autrui sans copie (poids GGUF en mmap : ggml_backend_cpu_buffer_from_ptr). La réserve rend
             les blocs à la mort de leur Stockage : deux appels successifs d'un graphe rejoué alternent entre deux blocs.
  Les tampons de calcul (activations intermédiaires) sont ceux de ggml_backend_sched, réutilisés d'un graphe à
  l'autre.
  Poids réarrangés (Moteur.rearranger) : les matrices (2 axes) lues par mul_mat dans un format que ggml sait
  entrelacer sur CE processeur (Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, MXFP4… : lignes par 4 ou 8 pour les noyaux
  i8mm, dotprod, AVX2, AVX-512) sont copiés dans le tampon « CPU_REPACK » de ggml (le type de tampon « extra » du
  backend processeur ; llama.cpp et Ollama le font par défaut) : la lecture d'un prompt va ≈ 2 fois plus vite, un
  jeton seul aussi vite. Une copie en RAM (≈ la taille du modèle), après quoi le mmap d'origine rend ses pages ;
  bornée à 85 % de la mémoire disponible ; LUMEN_GGML_REARRANGER=0 la coupe. Cette copie ne se lit que par mul_mat
  (supports_op de ggml) : get_rows et dense gardent les octets d'origine (PoidsGgml.noeud). Même arrondi que
  l'ancien chemin, bit à bit : calcul.lin complète chaque lot jusqu'à un multiple de 4 lignes (noyau gemm de
  repack.cpp ; son noyau gemv arrondit autrement). Les experts empilés (3 axes, mul_mat_id) ne sont pas réarrangés :
  mul_mat_id réarrangé n'a que le noyau gemv, qui n'arrondit pas comme l'ancien chemin.

Calcul dans un fil à part
  Un seul fil de calcul (Travailleur) exécute les graphes dans l'ordre où on les lui donne (file FIFO) ; ctypes
  relâche le GIL pendant le calcul, et le Python prépare la suite. Chaque Stockage connaît le dernier travail qui
  l'écrit : une lecture par le Python (vers_numpy) l'attend ; une écriture par le Python (ecrire) attend tout.
  Toutes les opérations sur un graphe en cours (allocation, rebranchement des entrées) se font dans ce fil.

Graphes rejoués (Rejouable, F.rejouable)
  La fonction (une étape de génération) est tracée une fois par signature (formes et types des arguments) : ses
  arguments deviennent des feuilles « à rebrancher », ses sorties des copies vers des Stockage neufs (ou des vues
  des arguments : cache KV écrit par set_rows). Le graphe est alloué une fois, dans son propre ordonnanceur. À
  chaque appel : on rebranche l'adresse des arguments qui ont changé (tenseur ggml et vues qui en dépendent), on
  prend des Stockage neufs pour les sorties, et on lance le calcul ; le Python de la fonction ne tourne plus.

Aucune assertion de ggml ne doit échouer : elles ARRÊTENT le processus. Les opérations vérifient formes et types
en Python avant de créer un nœud (calcul.py), chaque nœud construit est comparé à la forme attendue, chaque vue est
bornée avant ggml_view_4d, et chaque nœud d'un graphe est vérifié par ggml_backend_supports_op avant le calcul.

Nombre de fils : LUMEN_GGML_FILS, sinon les cœurs performants que le processus peut occuper (coeurs_performants :
affinité et quota cgroup sous Linux, classe d'efficacité des cœurs sous Windows ; fils_par_defaut), pour la
génération (bornée par la mémoire ; sur puce Apple, les cœurs performants plus autant d'économes :
fils_generation_apple) ; pour un graphe qui lit un lot de jetons (prompt ; Moteur.est_un_lot : un produit
d'au moins LOT_LECTURE lignes), LUMEN_GGML_FILS_LECTURE, sinon tous les cœurs physiques (fils_lecture_par_defaut : la
lecture est bornée par le calcul). Moteur.regler_fils(n, lecture) règle UN réservoir de fils persistant de ggml, du
plus grand des deux (aucune création de fil par graphe), et le fil de calcul donne à chaque graphe le nombre de son
genre ; banc.py sait choisir le meilleur nombre pour la génération. Réglages de diagnostic, éteints par défaut :
LUMEN_GGML_AFFINITE=coeurs (Windows : un fil épinglé par cœur physique, masque_affinite) et LUMEN_GGML_PRIORITE=haute
(priorite_fils). Mesuré sur Ryzen 7 9800X3D (27B, 14 couches au processeur) : ni l'un ni l'autre, ni 6, 7 ou 12 fils
au lieu de 8, ne changent la génération à 1 % près (les produits y lisent déjà ≈ 55 Go/s, le plafond d'un seul CCD) ;
16 fils (hyperthreading) la ralentissent de 75 %.

Carte graphique (lot P3, CUDA : Moteur(carte="cuda"), répartition des couches dans carte.py)
  - Moteur : le backend de la carte AVANT celui du processeur dans _backends (ggml_backend_sched donne la priorité
    aux premiers), tampons de calcul du processeur en RAM épinglée (type de tampon hôte de la carte : copies DMA) ;
    l'ordonnanceur partagé et ceux des traces viennent de nouvel_ordonnanceur.
  - Stockage sur la carte (puce = 1) : bloc d'une ReserveCarte (tampon du type de la carte, réutilisé d'un jeton à
    l'autre : un cudaFree synchronise la carte) ou place dans une AreneCarte (poids copiés une fois) ; lecture et
    écriture par ggml_backend_tensor_get / _set (Stockage.lire, Stockage.ecrire) au lieu de vue_hote et memmove.
  - Où se calcule une opération : ggml_backend_sched le décide d'après les tampons. Avec une carte, tous les
    tampons de poids (mmap, CPU_REPACK, arène de la carte) sont marqués GGML_BACKEND_BUFFER_USAGE_WEIGHTS : une
    opération qui lit un poids va sur la puce du poids (« 1.wgt »), et un produit d'au moins 32 lignes par un poids
    en RAM part sur la carte avec une copie du poids (« 1.off » : lecture des prompts).
  - Où se range un tenseur matérialisé : Noeud.puce, l'affinité du nœud (la puce des poids qu'il lit, sinon la plus
    haute de ses sources). Un cache KV (CalculGgml.cache_kv) va sur la puce du dernier poids lu par le Python
    (puce_courante, remise à 0 à chaque calcul soumis). Sans carte tout vaut 0 : rien ne change.
  - Construction.verifier : un nœud rangé sur la carte doit être pris en charge par la carte (sinon ggml s'arrête :
    « pre-allocated tensor … that cannot run the operation »).
  - Graphes rejoués : la puce de chaque argument entre dans la signature (l'ordonnanceur place les copies entre
    puces une fois pour toutes, à l'allocation, et réécrit pour cela les sources du graphe tracé). CUDA graphs
    (ggml compilé avec GGML_CUDA_GRAPHS) : ggml_backend_sched numérote chaque morceau à l'allocation, et ggml-cuda
    rejoue ensuite le graphe capturé sans rien revérifier. Un tampon de la carte n'est donc JAMAIS rebranché : l'adresse
    d'un argument rangé sur la carte entre aussi dans la signature (adresse neuve : graphe neuf ; caches et états
    écrits sur place gardent la leur d'un jeton à l'autre), et les sorties neuves d'un graphe rejoué vont en RAM (le
    cpy se fait dans un morceau du processeur, hors du graphe capturé). Au plus TRACES_MAX graphes par fonction.
  - Feuilles rebranchées d'un graphe rejoué (en RAM seulement, voir ci-dessus) : écriture directe de data et buffer.
"""
from __future__ import annotations

import ctypes
import itertools
import os
import platform
import queue
import struct as _struct
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ...gguf import TYPES as TYPES_GGUF
from . import _lib as L

# Types de F → ggml_type, et formats GGUF → ggml_type (mêmes codes)
TYPES_F = {"f32": L.GGML_TYPE_F32, "f16": L.GGML_TYPE_F16, "bf16": L.GGML_TYPE_BF16, "i32": L.GGML_TYPE_I32,
           "q8_0": L.GGML_TYPE_Q8_0}
NOMS_F = {v: k for k, v in TYPES_F.items()}
CODES_GGUF = {nom: code for code, (nom, _, _) in TYPES_GGUF.items()}
ALIGNEMENT = 64                       # octets ; ggml en demande 32 (TENSOR_ALIGNMENT)
RESERVE_MAX = 512 << 20               # octets gardés au plus dans la réserve de blocs
TAILLE_ORDONNANCEUR = 16384           # tenseurs par graphe dans l'ordonnanceur partagé (agrandi au besoin)
LOT_LECTURE = 32                      # lignes d'activations d'un produit à partir desquelles un graphe « lit un lot »
TRACES_MAX = 8                        # graphes rejoués gardés par fonction (signatures : paliers de cache, puces…)
PART_BUDGET_REARRANGE = 0.85          # poids réarrangés : au plus 85 % de la mémoire disponible au premier poids
MARGE_HYBRIDE = 2 << 30               # mode hybride : place laissée au cache KV, aux instantanés et aux tampons
RESERVE_CARTE_MAX = 1 << 30           # octets de la carte gardés au plus dans la réserve de blocs
LIBRE_CARTE = 768 << 20               # octets laissés libres sur la carte par nos tenseurs (voir ReserveCarte) : les
                                      # tampons de ggml montent d'≈ 0,6 Gio pendant un prompt de 4 096 jetons (27B)
ALIGNEMENT_CARTE = 256                # octets ; CUDA en demande 128
BOURRAGE_CARTE = 1024                 # octets en fin de bloc : ggml-cuda complète les lignes quantifiées jusqu'à un
                                      # multiple de 512 valeurs (get_alloc_size), au plus ≈ 550 octets
_TENSEUR_ = L.ggml_tensor


class ErreurCalcul(RuntimeError):
    """Un graphe n'a pas pu être alloué ou calculé ; le message dit pourquoi, en français."""


def struct(adresse: int) -> L.ggml_tensor:
    return _TENSEUR_.from_address(adresse)


# ---------------------------------------------------------------------------------------------------------------
# Fils de calcul

CGROUP = Path("/sys/fs/cgroup")                 # hiérarchie des cgroups (Linux)
CGROUP_PROCESSUS = Path("/proc/self/cgroup")    # cgroups du processus
SYSFS_CPU = Path("/sys/devices/system/cpu")     # topologie des processeurs (Linux)


def _sous_chemins(base: Path, chemin: str) -> list[Path]:
    """base/chemin puis chacun de ses parents jusqu'à base : le quota d'un parent vaut aussi pour ses enfants."""
    parties = [p for p in chemin.strip("/").split("/") if p and p not in (".", "..")]
    return [base.joinpath(*parties[:i]) for i in range(len(parties), -1, -1)]


def _cgroups_du_processus(fichier: Path) -> dict[str, str]:
    """{contrôleur: chemin} lu dans /proc/self/cgroup (« 0::/chemin » en v2 : contrôleur « » ; « 4:cpu,cpuacct:/x »
    en v1). Vide si le fichier est absent ou illisible."""
    groupes: dict[str, str] = {}
    try:
        lignes = fichier.read_text().splitlines()
    except OSError:
        return groupes
    for ligne in lignes:
        morceaux = ligne.split(":", 2)
        if len(morceaux) == 3:
            for controleur in morceaux[1].split(",") if morceaux[1] else [""]:
                groupes.setdefault(controleur, morceaux[2] or "/")
    return groupes


def _lire_quota(fichier: Path, periode: Path | None = None) -> float | None:
    """Processeurs permis par un fichier de quota : v2 « cpu.max » (« 500000 100000 », ou « max 100000 » sans quota) ;
    v1 « cpu.cfs_quota_us » (-1 sans quota) avec `periode` (« cpu.cfs_period_us »). None sans quota ou illisible."""
    try:
        champs = fichier.read_text().split()
        if periode is not None:
            champs = champs[:1] + periode.read_text().split()[:1]
        if len(champs) < 2 or champs[0] == "max":
            return None
        quota, duree = int(champs[0]), int(champs[1])
    except (OSError, ValueError):
        return None
    return quota / duree if quota > 0 and duree > 0 else None


def quota_cgroup(racine: Path | None = None, processus: Path | None = None) -> float | None:
    """Processeurs que le quota cgroup permet à ce processus (conteneur Docker ou Podman « --cpus », service systemd
    « CPUQuota ») : le plus petit des quotas de son cgroup et de ses parents, v2 (cpu.max) ou v1 (cpu.cfs_quota_us /
    cpu.cfs_period_us) ; None sans quota. Au-delà, les fils de ggml (qui attendent en tournant) sont suspendus par le
    noyau à chaque période : 10 fils pour 5 processeurs faisaient tomber la génération à 0,1 jeton/s."""
    racine = CGROUP if racine is None else racine
    groupes = _cgroups_du_processus(CGROUP_PROCESSUS if processus is None else processus)
    quotas = [q for d in _sous_chemins(racine, groupes.get("", "/"))
              if (q := _lire_quota(d / "cpu.max")) is not None]                            # v2 (hiérarchie unifiée)
    for nom in ("cpu", "cpu,cpuacct", "cpuacct,cpu"):                                    # v1
        if (racine / nom).is_dir():
            quotas += [q for d in _sous_chemins(racine / nom, groupes.get("cpu", "/"))
                       if (q := _lire_quota(d / "cpu.cfs_quota_us", d / "cpu.cfs_period_us")) is not None]
    return min(quotas) if quotas else None


def _processeurs_permis() -> set[int] | None:
    """Processeurs logiques où ce processus a le droit de tourner (affinité : taskset, cpuset d'un conteneur) ; None
    si le système ne le dit pas (macOS, Windows)."""
    try:
        return set(os.sched_getaffinity(0)) or None
    except (AttributeError, OSError):
        return None


def _coeurs_linux(permis: set[int] | None, sysfs: Path | None = None) -> int | None:
    """Cœurs physiques parmi les processeurs logiques `permis` (tous si None) : groupes de frères d'hyperthreading
    (topology/thread_siblings_list) distincts. None si la topologie est illisible."""
    sysfs = SYSFS_CPU if sysfs is None else sysfs
    freres = set()
    try:
        for p in sysfs.glob("cpu[0-9]*/topology/thread_siblings_list"):
            numero = int(p.parent.parent.name[3:])
            if permis is None or numero in permis:
                freres.add(p.read_text().strip())
    except (OSError, ValueError):
        return None
    return len(freres) or None


def coeurs_windows(tampon: bytes) -> int | None:
    """Cœurs performants d'après le tampon de GetLogicalProcessorInformationEx(RelationProcessorCore) : enregistrements
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX (Relationship et Size sur 4 octets chacun, puis PROCESSOR_RELATIONSHIP :
    Flags, EfficiencyClass…) ; un par cœur physique. Cœurs performants : ceux de la plus haute EfficiencyClass (tous
    sur un processeur qui n'est pas hybride, où elle vaut 0 partout). None si le tampon ne contient aucun cœur."""
    classes, i = [], 0
    while i + 10 <= len(tampon):
        relation, taille = _struct.unpack_from("<II", tampon, i)
        if taille < 10:
            break
        if relation == 0:                                    # RelationProcessorCore
            classes.append(tampon[i + 9])                    # EfficiencyClass
        i += taille
    return sum(1 for c in classes if c == max(classes)) if classes else None


def _tampon_windows() -> bytes | None:
    """GetLogicalProcessorInformationEx(RelationProcessorCore) par ctypes (kernel32) ; None en cas d'échec."""
    from ctypes import wintypes
    noyau = ctypes.WinDLL("kernel32", use_last_error=True)
    lire = noyau.GetLogicalProcessorInformationEx
    lire.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    lire.restype = wintypes.BOOL
    taille = wintypes.DWORD(0)
    lire(0, None, ctypes.byref(taille))                      # taille nécessaire (ERROR_INSUFFICIENT_BUFFER)
    if not taille.value:
        return None
    tampon = ctypes.create_string_buffer(taille.value)
    if not lire(0, tampon, ctypes.byref(taille)):
        return None
    return tampon.raw[:taille.value]


def _repli(logiques: int) -> int:
    """Sans topologie : la moitié des processeurs logiques au-delà de 4 (hyperthreading supposé)."""
    return logiques // 2 if logiques > 4 else logiques


def coeurs_performants() -> int:
    """Fils de calcul par défaut : les cœurs « performants » physiques que ce processus peut vraiment occuper.
      macOS    hw.perflevel0.physicalcpu (cœurs P de la puce Apple), sinon hw.physicalcpu ;
      Linux    cœurs physiques parmi les processeurs de son affinité (os.sched_getaffinity : taskset, cpuset d'un
               conteneur), bornés par le quota cgroup (quota_cgroup : v2 cpu.max, v1 cfs_quota_us / cfs_period_us),
               arrondi au-dessous (au moins 1) ;
      Windows  cœurs de la plus haute classe d'efficacité (GetLogicalProcessorInformationEx : cœurs P d'un processeur
               hybride, tous sinon), au plus les processeurs logiques permis au processus ;
      sinon    la moitié des processeurs logiques au-delà de 4.
    La génération est bornée par la mémoire : au-delà, plus de fils n'apportent rien et se gênent."""
    systeme = platform.system()
    try:
        if systeme == "Darwin":
            for cle in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
                r = subprocess.run(["sysctl", "-n", cle], capture_output=True, text=True, timeout=5)
                if r.returncode == 0 and r.stdout.strip().isdigit():
                    return max(1, int(r.stdout.strip()))
        if systeme == "Linux":
            permis = _processeurs_permis()
            n = _coeurs_linux(permis) or _repli(len(permis) if permis else os.cpu_count() or 1)
            quota = quota_cgroup()
            if quota is not None:
                n = min(n, int(quota))
            return max(1, n)
        if systeme == "Windows":
            logiques = getattr(os, "process_cpu_count", os.cpu_count)() or os.cpu_count() or 1
            tampon = _tampon_windows()
            n = coeurs_windows(tampon) if tampon else None
            return max(1, min(n, logiques)) if n else _repli(logiques)
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError, _struct.error):
        pass
    return _repli(os.cpu_count() or 1)


def fils_par_defaut() -> int:
    """Fils de la génération : LUMEN_GGML_FILS s'il est donné, sinon les cœurs performants (au plus 16) ; sur une
    puce Apple, fils_generation_apple."""
    env = os.environ.get("LUMEN_GGML_FILS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    if platform.system() == "Darwin":
        return min(16, fils_generation_apple())
    return min(16, coeurs_performants())


def fils_generation_apple() -> int:
    """Puce Apple : les cœurs performants plus autant de cœurs économes (au plus tous les cœurs). Les cœurs
    performants seuls n'y saturent pas la mémoire (produit Q4_K 3584 × 18944 par un jeton : 108 Go/s à 4 fils, 149 à
    8, sur les 153 de l'Apple M5), et au-delà les plus lents freinent les opérations à parts fixes. Mesuré sur Apple
    M5 (4 + 6 cœurs), qwen2.5-coder 7B Q4_K_M, poids réarrangés, après 2 300 jetons, 3 tours entrelacés (médianes) :
    4 fils 12,5 jetons/s, 6 : 12,8, 8 : 14,6, 10 : 13,8. Mac Intel (pas de niveaux de cœurs) : tous les cœurs."""
    return max(1, min(coeurs_physiques(), 2 * coeurs_performants()))


def coeurs_physiques() -> int:
    """Tous les cœurs physiques que ce processus peut occuper, performants ET économes : macOS hw.physicalcpu ;
    Linux comme coeurs_performants (cœurs physiques de l'affinité, bornés par le quota cgroup) ; Windows, tous les
    cœurs (GetLogicalProcessorInformationEx, toutes classes d'efficacité), au plus les processeurs logiques permis."""
    systeme = platform.system()
    try:
        if systeme == "Darwin":
            r = subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip().isdigit():
                return max(1, int(r.stdout.strip()))
        if systeme == "Windows":
            logiques = getattr(os, "process_cpu_count", os.cpu_count)() or os.cpu_count() or 1
            tampon = _tampon_windows()
            if tampon:
                n = sum(1 for i in _enregistrements_coeurs(tampon))
                if n:
                    return max(1, min(n, logiques))
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError, _struct.error):
        pass
    return coeurs_performants()


def _enregistrements_coeurs(tampon: bytes):
    """Les enregistrements RelationProcessorCore du tampon de GetLogicalProcessorInformationEx (voir coeurs_windows)."""
    i = 0
    while i + 10 <= len(tampon):
        relation, taille = _struct.unpack_from("<II", tampon, i)
        if taille < 10:
            return
        if relation == 0:
            yield i
        i += taille


def processeurs_par_coeur_windows(tampon: bytes) -> list[tuple[int, list[int]]]:
    """[(classe d'efficacité, processeurs logiques du cœur)] de chaque cœur physique du groupe 0, d'après le tampon de
    GetLogicalProcessorInformationEx(RelationProcessorCore) : PROCESSOR_RELATIONSHIP (Flags, EfficiencyClass, 20
    octets réservés, GroupCount) puis GROUP_AFFINITY (KAFFINITY Mask sur 8 octets, Group) à +32 de l'enregistrement.
    ggml ne sait épingler ses fils que sur les 64 premiers processeurs (groupe 0)."""
    coeurs = []
    for i in _enregistrements_coeurs(tampon):
        taille = _struct.unpack_from("<I", tampon, i + 4)[0]
        if taille < 42:
            continue
        masque, groupe = _struct.unpack_from("<QH", tampon, i + 32)
        if groupe == 0 and masque:
            coeurs.append((tampon[i + 9], [b for b in range(64) if masque >> b & 1]))
    return coeurs


def masque_affinite(n: int) -> list[int] | None:
    """Processeurs logiques où épingler les n fils du réservoir de ggml (un par fil, strict_cpu), si
    LUMEN_GGML_AFFINITE=coeurs : le premier processeur logique de n cœurs physiques de la plus haute classe
    d'efficacité (cœurs P d'un processeur hybride, tous sinon). None sinon (défaut : le système place les fils), et
    aussi quand il faudrait plus de fils que de tels cœurs : ggml distribue le masque par numéros croissants et donne
    le DERNIER au fil 0 (celui qui lance le calcul), qui tomberait sur un cœur économe ou un frère d'hyperthreading.
    Windows seulement (ailleurs : None)."""
    if os.environ.get("LUMEN_GGML_AFFINITE", "").strip().lower() not in ("coeurs", "cœurs", "1", "oui"):
        return None
    if platform.system() != "Windows":
        return None
    try:
        tampon = _tampon_windows()
        coeurs = processeurs_par_coeur_windows(tampon) if tampon else []
    except (OSError, ValueError, AttributeError, _struct.error):
        return None
    if not coeurs:
        return None
    haute = max(c[0] for c in coeurs)
    premiers = sorted(c[1][0] for c in coeurs if c[0] == haute)
    return premiers[:n] if n <= len(premiers) else None


def priorite_fils() -> int:
    """Priorité des fils de ggml (ggml_threadpool_params.prio) : LUMEN_GGML_PRIORITE = haute (THREAD_PRIORITY_HIGHEST
    sous Windows), moyenne, normale (défaut) ou basse."""
    v = os.environ.get("LUMEN_GGML_PRIORITE", "").strip().lower()
    return {"haute": L.GGML_SCHED_PRIO_HIGH, "moyenne": L.GGML_SCHED_PRIO_MEDIUM,
            "basse": L.GGML_SCHED_PRIO_LOW}.get(v, L.GGML_SCHED_PRIO_NORMAL)


def fils_lecture_par_defaut(fils_generation: int | None = None) -> int:
    """Fils de calcul pour LIRE un prompt (graphes à lots de plusieurs jetons) : LUMEN_GGML_FILS_LECTURE s'il est
    donné ; sinon, si LUMEN_GGML_FILS fixe les fils, les mêmes (réglage explicite de l'utilisateur, ou des tests) ;
    sinon tous les cœurs physiques (au plus 32). La lecture est bornée par le calcul (produits de matrices en lots,
    découpés en morceaux que les fils se partagent à la demande) : les cœurs économes y ajoutent leur part, alors que
    la génération, bornée par la mémoire, n'y gagne rien (fils_par_defaut). Mesuré sur Apple M5 (4 + 6 cœurs), poids
    réarrangés : produit Q4_K 3584 × 18944 par un lot de 512, 1 077 GFLOP/s à 4 fils, 1 637 à 10."""
    env = os.environ.get("LUMEN_GGML_FILS_LECTURE", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    general = os.environ.get("LUMEN_GGML_FILS", "").strip()
    if general.isdigit() and int(general) > 0:
        return int(general)
    return max(fils_generation or 1, min(32, coeurs_physiques()))


# ---------------------------------------------------------------------------------------------------------------
# Mémoire

def budget_rearrangement(memoire: str = "rapide") -> int:
    """Octets de poids que F-ggml peut réarranger (copie en RAM, voir Moteur.rearranger) : LUMEN_GGML_REARRANGER=1 :
    sans limite ; sinon 85 % de la mémoire disponible (placement._ram : libre plus ce que le système rend à la
    demande, dont les pages du fichier du modèle) ; en mode econome, au plus aussi le budget econome du planificateur
    (12 Gio et la moitié de la RAM). Au-delà, les poids restent en mmap : un MoE plus gros que la mémoire continue de
    lire ses experts froids sur le disque, et le système peut reprendre leurs pages, au lieu d'échanger."""
    if os.environ.get("LUMEN_GGML_REARRANGER", "").strip().lower() in ("1", "oui", "vrai", "true", "yes"):
        return 1 << 62
    try:
        from ...placement import CIBLE_ECONOME, PART_RAM_ECONOME, _ram
        totale, _, disponible = _ram(platform.system().lower())
        budget = int(PART_BUDGET_REARRANGE * disponible)
        if memoire == "econome":
            budget = min(budget, CIBLE_ECONOME, int(PART_RAM_ECONOME * totale))
        return budget
    except Exception:                                    # noqa: BLE001 (repli prudent : 4 Gio)
        return 4 << 30


def rendre_pages(adresse: int, octets: int) -> bool:
    """Signale au système que les pages d'une projection mmap (lecture seule) ne servent plus : elles sortent de la
    mémoire résidente du processus et restent dans le cache du fichier (une relecture les reprend). Seulement les
    pages entières de l'intervalle ; madvise(MADV_DONTNEED) sous Linux et macOS, rien sous Windows."""
    if os.name != "posix" or octets <= 0:
        return False
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        debut = (adresse + page - 1) // page * page
        fin = (adresse + octets) // page * page
        if fin <= debut:
            return False
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        return libc.madvise(debut, fin - debut, 4) == 0          # MADV_DONTNEED : 4 sous Linux et macOS
    except (OSError, AttributeError, ValueError):
        return False


def retirer_pages(adresse: int, octets: int) -> bool:
    """Pages d'une projection mmap (lecture seule) qui ne servent plus : sous Windows, retirées de l'ensemble de travail
    du processus par VirtualUnlock (sur des pages non verrouillées, l'appel les retire et rend ERROR_NOT_LOCKED :
    comportement documenté) ; elles restent dans le cache du fichier (liste d'attente), une relecture les reprend.
    Ailleurs : rendre_pages (madvise). Sert aux poids copiés sur la carte (CalculGgml._poids_carte)."""
    if os.name != "nt":
        return rendre_pages(adresse, octets)
    if octets <= 0:
        return False
    try:
        page = 4096
        debut = (adresse + page - 1) // page * page
        fin = (adresse + octets) // page * page
        if fin <= debut:
            return False
        noyau = ctypes.WinDLL("kernel32", use_last_error=True)
        noyau.VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        noyau.VirtualUnlock.restype = ctypes.c_int
        noyau.VirtualUnlock(debut, fin - debut)
        return ctypes.get_last_error() in (0, 158)             # 158 : ERROR_NOT_LOCKED (pages retirées)
    except (OSError, AttributeError, ValueError):
        return False


class _Bloc:
    """RAM alignée (tableau NumPy) et son tampon ggml : l'unité de la réserve."""
    __slots__ = ("tableau", "adresse", "octets", "tampon")

    def __init__(self, G, octets: int):
        self.tableau = np.empty(octets + ALIGNEMENT, np.uint8)
        base = self.tableau.ctypes.data
        self.adresse = (base + ALIGNEMENT - 1) // ALIGNEMENT * ALIGNEMENT
        self.octets = octets
        self.tampon = G.ggml_backend_cpu_buffer_from_ptr(self.adresse, octets)
        if not self.tampon:
            raise MemoryError(f"ggml : tampon de {octets} octets refusé")


class Reserve:
    """Blocs libres par taille (multiple de 64 octets), rendus par les Stockage qui meurent."""

    def __init__(self, G):
        self.G = G
        self.libres: dict[int, list[_Bloc]] = {}
        self.octets_libres = 0
        self.verrou = threading.Lock()

    def prendre(self, octets: int) -> _Bloc:
        taille = max(ALIGNEMENT, (octets + ALIGNEMENT - 1) // ALIGNEMENT * ALIGNEMENT)
        with self.verrou:
            pile = self.libres.get(taille)
            if pile:
                self.octets_libres -= taille
                return pile.pop()
        return _Bloc(self.G, taille)

    def rendre(self, bloc: _Bloc) -> None:
        with self.verrou:
            if self.octets_libres + bloc.octets <= RESERVE_MAX:
                self.libres.setdefault(bloc.octets, []).append(bloc)
                self.octets_libres += bloc.octets
                return
        self.liberer(bloc)

    def liberer(self, bloc: _Bloc) -> None:
        if bloc.tampon:
            self.G.ggml_backend_buffer_free(bloc.tampon)
            bloc.tampon = None

    def vider(self) -> None:
        with self.verrou:
            for pile in self.libres.values():
                for b in pile:
                    self.liberer(b)
            self.libres.clear()
            self.octets_libres = 0


class _BlocCarte:
    """Un tampon de la carte (ggml_backend_buft_alloc_buffer du type de la carte) : l'unité de la ReserveCarte."""
    __slots__ = ("adresse", "octets", "tampon")

    def __init__(self, G, type_tampon: int, octets: int):
        self.tampon = G.ggml_backend_buft_alloc_buffer(type_tampon, octets)
        if not self.tampon:
            raise MemoryError(f"carte : tampon de {octets} octets refusé (mémoire de la carte pleine ?)")
        self.adresse = int(G.ggml_backend_buffer_get_base(self.tampon))
        self.octets = octets


class ReserveCarte(Reserve):
    """Comme Reserve, sur la carte : blocs libres par taille (multiple de ALIGNEMENT_CARTE, plus BOURRAGE_CARTE),
    au plus RESERVE_CARTE_MAX octets gardés. Les tenseurs matérialisés à chaque jeton (états des couches, logits)
    reprennent ainsi les mêmes tampons au lieu d'un cudaMalloc et d'un cudaFree chacun.
    Garde-fou : un bloc neuf n'est pris que s'il laisse au moins `libre_min` octets libres sur la carte (LIBRE_CARTE,
    ou LUMEN_GGML_LIBRE_CARTE en Mio) ; sinon MemoryError, et le tenseur va en RAM (Moteur.allouer, Stockage.vers_carte).
    Sous Windows, le pilote NVIDIA ne refuse pas une allocation de trop : il « déborde » en RAM partagée, et tout
    ralentit ; un cache KV qui grandit ou un instantané de plus ne peuvent donc plus pousser la carte jusque-là. La
    place laissée sert aux tampons que ggml prend lui-même (ordonnanceur, réserve de ggml-cuda) pendant un long prompt."""

    def __init__(self, G, type_tampon: int, memoire: Callable[[], tuple[int, int]] | None = None):
        super().__init__(G)
        self.type_tampon = type_tampon
        self.memoire = memoire
        env = os.environ.get("LUMEN_GGML_LIBRE_CARTE", "").strip()
        self.libre_min = int(env) << 20 if env.isdigit() else LIBRE_CARTE

    def _place(self, taille: int) -> bool:
        return self.memoire is None or self.memoire()[0] - taille >= self.libre_min

    def prendre(self, octets: int) -> _BlocCarte:
        taille = (max(octets, 1) + BOURRAGE_CARTE + ALIGNEMENT_CARTE - 1) // ALIGNEMENT_CARTE * ALIGNEMENT_CARTE
        with self.verrou:
            pile = self.libres.get(taille)
            if pile:
                self.octets_libres -= taille
                return pile.pop()
        if not self._place(taille):
            self.vider()                                 # blocs libres d'autres tailles : rendus à la carte
            if not self._place(taille):
                raise MemoryError(f"carte : {taille / 2**20:.0f} Mio de plus laisseraient moins de "
                                  f"{self.libre_min >> 20} Mio libres")
        try:
            return _BlocCarte(self.G, self.type_tampon, taille)
        except MemoryError:
            self.vider()
            return _BlocCarte(self.G, self.type_tampon, taille)      # un dernier essai

    def rendre(self, bloc) -> None:
        with self.verrou:
            if self.octets_libres + bloc.octets <= RESERVE_CARTE_MAX:
                self.libres.setdefault(bloc.octets, []).append(bloc)
                self.octets_libres += bloc.octets
                return
        self.liberer(bloc)


class AreneCarte:
    """Poids copiés sur la carte : un tampon (marqué « poids » pour l'ordonnanceur) découpé à la suite, jamais rendu
    morceau par morceau (les poids vivent autant que le modèle). Un tampon par appel de `reserver` (la place prévue
    par la répartition, carte.py) ; ce qui n'y tient plus prend un tampon à part. place() rend (tampon, adresse)."""

    def __init__(self, G, type_tampon: int):
        self.G, self.type_tampon = G, type_tampon
        self.tampons: list[int] = []
        self.tampon = None
        self.base = self.fin = self.suivant = 0
        self.octets = 0                                  # octets placés

    def _nouveau(self, octets: int) -> int:
        t = self.G.ggml_backend_buft_alloc_buffer(self.type_tampon, octets)
        if not t:
            raise MemoryError(f"carte : arène de {octets / 2**30:.2f} Gio refusée")
        self.G.ggml_backend_buffer_set_usage(t, L.GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
        self.tampons.append(t)
        return t

    def reserver(self, octets: int) -> None:
        """Un tampon de `octets` pour les poids qui suivent (les places de l'ancien tampon restent prises)."""
        self.tampon = self._nouveau(int(octets))
        self.base = self.suivant = int(self.G.ggml_backend_buffer_get_base(self.tampon))
        self.fin = self.base + int(octets)

    def place(self, octets: int) -> tuple[int, int]:
        besoin = (int(octets) + BOURRAGE_CARTE + ALIGNEMENT_CARTE - 1) // ALIGNEMENT_CARTE * ALIGNEMENT_CARTE
        if self.tampon is None or self.suivant + besoin > self.fin:
            t = self._nouveau(besoin)                    # hors de la place prévue : un tampon à part
            self.octets += besoin
            return t, int(self.G.ggml_backend_buffer_get_base(t))
        adresse = self.suivant
        self.suivant += besoin
        self.octets += besoin
        return self.tampon, adresse

    def __del__(self):
        try:
            for t in self.tampons:
                self.G.ggml_backend_buffer_free(t)
            self.tampons = []
        except Exception:                                # fin de l'interpréteur
            pass


class Stockage:
    """
    Mémoire d'un seul tenant pour des tenseurs : adresse, octets, tampon ggml. Soit un bloc de la réserve (rendu à la
    mort du Stockage), soit une mémoire d'autrui gardée vivante par `garde` (projection mmap d'un GGUF : aucun octet
    copié), soit un tampon d'un type de ggml (`type_tampon` : le tampon « CPU_REPACK » des poids réarrangés), libéré à
    la mort du Stockage. ecrivain : dernier Travail qui écrit ici (une lecture par le Python l'attend). extra : le
    tensor->extra que ggml donne aux tenseurs de ce tampon (poids réarrangés : leur format entrelacé), remis à chaque
    rebranchement d'un graphe rejoué ; 0 ailleurs.
    Sur la carte (puce = 1) : un bloc de la ReserveCarte (`reserve` est alors elle), ou une place d'une AreneCarte
    (`dans` = (tampon, adresse), gardée vivante par `externe`). Les octets ne se lisent et ne s'écrivent que par
    lire et ecrire (ggml_backend_tensor_get / _set), jamais par vue_hote.
    """
    __slots__ = ("bloc", "adresse", "octets", "tampon", "garde", "ecrivain", "extra", "puce", "cache", "_reserve",
                 "__weakref__")

    def __init__(self, reserve: Reserve, octets: int, *, zero: bool = False, externe=None, adresse: int = 0,
                 type_tampon: int | None = None, dans: tuple[int, int] | None = None):
        self._reserve = reserve
        self.ecrivain = None
        self.garde = externe
        self.extra = 0
        self.bloc = None
        self.puce = 1 if isinstance(reserve, ReserveCarte) else 0
        self.cache = 0                  # cache KV (CalculGgml.cache_kv) : 1 tant que rien n'y est écrit, puis 2
        if dans is not None:                             # place dans un tampon d'autrui (arène de la carte)
            self.tampon, self.adresse = dans
            self.octets = octets
        elif self.puce:
            self.bloc = reserve.prendre(octets)
            self.adresse, self.octets, self.tampon = self.bloc.adresse, octets, self.bloc.tampon
            if zero:
                reserve.G.ggml_backend_buffer_clear(self.tampon, 0)
        elif type_tampon is not None:
            self.tampon = reserve.G.ggml_backend_buft_alloc_buffer(type_tampon, max(int(octets), 1))
            if not self.tampon:
                raise MemoryError(f"ggml : tampon {reserve.G.ggml_backend_buft_name(type_tampon).decode()} de "
                                  f"{octets} octets refusé")
            self.adresse, self.octets = int(reserve.G.ggml_backend_buffer_get_base(self.tampon)), octets
        elif externe is None:
            self.bloc = reserve.prendre(octets)
            self.adresse, self.octets, self.tampon = self.bloc.adresse, octets, self.bloc.tampon
            if zero:
                ctypes.memset(self.adresse, 0, self.bloc.octets)
        else:
            self.adresse, self.octets = adresse, octets
            self.tampon = reserve.G.ggml_backend_cpu_buffer_from_ptr(adresse, octets)

    def attendre(self) -> None:
        t = self.ecrivain
        if t is not None:
            t.attendre()

    def vue_hote(self, decalage: int = 0, octets: int | None = None) -> np.ndarray:
        """Les octets en RAM (tableau np.uint8 sans copie). Pas pour un Stockage de la carte : voir lire."""
        if self.puce:
            raise ErreurCalcul("vue_hote d'un tenseur rangé sur la carte (passer par Stockage.lire)")
        n = self.octets - decalage if octets is None else octets
        return np.ctypeslib.as_array((ctypes.c_uint8 * n).from_address(self.adresse + decalage))

    def _tenseur_octets(self, ctx, decalage: int, octets: int) -> int:
        """Un tenseur I8 de `octets` octets posé à `decalage` dans ce tampon (pour ggml_backend_tensor_get / _set)."""
        G = self._reserve.G
        t = G.ggml_new_tensor_1d(ctx, L.GGML_TYPE_I8, octets)
        if G.ggml_backend_tensor_alloc(self.tampon, t, self.adresse + decalage) != L.GGML_STATUS_SUCCESS:
            raise ErreurCalcul("ggml_backend_tensor_alloc a refusé une lecture ou une écriture de la carte")
        return t

    def lire(self, decalage: int = 0, octets: int | None = None) -> np.ndarray:
        """Les octets (np.uint8) : une vue sans copie en RAM, une copie depuis la carte (ggml_backend_tensor_get).
        L'appelant attend d'abord l'écrivain (attendre)."""
        n = self.octets - decalage if octets is None else int(octets)
        if not self.puce:
            return self.vue_hote(decalage, n)
        sortie = np.empty(max(n, 1), np.uint8)
        if n:
            G = self._reserve.G
            ctx = G.ggml_init(L.ggml_init_params(mem_size=G.ggml_tensor_overhead() + 256, mem_buffer=None,
                                                 no_alloc=True))
            try:
                G.ggml_backend_tensor_get(self._tenseur_octets(ctx, decalage, n), sortie.ctypes.data, 0, n)
            finally:
                G.ggml_free(ctx)
        return sortie[:n]

    def ecrire(self, decalage: int, donnees: np.ndarray) -> None:
        """Copie des octets (tableau contigu) à `decalage` : memmove en RAM, ggml_backend_tensor_set sur la carte.
        L'appelant s'assure qu'aucun calcul en cours ne lit ni n'écrit ici."""
        brut = np.ascontiguousarray(donnees).reshape(-1).view(np.uint8)
        if not brut.size:
            return
        if decalage < 0 or decalage + brut.size > self.octets:
            raise ValueError(f"ecrire : [{decalage}, {decalage + brut.size}) hors d'un stockage de {self.octets} "
                             f"octets")
        if not self.puce:
            ctypes.memmove(self.adresse + decalage, brut.ctypes.data, brut.size)
            return
        G = self._reserve.G
        ctx = G.ggml_init(L.ggml_init_params(mem_size=G.ggml_tensor_overhead() + 256, mem_buffer=None, no_alloc=True))
        try:
            G.ggml_backend_tensor_set(self._tenseur_octets(ctx, decalage, brut.size), brut.ctypes.data, 0, brut.size)
        finally:
            G.ggml_free(ctx)

    def vers_carte(self, reserve_carte: "ReserveCarte") -> bool:
        """Déplace ce Stockage (bloc de la réserve en RAM) sur la carte, contenu compris (rien à copier pour un cache
        encore vierge : des zéros). C'est le même objet : les nœuds qui le lisent suivent. L'appelant a attendu tous
        les calculs en cours (Moteur.synchroniser). Faux si la carte est pleine (il reste alors en RAM)."""
        if self.puce or self.bloc is None:
            return False
        try:
            bloc = reserve_carte.prendre(self.octets)
        except MemoryError:
            return False
        ancien, reserve = self.bloc, self._reserve
        hote = np.ctypeslib.as_array((ctypes.c_uint8 * self.octets).from_address(self.adresse))
        self.bloc, self.adresse, self.tampon = bloc, bloc.adresse, bloc.tampon
        self._reserve, self.puce = reserve_carte, 1
        if self.cache == 1:
            reserve_carte.G.ggml_backend_buffer_clear(bloc.tampon, 0)
        else:
            self.ecrire(0, hote)
        del hote
        reserve.rendre(ancien)
        return True

    def __del__(self):
        try:
            if self.bloc is not None:
                self._reserve.rendre(self.bloc)
                self.bloc = None
            elif self.tampon and not isinstance(self.garde, AreneCarte):     # une place d'arène n'a rien à rendre
                self._reserve.G.ggml_backend_buffer_free(self.tampon)
                self.tampon = None
        except Exception:                                    # fin de l'interpréteur : ggml peut être déjà parti
            pass


# ---------------------------------------------------------------------------------------------------------------
# Nœuds et poignées

_ORDRE = itertools.count()


class Noeud:
    """
    Un tenseur de F-ggml dans le graphe Python. Formes : `forme` dans l'ordre NumPy ; ne/nb dans l'ordre de ggml
    (4 axes, ne0 le plus rapide ; nb en octets). Matérialisé : stockage + decalage (op et srcs vidés). En attente :
    op(construction, *tenseurs_ggml_des_srcs) → adresse du tenseur ggml. arg ≥ 0 : argument d'une fonction en cours
    de traçage (Rejouable).
    """
    __slots__ = ("ordre", "type", "ne", "nb", "forme", "op", "srcs", "stockage", "decalage", "poignee", "trace",
                 "effet", "copie", "groupe", "arg", "cout", "puce", "poids", "__weakref__")

    def __init__(self, type_: int, forme: tuple, ne: tuple, nb: tuple):
        self.ordre = next(_ORDRE)
        self.type, self.forme, self.ne, self.nb = type_, forme, ne, nb
        self.op = None
        self.srcs: tuple = ()
        self.stockage: Stockage | None = None
        self.decalage = 0
        self.poignee = None
        self.trace = 0
        self.effet = False              # écrit dans une de ses sources (set_rows) : à garder dans un graphe tracé
        self.groupe = False             # ses opérations ggml doivent se suivre dans le graphe (fusion de ggml-cuda)
        self.copie = False              # copie de srcs[0] (contigu, copier, convertir) : matérialisable par un cpy
        self.arg = -1
        self.cout = 4                   # tenseurs ggml que op crée au plus
        self.puce = 0                   # carte : puce où ranger ce tenseur s'il est matérialisé (0 RAM, 1 carte)
        self.poids = False              # poids du modèle (sa puce décide de celle des nœuds qui le lisent)

    @property
    def en_attente(self) -> bool:
        return self.stockage is None and self.arg < 0

    def materialiser(self, stockage: Stockage, decalage: int, nb: tuple | None = None) -> None:
        self.stockage, self.decalage = stockage, decalage
        self.puce = stockage.puce
        if nb is not None:
            self.nb = nb
        self.op, self.srcs = None, ()


class Tenseur:
    """Poignée d'un tenseur de F-ggml, ce que les opérations de F reçoivent et rendent (voir calcul/interface.py)."""
    __slots__ = ("noeud", "__weakref__")

    def __init__(self, noeud: Noeud):
        self.noeud = noeud
        noeud.poignee = weakref.ref(self)

    @property
    def forme(self) -> tuple:
        return self.noeud.forme

    @property
    def shape(self) -> tuple:
        return self.noeud.forme

    def __array__(self, dtype=None, copy=None):
        raise TypeError("un tenseur de F-ggml se lit par F.vers_numpy")

    def __repr__(self) -> str:
        n = self.noeud
        etat = "calculé" if n.stockage is not None else ("argument" if n.arg >= 0 else "en attente")
        return f"Tenseur({NOMS_F.get(n.type, n.type)}, {n.forme}, {etat})"


# ---------------------------------------------------------------------------------------------------------------
# Travail (un graphe à calculer dans le fil de calcul)

class Travail:
    __slots__ = ("faire", "garde", "fait", "erreur", "nom", "duree")

    def __init__(self, faire: Callable[[], None], garde: list, nom: str = ""):
        self.faire, self.garde, self.nom = faire, garde, nom
        self.fait = threading.Event()
        self.erreur: BaseException | None = None
        self.duree = 0.0                          # secondes passées dans le fil de calcul (allocation + calcul)

    def attendre(self) -> None:
        self.fait.wait()
        if self.erreur is not None:
            raise ErreurCalcul(f"calcul ggml ({self.nom}) : {self.erreur}") from self.erreur


class Travailleur(threading.Thread):
    """Le fil de calcul : exécute les Travail dans l'ordre d'arrivée."""

    def __init__(self):
        super().__init__(name="lumen-ggml-calcul", daemon=True)
        self.file: queue.SimpleQueue = queue.SimpleQueue()
        self.dernier: Travail | None = None

    def soumettre(self, t: Travail) -> Travail:
        self.dernier = t
        self.file.put(t)
        return t

    def run(self):
        while True:
            t = self.file.get()
            if t is None:
                return
            debut = time.perf_counter()
            try:
                t.faire()
            except BaseException as e:                   # noqa: BLE001 (rendu à qui attend)
                t.erreur = e
            finally:
                t.duree = time.perf_counter() - debut
                t.faire = None
                t.garde = None
                t.fait.set()


# ---------------------------------------------------------------------------------------------------------------
# Construction d'un graphe ggml à partir des nœuds Python

class Construction:
    """
    Un contexte ggml (sans allocation) et le graphe d'un calcul : les feuilles (tenseurs matérialisés, liés à leur
    Stockage), les nœuds (op de chaque Noeud), et les copies des tenseurs à matérialiser.
    """

    def __init__(self, m: "Moteur", n_tenseurs: int):
        self.m, self.G = m, m.G
        # le contexte ne grandit pas, et ggml s'arrête s'il déborde : marge large (un en-tête de tenseur pèse ~370
        # octets, sans les données)
        self.taille = 2 * int(n_tenseurs) + 256
        p = L.ggml_init_params(mem_size=self.G.ggml_tensor_overhead() * self.taille +
                               self.G.ggml_graph_overhead_custom(self.taille, False) + 4096,
                               mem_buffer=None, no_alloc=True)
        self.ctx = self.G.ggml_init(p)
        if not self.ctx:
            raise MemoryError("ggml_init : contexte refusé")
        self.t: dict[int, int] = {}                     # id(noeud) → tenseur ggml
        self.noeuds: list[Noeud] = []                    # gardés vivants pendant la construction (clés id)
        self.feuilles: dict[int, tuple[Stockage, int]] = {}   # tenseur racine → (stockage, décalage)
        self.args: dict[int, int] = {}                   # tenseur feuille → index d'argument (traçage)
        self.base_args: dict[int, int] = {}              # index d'argument → tenseur feuille à rebrancher
        self.garde: list = []                            # stockages lus ou écrits par ce calcul
        self.racines: list[int] = []
        self.memo: dict = {}                             # constantes partagées dans ce graphe (masques…)
        self.annexes: dict[int, int] = {}                # tenseur ggml → seconde sortie de la même opération

    # ---------- feuilles

    def _tenseur_brut(self, type_: int, ne: tuple, nb: tuple) -> int:
        G = self.G
        t = G.ggml_new_tensor_4d(self.ctx, type_, ne[0], ne[1], ne[2], ne[3])
        if nb != self.m.nb_contigu(type_, ne):
            s = struct(t)
            for i in range(4):
                s.nb[i] = nb[i]
        return t

    def vue_pas(self, racine: int, ne: tuple, nb: tuple, offs: int) -> int:
        """Vue de pas quelconques (en mémoire) sur `racine` (pas élémentaire en ne0). ggml_view_4d fixe nb0 à la
        taille d'un élément : pour une vue permutée, vue « de base » avec l'axe de pas élémentaire en premier, puis
        ggml_permute vers l'ordre voulu (c'est ce que fait ggml_permute lui-même)."""
        G = self.G
        sr = struct(racine)
        blck, taille = self.m.blocs[sr.type]
        contigu = taille * (ne[0] // blck) * ne[1] * ne[2] * ne[3]
        if contigu + offs > G.ggml_nbytes(racine) or sr.nb[0] != taille:     # ggml s'arrêterait (ggml_view_impl)
            raise ErreurCalcul(f"vue ne {list(ne)} pas {list(nb)} au décalage {offs} hors d'une racine de "
                               f"{G.ggml_nbytes(racine)} octets (ne {list(sr.ne)}, pas {list(sr.nb)})")
        if nb[0] == taille or ne[0] == 1:
            return G.ggml_view_4d(self.ctx, racine, ne[0], ne[1], ne[2], ne[3], nb[1], nb[2], nb[3], offs)
        j = next(i for i in range(4) if nb[i] == taille and ne[i] > 1)
        p = [j] + [i for i in range(4) if i != j]
        ne_b, nb_b = [ne[i] for i in p], [nb[i] for i in p]
        base = G.ggml_view_4d(self.ctx, racine, ne_b[0], ne_b[1], ne_b[2], ne_b[3], nb_b[1], nb_b[2], nb_b[3], offs)
        return G.ggml_permute(self.ctx, base, p[0], p[1], p[2], p[3])        # l'axe k de la base va à la place p[k]

    def _base(self, n: Noeud) -> tuple[int, bool]:
        """Tenseur racine d'une feuille ou d'un argument : n lui-même (pas élémentaire en ne0), ou, pour une vue
        permutée, un tenseur 1D contigu sur son étendue (la vue se prend ensuite par vue_pas)."""
        taille = self.m.blocs[n.type][1]
        if n.nb[0] == taille or n.ne[0] == 1:
            return self._tenseur_brut(n.type, n.ne, n.nb), False
        blck = self.m.blocs[n.type][0]
        e = self.m.etendue(n)
        return self.G.ggml_new_tensor_1d(self.ctx, n.type, e // taille * blck), True

    def feuille(self, n: Noeud) -> int:
        S = n.stockage
        t, permutee = self._base(n)
        if self.G.ggml_backend_tensor_alloc(S.tampon, t, S.adresse + n.decalage) != L.GGML_STATUS_SUCCESS:
            raise ErreurCalcul("ggml_backend_tensor_alloc a refusé une feuille")
        self.feuilles[t] = (S, n.decalage)
        self.garde.append(S)
        return self.vue_pas(t, n.ne, n.nb, 0) if permutee else t

    def argument(self, n: Noeud) -> int:
        t, permutee = self._base(n)
        self.args[t] = n.arg
        self.base_args[n.arg] = t
        return self.vue_pas(t, n.ne, n.nb, 0) if permutee else t

    def constante(self, valeurs: np.ndarray, type_: int | None = None) -> int:
        """Une petite constante (NumPy, déjà au bon type) gardée avec le graphe."""
        a = np.ascontiguousarray(valeurs)
        if type_ is None:
            type_ = {np.dtype(np.float32): L.GGML_TYPE_F32, np.dtype(np.int32): L.GGML_TYPE_I32,
                     np.dtype(np.float16): L.GGML_TYPE_F16}[a.dtype]
        forme = a.shape
        ne = tuple(reversed(forme)) + (1,) * (4 - len(forme))
        S = Stockage(self.m.reserve, max(a.nbytes, 1))
        ctypes.memmove(S.adresse, a.ctypes.data, a.nbytes)
        n = Noeud(type_, forme, ne, self.m.nb_contigu(type_, ne))
        n.materialiser(S, 0)
        return self.feuille(n)

    def de(self, n: Noeud) -> int:
        """Le tenseur ggml du nœud n (feuille créée à la première demande)."""
        t = self.t.get(id(n))
        if t is not None:
            return t
        if n.stockage is not None:
            t = self.feuille(n)
        elif n.arg >= 0:
            t = self.argument(n)
        else:
            raise ErreurCalcul("nœud hors du graphe en construction (ordre des nœuds)")
        self.t[id(n)] = t
        self.noeuds.append(n)
        return t

    def construire(self, n: Noeud) -> int:
        t = n.op(self, *(self.de(s) for s in n.srcs))
        if not t:
            raise ErreurCalcul(f"ggml a refusé un nœud de forme {n.forme}")
        s = struct(t)
        if tuple(s.ne) != n.ne or s.type != n.type:          # garde-fou : un cpy ou une vue mal formés arrêteraient ggml
            raise ErreurCalcul(f"F-ggml : nœud {n.forme} construit en ne {list(s.ne)} type {s.type} (attendu ne "
                               f"{list(n.ne)} type {n.type})")
        self.t[id(n)] = t
        self.noeuds.append(n)
        return t

    # ---------- matérialisation

    def racine(self, t: int) -> tuple[int, int]:
        s = struct(t)
        return (s.view_src, s.view_offs) if s.view_src else (t, 0)

    def destination(self, n: Noeud, S: Stockage, decalage: int = 0) -> int:
        """Feuille contiguë de type et de forme n sur S (destination d'une copie)."""
        d = self.G.ggml_new_tensor_4d(self.ctx, n.type, *n.ne)
        if self.G.ggml_backend_tensor_alloc(S.tampon, d, S.adresse + decalage) != L.GGML_STATUS_SUCCESS:
            raise ErreurCalcul("ggml_backend_tensor_alloc a refusé une destination")
        self.feuilles[d] = (S, decalage)
        self.garde.append(S)
        return d

    def graphe(self) -> int:
        G = self.G
        gf = G.ggml_new_graph_custom(self.ctx, self.taille, False)
        for r in self.racines:
            G.ggml_build_forward_expand(gf, r)
        return gf

    def verifier(self, gf: int) -> None:
        """Chaque nœud est accepté par le backend (sinon ggml s'arrêterait au calcul). Avec une carte : un nœud rangé
        dans un tampon de la carte (destination d'une copie, set_rows sur un cache de la carte, vue d'un tenseur de la
        carte) doit être pris en charge par la carte, les autres par le processeur ou la carte."""
        G, be, carte = self.G, self.m.be, self.m.be_carte
        for i in range(G.ggml_graph_n_nodes(gf)):
            t = G.ggml_graph_node(gf, i)
            s = struct(t)
            if carte:
                tampon = struct(s.view_src).buffer if s.view_src else s.buffer
                if tampon and self.m.est_sur_carte(tampon):
                    if G.ggml_backend_supports_op(carte, t):
                        continue
                    puce = "la carte"
                elif G.ggml_backend_supports_op(be, t) or G.ggml_backend_supports_op(carte, t):
                    continue
                else:
                    puce = "le processeur ni la carte"
            elif G.ggml_backend_supports_op(be, t):
                continue
            else:
                puce = "le processeur"
            op = G.ggml_op_desc(t).decode()
            types = [G.ggml_type_name(struct(x).type).decode() for x in s.src if x]
            raise ErreurCalcul(f"opération ggml {op} non prise en charge par {puce} (types {types}, forme "
                               f"{list(s.ne)})")


# ---------------------------------------------------------------------------------------------------------------
# Journal de ggml

_MOTEURS: "weakref.WeakSet" = weakref.WeakSet()       # moteurs vivants : chacun garde les messages de ggml
_JOURNAL = None                                       # LE rappel donné à ggml_log_set, gardé vivant tout le processus
_JOURNAL_POSE: set[int] = set()                       # bibliothèques (id de Ggml) où il est posé


def _noter(niveau, texte, _donnees):
    """Rappel de journal de ggml (appelé depuis n'importe quel fil) : avertissements et erreurs sur stderr, et tous les
    messages dans chaque moteur vivant. Un seul rappel pour tout le processus : ggml n'en garde qu'un, et le rappel
    d'un moteur libéré (deux CalculGgml de suite, comme dans les tests) laissait à ggml un pointeur mort — le premier
    message suivant (« repack: repack tensor … » d'un poids réarrangé, par exemple) arrêtait le processus."""
    msg = (texte or b"").decode("utf-8", "replace")
    for m in list(_MOTEURS):
        if len(m.messages) < 1000:
            m.messages.append(msg)
    if niveau in (L.GGML_LOG_LEVEL_WARN, L.GGML_LOG_LEVEL_ERROR):
        sys.stderr.write(f"[ggml] {msg}")


def _brancher_journal(G, moteur) -> object:
    global _JOURNAL
    _MOTEURS.add(moteur)
    if _JOURNAL is None:
        _JOURNAL = L.RAPPELS["ggml_log_callback"](_noter)
    if id(G) not in _JOURNAL_POSE:
        G.ggml_log_set(_JOURNAL, None)
        _JOURNAL_POSE.add(id(G))
    return _JOURNAL


# ---------------------------------------------------------------------------------------------------------------
# Le moteur

class Moteur:
    """La bibliothèque, le backend processeur (et celui de la carte), l'ordonnanceur, le fil de calcul et les réserves
    de mémoire. carte : « cuda » pour calculer aussi sur une carte NVIDIA ; si elle manque (bibliothèque, pilote,
    aucune carte), le moteur reste sur le processeur et `raison_carte` dit pourquoi."""

    def __init__(self, fils: int | None = None, carte: str | None = None):
        G = self.G = L.charger(L.dossier_pour(carte) if carte else None)
        G.backend("cpu")
        self.messages: list[str] = []
        self._journal = _brancher_journal(G, self)
        dev = G.ggml_backend_dev_by_type(L.GGML_BACKEND_DEVICE_TYPE_CPU)
        self.be = G.ggml_backend_dev_init(dev, None)
        if not self.be:
            raise ErreurCalcul("ggml : backend processeur indisponible")
        self.dev = dev
        self.description = (G.ggml_backend_dev_description(dev) or b"").decode()
        self.blocs = {}
        for code in set(CODES_GGUF.values()) | set(TYPES_F.values()):
            if code < L.GGML_TYPE_COUNT:
                self.blocs[code] = (int(G.ggml_blck_size(code)), int(G.ggml_type_size(code)))
        self.reserve = Reserve(G)
        # Carte graphique (lot P3) : backend, type de tampon, réserve et arène ; None sans carte
        self.be_carte = self.dev_carte = self.buft_carte = None
        self.reserve_carte: ReserveCarte | None = None
        self.arene_carte: AreneCarte | None = None
        self.nom_carte = ""
        self.raison_carte = "" if carte else "processeur seulement"
        self.puce_courante = 0          # puce du dernier poids lu par le Python (caches KV : CalculGgml.cache_kv)
        if carte:
            self._brancher_carte(carte)
        self.fils = 0                   # fils d'un graphe de génération (un jeton : borné par la mémoire)
        self.fils_lecture = 0           # fils d'un graphe qui lit un lot de jetons (prompt : borné par le calcul)
        self._fils_actifs = 0           # réglage courant du backend (changé dans le fil de calcul seulement)
        self.reservoir = None
        self._taille_reservoir = 0
        if self.be_carte:
            self._backends = (ctypes.c_void_p * 2)(self.be_carte, self.be)
            hote = G.ggml_backend_dev_host_buffer_type(self.dev_carte)
            self._bufts = (ctypes.c_void_p * 2)(self.buft_carte,
                                                hote or G.ggml_backend_get_default_buffer_type(self.be))
        else:
            self._backends = (ctypes.c_void_p * 1)(self.be)
            self._bufts = None
        self.taille_sched = TAILLE_ORDONNANCEUR
        self.sched = self.nouvel_ordonnanceur(self.taille_sched)
        self.travailleur = Travailleur()
        self.travailleur.start()
        self.trace_courante = 0
        self._effets_trace: list | None = None
        self._arrets_trace: list | None = None      # (nœuds, fonction) de la fonction en cours de traçage (arret)
        self._traces = itertools.count(1)
        # Réarrangement des poids (tampon « CPU_REPACK » de ggml) : voir rearranger()
        self.type_rearrange = self._tampon_rearrange()
        self._sondes: dict[tuple, int] = {}
        self._sonde = None              # petit tampon CPU_REPACK : init_tensor dit si un format et une forme se prêtent
        self.octets_rearranges = 0      # copie en RAM des poids réarrangés
        self.octets_hybrides = 0        # dont ceux dont le mmap sert encore (jetons de génération, voir CalculGgml)
        self.budget_rearrange: int | None = None     # octets au plus (None : fixé au premier poids, voir rearranger)
        self.memoire = "rapide"         # mode de mémoire du moteur (CalculGgml.regler_memoire) : borne ce budget
        self.regler_fils(fils or fils_par_defaut())

    # ---------- carte graphique (lot P3)

    def _brancher_carte(self, nom: str) -> None:
        """Charge le module ggml-<nom>, prend la première carte qu'il voit et son backend. En cas d'échec : rien
        (le moteur reste sur le processeur), raison_carte dit pourquoi et un avertissement part sur stderr."""
        G = self.G
        try:
            reg = G.backend(nom, puce=True)
        except L.GgmlIndisponible as e:
            return self._sans_carte(f"module ggml-{nom} absent ou pas chargeable ({e})")
        dev = None
        for i in range(G.ggml_backend_dev_count()):
            d = G.ggml_backend_dev_get(i)
            if (G.ggml_backend_dev_type(d) == L.GGML_BACKEND_DEVICE_TYPE_GPU
                    and G.ggml_backend_dev_backend_reg(d) == reg):
                dev = d
                break
        if dev is None:
            return self._sans_carte(f"ggml-{nom} ne voit aucune carte (pilote absent ou trop ancien ?)")
        be = G.ggml_backend_dev_init(dev, None)
        if not be:
            return self._sans_carte(f"ggml-{nom} : la carte refuse de s'initialiser")
        self.dev_carte, self.be_carte = dev, be
        self.buft_carte = G.ggml_backend_dev_buffer_type(dev)
        self.reserve_carte = ReserveCarte(G, self.buft_carte, self.memoire_carte)
        self.arene_carte = AreneCarte(G, self.buft_carte)
        self.nom_carte = (G.ggml_backend_dev_description(dev) or G.ggml_backend_dev_name(dev) or b"").decode()

    def _sans_carte(self, raison: str) -> None:
        self.raison_carte = raison
        sys.stderr.write(f"[lumen] carte graphique indisponible : {raison} ; calcul sur le processeur seul\n")

    def memoire_carte(self) -> tuple[int, int]:
        """(libre, totale) en octets sur la carte (ggml_backend_dev_memory) ; (0, 0) sans carte."""
        if self.dev_carte is None:
            return 0, 0
        libre, totale = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self.G.ggml_backend_dev_memory(self.dev_carte, ctypes.byref(libre), ctypes.byref(totale))
        return int(libre.value), int(totale.value)

    def octets_sur_carte(self, type_: int, ne: tuple) -> int:
        """Octets qu'un tenseur prend dans un tampon de la carte : ggml-cuda complète les lignes quantifiées jusqu'à
        un multiple de 512 valeurs (ggml_backend_buft_get_alloc_size)."""
        G = self.G
        ctx = G.ggml_init(L.ggml_init_params(mem_size=G.ggml_tensor_overhead() + 256, mem_buffer=None, no_alloc=True))
        try:
            t = G.ggml_new_tensor_4d(ctx, type_, *ne)
            return int(G.ggml_backend_buft_get_alloc_size(self.buft_carte, t))
        finally:
            G.ggml_free(ctx)

    def est_sur_carte(self, tampon: int) -> bool:
        return self.buft_carte is not None and self.G.ggml_backend_buffer_get_type(tampon) == self.buft_carte

    def nouvel_ordonnanceur(self, taille: int) -> int:
        """Un ggml_backend_sched sur les backends du moteur (la carte d'abord, s'il y en a une), sans copies
        parallèles, avec le déchargement des gros produits vers la carte (op_offload) sauf s'il est coupé
        (regler_dechargement)."""
        sched = self.G.ggml_backend_sched_new(self._backends, self._bufts, len(self._backends), taille, False,
                                              bool(getattr(self, "op_offload", True)))
        if not sched:
            raise ErreurCalcul("ggml_backend_sched_new a échoué")
        return sched

    def regler_dechargement(self, actif: bool) -> None:
        """Lot P4 : déchargement des gros produits par des poids en RAM vers la carte (op_offload de
        ggml_backend_sched), actif par défaut. Flash-Next le coupe : ses experts en RAM sont des tenseurs de 0,2 à
        0,45 Gio par couche, que la carte recopierait EN ENTIER à chaque passe d'un prompt (au lieu des seuls experts
        choisis, calculés sur place par le processeur), et cette copie prendrait la mémoire de la carte au pic."""
        actif = bool(actif)
        if actif == getattr(self, "op_offload", True):
            return
        self.synchroniser()
        self.op_offload = actif
        self.G.ggml_backend_sched_free(self.sched)
        self.sched = self.nouvel_ordonnanceur(self.taille_sched)

    def marquer_poids(self, S: Stockage) -> None:
        """Avec une carte : le tampon d'un poids est marqué « poids » (l'ordonnanceur calcule là où il est)."""
        if self.be_carte is not None and S.tampon:
            self.G.ggml_backend_buffer_set_usage(S.tampon, L.GGML_BACKEND_BUFFER_USAGE_WEIGHTS)

    def _rangeable_sur_carte(self, n: Noeud) -> bool:
        """Un tenseur matérialisé peut-il aller sur la carte ? Types flottants seulement, et pour une copie (cpy), une
        source que ggml-cuda sait copier vers ce type (sinon ggml s'arrêterait)."""
        if self.reserve_carte is None or n.puce == 0 or n.type not in (L.GGML_TYPE_F32, L.GGML_TYPE_F16,
                                                                     L.GGML_TYPE_BF16):
            return False
        if n.copie and n.srcs:
            s = n.srcs[0].type
            return s in (L.GGML_TYPE_F32, L.GGML_TYPE_F16, L.GGML_TYPE_BF16) or (s == L.GGML_TYPE_Q8_0
                                                                               and n.type == L.GGML_TYPE_F32)
        return True

    # ---------- fils

    def regler_fils(self, n: int, lecture: int | None = None) -> int:
        """Nombre de fils de calcul du processeur pour la génération (`n`) et pour la lecture des prompts (`lecture` ;
        None : fils_lecture_par_defaut). Un seul réservoir de fils persistant, du plus grand des deux (pas de création
        à chaque graphe) ; chaque graphe prend le nombre de son genre (_fils_du_graphe), réglé dans le fil de calcul
        juste avant son calcul. Les fils en trop dorment (ggml ne les réveille pas)."""
        n = max(1, int(n))
        lecture = max(1, int(lecture)) if lecture is not None else fils_lecture_par_defaut(n)
        if n == self.fils and lecture == self.fils_lecture:
            return n
        self.synchroniser()
        G = self.G
        taille = max(n, lecture)
        if taille != self._taille_reservoir:
            params = G.ggml_threadpool_params_default(taille)
            params.prio = priorite_fils()
            places = masque_affinite(taille)
            if places:
                # un processeur logique par fil ; réservoir créé « en pause » : ggml épingle le fil 0 (celui qui
                # lance le calcul : le Travailleur, pas ce fil-ci) au premier calcul, en le relançant
                for p in places:
                    params.cpumask[p] = True
                params.strict_cpu = True
                params.paused = True
            tp = G.ggml_threadpool_new(ctypes.byref(params))
            if not tp:
                raise ErreurCalcul(f"ggml : réservoir de {taille} fils refusé")
            G.ggml_backend_cpu_set_threadpool(self.be, tp)
            if self.reservoir:
                G.ggml_threadpool_free(self.reservoir)
            self.reservoir, self._taille_reservoir = tp, taille
        G.ggml_backend_cpu_set_n_threads(self.be, n)
        self.fils, self.fils_lecture, self._fils_actifs = n, lecture, n
        return n

    def _fils_du_graphe(self, lot: bool) -> None:
        """Dans le fil de calcul, avant un calcul : fils de lecture pour un graphe à lots, de génération sinon."""
        n = self.fils_lecture if lot else self.fils
        if n != self._fils_actifs:
            self.G.ggml_backend_cpu_set_n_threads(self.be, n)
            self._fils_actifs = n

    def est_un_lot(self, gf: int) -> bool:
        """Le graphe lit-il un lot de jetons ? Vrai si un produit par des poids (mul_mat, mul_mat_id) a au moins
        LOT_LECTURE lignes d'activations : il est alors borné par le calcul (fils de lecture)."""
        G = self.G
        for i in range(G.ggml_graph_n_nodes(gf)):
            s = struct(G.ggml_graph_node(gf, i))
            if s.op == L.GGML_OP_MUL_MAT and s.src[1]:
                b = struct(s.src[1])
                if b.ne[1] * b.ne[2] * b.ne[3] >= LOT_LECTURE:
                    return True
            elif s.op == L.GGML_OP_MUL_MAT_ID and s.src[1]:
                if struct(s.src[1]).ne[2] >= LOT_LECTURE:
                    return True
        return False

    # ---------- réarrangement des poids

    def _tampon_rearrange(self) -> int | None:
        """Le type de tampon « CPU_REPACK » de ggml (ggml_backend_dev_get_extra_bufts du backend processeur), sauf si
        LUMEN_GGML_REARRANGER=0 ; None si cette compilation de ggml ne l'a pas."""
        if os.environ.get("LUMEN_GGML_REARRANGER", "").strip().lower() in ("0", "non", "faux", "false", "no"):
            return None
        G = self.G
        try:
            reg = G.ggml_backend_dev_backend_reg(self.dev)
            f = G.ggml_backend_reg_get_proc_address(reg, b"ggml_backend_dev_get_extra_bufts")
        except AttributeError:
            return None
        if not f:
            return None
        self._extra_bufts = L.RAPPELS["ggml_backend_dev_get_extra_bufts_t"](f)
        tableau = self._extra_bufts(self.dev)
        pas = ctypes.sizeof(ctypes.c_void_p)
        for i in range(16):
            b = ctypes.c_void_p.from_address(tableau + i * pas).value if tableau else None
            if not b:
                return None
            if G.ggml_backend_buft_name(b) == b"CPU_REPACK":
                return int(b)
        return None

    def sonde_rearrangement(self, type_: int, ne: tuple) -> int:
        """Le tensor->extra que le tampon CPU_REPACK donnerait à un poids de ce format et de cette forme (le format
        entrelacé que ggml choisit pour CE processeur : Q4_K → 8×8 avec i8mm, 8×4 avec dotprod, rien sans…), 0 s'il
        ne s'y prête pas. Rien n'est alloué pour le poids : init_tensor ne lit que le type et la forme."""
        if self.type_rearrange is None:
            return 0
        cle = (type_, tuple(ne))
        if cle not in self._sondes:
            G = self.G
            if self._sonde is None:
                self._sonde = Stockage(self.reserve, 64, type_tampon=self.type_rearrange)
            ctx = G.ggml_init(L.ggml_init_params(mem_size=G.ggml_tensor_overhead() * 2 + 1024, mem_buffer=None,
                                                 no_alloc=True))
            try:
                t = G.ggml_new_tensor_4d(ctx, type_, *ne)
                G.ggml_backend_buffer_init_tensor(self._sonde.tampon, t)
                self._sondes[cle] = int(struct(t).extra or 0)
            finally:
                G.ggml_free(ctx)
        return self._sondes[cle]

    def place_hybride(self, octets: int) -> bool:
        """Un poids de plus en mode hybride (sa copie réarrangée ET les pages du fichier en RAM : 2 × octets) tient-il
        dans budget_rearrange moins MARGE_HYBRIDE (cache KV, instantanés, tampons de calcul, programme), avec ceux qui
        le sont déjà ? Sinon, le poids sera « complété » (la copie seule). Décidé poids par poids, dans l'ordre du
        chargement : sur une machine juste, les premières couches sont hybrides, les suivantes complétées. Mêmes choix
        que le planificateur (placement.py, mode_rearrangement) sur les PC de 16 et 32 Go essayés."""
        if self.budget_rearrange is None:
            self.budget_rearrange = budget_rearrangement(self.memoire)
        occupe = 2 * (self.octets_hybrides + octets) + (self.octets_rearranges - self.octets_hybrides)
        if occupe > self.budget_rearrange - MARGE_HYBRIDE:
            return False
        self.octets_hybrides += octets
        return True

    def rearranger(self, n: Noeud) -> Noeud | None:
        """
        Copie d'une matrice de poids (feuille contiguë de 2 axes, lue par mul_mat) dans le tampon CPU_REPACK de
        ggml : ggml l'y réécrit dans un format entrelacé (lignes par 4, 8 ou 16) que ses noyaux i8mm, dotprod, AVX2 ou
        AVX-512 lisent bien plus vite pour un lot de jetons (lecture du prompt ≈ 2 fois plus rapide) ; un jeton seul
        va aussi vite. C'est ce que llama.cpp (et Ollama) font par défaut. Le résultat n'est lisible QUE par mul_mat
        (ggml refuse toute autre opération dessus) : get_rows et dense gardent la feuille d'origine. Pas d'experts
        empilés (3 axes) : mul_mat_id réarrangé ne passe que par le noyau gemv, dont l'arrondi diffère de l'ancien
        chemin (voir calcul.lin, qui fait passer les matrices par le noyau gemm, lui identique bit à bit).
        Coûte une copie en RAM (les pages du mmap d'origine peuvent être rendues au système) : comptée dans
        octets_rearranges, bornée par budget_rearrange (au premier poids : 85 % de la mémoire disponible, sauf
        LUMEN_GGML_REARRANGER=1 qui n'en met pas). None si le format ou la forme ne s'y prête pas sur ce processeur,
        ou si le budget est atteint.
        """
        if self.type_rearrange is None or n.stockage is None or len(n.forme) != 2 or not self.est_contigu(n):
            return None
        if n.type not in self.blocs or self.sonde_rearrangement(n.type, n.ne) == 0:
            return None
        blck, _ = self.blocs[n.type]
        if n.ne[1] * n.ne[2] * n.ne[3] * (n.ne[0] // blck) >= 1 << 31 or n.ne[0] % 8:
            return None                                  # repack.cpp compte en int ; ne0 multiple de 8 (sinon -1)
        octets = self.octets(n.type, n.ne)
        if self.budget_rearrange is None:
            self.budget_rearrange = budget_rearrangement(self.memoire)
        if self.octets_rearranges + octets > self.budget_rearrange:
            return None
        n.stockage.attendre()
        G = self.G
        S = Stockage(self.reserve, octets, type_tampon=self.type_rearrange)
        self.marquer_poids(S)                            # carte : un poids réarrangé se calcule sur le processeur
        ctx = G.ggml_init(L.ggml_init_params(mem_size=G.ggml_tensor_overhead() * 2 + 1024, mem_buffer=None,
                                             no_alloc=True))
        try:
            t = G.ggml_new_tensor_4d(ctx, n.type, *n.ne)
            if G.ggml_backend_tensor_alloc(S.tampon, t, S.adresse) != L.GGML_STATUS_SUCCESS or not struct(t).extra:
                return None
            S.extra = int(struct(t).extra)
            G.ggml_backend_tensor_set(t, n.stockage.adresse + n.decalage, 0, octets)    # réécrit par ggml (repack)
        finally:
            G.ggml_free(ctx)
        self.octets_rearranges += octets
        r = Noeud(n.type, n.forme, n.ne, self.nb_contigu(n.type, n.ne))
        r.materialiser(S, 0)
        return r

    # ---------- formes

    def nb_contigu(self, type_: int, ne: tuple) -> tuple:
        blck, taille = self.blocs[type_]
        nb1 = taille * (ne[0] // blck)
        return (taille, nb1, nb1 * ne[1], nb1 * ne[1] * ne[2])

    def octets(self, type_: int, ne: tuple) -> int:
        blck, taille = self.blocs[type_]
        return taille * (ne[0] // blck) * ne[1] * ne[2] * ne[3]

    def est_contigu(self, n: Noeud) -> bool:
        """Comme ggml_is_contiguous : les axes de taille 1 ne comptent pas."""
        blck, taille = self.blocs[n.type]
        ne, nb = n.ne, n.nb
        if ne[0] != blck and nb[0] != taille:
            return False
        suivant = taille * ne[0] // blck
        for i in (1, 2, 3):
            if ne[i] != 1:
                if nb[i] != suivant:
                    return False
                suivant *= ne[i]
        return True

    def etendue(self, n: Noeud) -> int:
        """Octets couverts par n à partir de son début (pas compris)."""
        blck, taille = self.blocs[n.type]
        if n.nb[0] == taille or n.ne[0] == 1:
            e = taille * (n.ne[0] // blck)
        else:                                            # vue permutée (types non quantifiés)
            e = taille + (n.ne[0] - 1) * n.nb[0]
        for i in (1, 2, 3):
            e += (n.ne[i] - 1) * n.nb[i]
        return e

    # ---------- création de nœuds

    def noeud(self, type_: int, forme: Sequence[int], op, srcs: Sequence[Noeud], *, cout: int = 4,
              nb: tuple | None = None, effet: bool = False, copie: bool = False, groupe: bool = False) -> Tenseur:
        forme = tuple(int(d) for d in forme)
        if len(forme) > 4:
            raise ValueError(f"F-ggml : {len(forme)} axes (ggml en a 4 au plus)")
        ne = tuple(reversed(forme)) + (1,) * (4 - len(forme))
        n = Noeud(type_, forme, ne, nb if nb is not None else self.nb_contigu(type_, ne))
        n.op, n.srcs, n.cout, n.effet, n.copie, n.groupe = op, tuple(srcs), cout, effet, copie, groupe
        n.trace = self.trace_courante
        if self.be_carte is not None and n.srcs:         # affinité : la puce des poids lus, sinon la plus haute
            poids = [s.puce for s in n.srcs if s.poids]
            n.puce = max(poids) if poids else max(s.stockage.puce if s.stockage is not None else s.puce
                                                  for s in n.srcs)       # (un cache a pu passer sur la carte)
        if effet and self._effets_trace is not None:
            self._effets_trace.append(n)
        return Tenseur(n)

    def feuille(self, type_: int, forme: Sequence[int], stockage: Stockage, decalage: int = 0,
                nb: tuple | None = None) -> Tenseur:
        forme = tuple(int(d) for d in forme)
        ne = tuple(reversed(forme)) + (1,) * (4 - len(forme))
        n = Noeud(type_, forme, ne, nb if nb is not None else self.nb_contigu(type_, ne))
        n.materialiser(stockage, decalage)
        n.trace = self.trace_courante
        return Tenseur(n)

    def vue(self, x: Noeud, forme: Sequence[int], nb: tuple, decalage: int) -> Tenseur:
        """Vue de x (pas nb, décalage en octets depuis le début de x) : une feuille si x est matérialisé."""
        forme = tuple(int(d) for d in forme)
        if x.stockage is not None:
            return self.feuille(x.type, forme, x.stockage, x.decalage + decalage, nb)
        ne = tuple(reversed(forme)) + (1,) * (4 - len(forme))
        if nb[0] != self.blocs[x.type][1] and ne[0] > 1 and not any(nb[i] == self.blocs[x.type][1] and ne[i] > 1
                                                                  for i in range(4)):
            raise ValueError(f"vue de pas {nb} impossible à exprimer dans ggml (passer par contigu)")

        def op(b, t, ne=ne, nb=nb, d=decalage):
            # les pas sont des pas en mémoire : on vise la racine de t (ggml refuse une vue d'une vue permutée)
            s = struct(t)
            if s.view_src:
                return b.vue_pas(s.view_src, ne, nb, int(s.view_offs) + d)
            return b.vue_pas(t, ne, nb, d)

        return self.noeud(x.type, forme, op, (x,), nb=nb, cout=2)

    def allouer(self, octets: int, zero: bool = False, puce: int = 0) -> Stockage:
        """Un Stockage neuf, en RAM ou (puce = 1, s'il y a une carte) sur la carte ; carte pleine : en RAM."""
        if puce and self.reserve_carte is not None:
            try:
                return Stockage(self.reserve_carte, int(octets), zero=zero)
            except MemoryError as e:
                if not getattr(self, "_carte_pleine", False):
                    self._carte_pleine = True
                    sys.stderr.write(f"[lumen] {e} : tenseurs suivants en RAM\n")
        return Stockage(self.reserve, int(octets), zero=zero)

    def externe(self, octets: int, adresse: int, garde) -> Stockage:
        return Stockage(self.reserve, int(octets), externe=garde, adresse=adresse)

    # ---------- calcul

    def sous_graphe(self, racines: Sequence[Noeud], trace: int = 0) -> tuple[list[Noeud], list[Noeud]]:
        """Nœuds en attente nécessaires aux racines, dans l'ordre de création (topologique), et (traçage) les nœuds
        en attente venus d'ailleurs que la trace, à calculer d'abord."""
        vus: set[int] = set()
        pile = [r for r in racines if r.en_attente]
        sortie, externes = [], []
        while pile:
            n = pile.pop()
            if id(n) in vus:
                continue
            vus.add(id(n))
            if trace and n.trace != trace:
                externes.append(n)
                continue
            sortie.append(n)
            for s in n.srcs:
                if s.en_attente and id(s) not in vus:
                    pile.append(s)
        sortie.sort(key=lambda n: n.ordre)
        return sortie, externes

    def calculer(self, noeuds: Sequence[Noeud], attendre: bool = True) -> Travail | None:
        """Calcule (dans le fil de calcul) les nœuds en attente parmi `noeuds` et tout ce qui en dépend ; matérialise
        ceux-là et les nœuds du graphe que le Python tient encore. attendre : rend la main une fois fini."""
        if self.trace_courante:
            raise ErreurCalcul("vers_numpy, calculer ou copier un tenseur pendant le traçage d'une fonction "
                               "rejouable : la fonction doit rester un pur graphe (voir F.rejouable)")
        demandes = [n for n in noeuds if n.en_attente]
        if not demandes:
            if attendre:
                for n in noeuds:
                    if n.stockage is not None:
                        n.stockage.attendre()
            return None
        self.puce_courante = 0
        graphe, _ = self.sous_graphe(demandes)
        ids_demandes = {id(n) for n in demandes}
        a_garder = {id(n) for n in graphe
                    if id(n) in ids_demandes or (n.poignee is not None and n.poignee() is not None)}
        b = Construction(self, sum(n.cout for n in graphe) + 3 * len(graphe) + 3 * len(a_garder))
        plans, ecrits = [], []
        try:
            for n in graphe:
                if n.copie and id(n) in a_garder:
                    # copie directe vers son Stockage (contigu, copier, convertir) : un seul cpy
                    S = self.allouer(max(self.octets(n.type, n.ne), 1), puce=self._rangeable_sur_carte(n))
                    t = b.G.ggml_cpy(b.ctx, b.de(n.srcs[0]), b.destination(n, S))
                    b.t[id(n)] = t
                    b.noeuds.append(n)
                    b.racines.append(t)
                    plans.append((n, S, 0, self.nb_contigu(n.type, n.ne)))
                    continue
                t = b.construire(n)
                if n.groupe:                             # développé ici : ses opérations se suivent dans le graphe
                    b.racines.append(t)
                if n.effet:                              # écrit sur place (set_rows) : toujours dans le graphe
                    b.racines.append(t)
                    racine, _ = b.racine(t)
                    if racine in b.feuilles:
                        ecrits.append(b.feuilles[racine][0])
                if id(n) in a_garder:
                    plans.append(self._plan(b, n, t))
            gf = b.graphe()
            b.verifier(gf)
            lot = self.est_un_lot(gf)
        except BaseException:
            self.G.ggml_free(b.ctx)
            raise
        ctx, G = b.ctx, self.G

        def faire():
            try:
                self._calculer_graphe(gf, lot)
            finally:
                G.ggml_free(ctx)

        travail = Travail(faire, [b.garde, graphe], "graphe")
        for (n, S, dec, nb) in plans:
            n.materialiser(S, dec, nb)
            S.ecrivain = travail
        for S in ecrits:                                 # leur prochain lecteur attend ce travail
            S.ecrivain = travail
        self.travailleur.soumettre(travail)
        if attendre:
            travail.attendre()
        return travail

    def _plan(self, b: Construction, n: Noeud, t: int):
        """Comment garder n après le calcul : vue d'une feuille (aucune copie), ou copie vers un Stockage neuf."""
        racine, offs = b.racine(t)
        if racine in b.feuilles:
            S, dec = b.feuilles[racine]
            return (n, S, dec + offs, None)
        S = self.allouer(max(self.octets(n.type, n.ne), 1), puce=self._rangeable_sur_carte(n))
        d = b.destination(n, S)
        b.racines.append(b.G.ggml_cpy(b.ctx, t, d))
        return (n, S, 0, self.nb_contigu(n.type, n.ne))

    def _calculer_graphe(self, gf: int, lot: bool = False) -> None:
        """Dans le fil de calcul : ordonnanceur partagé, remis à zéro, alloué, calculé (fils de lecture si `lot`)."""
        G = self.G
        self._fils_du_graphe(lot)
        n = G.ggml_graph_n_nodes(gf) + G.ggml_graph_size(gf)
        if n > self.taille_sched:
            G.ggml_backend_sched_free(self.sched)
            while self.taille_sched < n:
                self.taille_sched *= 2
            self.sched = self.nouvel_ordonnanceur(self.taille_sched)
        G.ggml_backend_sched_reset(self.sched)
        if not G.ggml_backend_sched_alloc_graph(self.sched, gf):
            raise ErreurCalcul("allocation du graphe refusée (mémoire ?)")
        statut = G.ggml_backend_sched_graph_compute(self.sched, gf)
        if statut != L.GGML_STATUS_SUCCESS:
            raise ErreurCalcul(f"ggml_backend_sched_graph_compute : {L.ggml_status(statut).name}")

    def arret(self, noeuds: Sequence[Noeud], fonction: Callable) -> None:
        """Pendant le traçage d'une fonction rejouable : le calcul s'arrêtera une fois ces nœuds calculés, donnera le
        premier à `fonction` (tableau NumPy, valable pendant l'appel), puis continuera. Voir Etapes."""
        if self._arrets_trace is None or self.be_carte is None:
            raise ErreurCalcul("arret : seulement dans une fonction rejouable, avec une carte")
        self._arrets_trace.append((tuple(noeuds), fonction))

    def synchroniser(self) -> None:
        """Attend la fin de tous les calculs lancés."""
        t = self.travailleur.dernier
        if t is not None:
            t.fait.wait()

    def soumettre(self, faire: Callable[[], None], garde: list, nom: str = "") -> Travail:
        return self.travailleur.soumettre(Travail(faire, garde, nom))

    def fermer(self) -> None:
        self.synchroniser()
        self.travailleur.file.put(None)
        self._sonde = None
        self.reserve.vider()
        if self.reserve_carte is not None:
            self.reserve_carte.vider()


# ---------------------------------------------------------------------------------------------------------------
# Graphes rejoués

def aplatir(objet, feuilles: list, constantes: list):
    """Structure (tuple, list, dict) → squelette hachable ; les tenseurs vont dans `feuilles`, le reste (nombres,
    chaînes, None) dans `constantes` (ils font partie de la signature)."""
    from .calcul import PoidsGgml
    if isinstance(objet, Tenseur):
        feuilles.append(objet.noeud)
        return ("T",)
    if isinstance(objet, PoidsGgml):
        feuilles.append(objet.noeud)
        return ("P", objet.nom_type, objet.forme, objet.nom)
    if isinstance(objet, (tuple, list)):
        return (type(objet).__name__,) + tuple(aplatir(o, feuilles, constantes) for o in objet)
    if isinstance(objet, dict):
        return ("dict",) + tuple((k, aplatir(v, feuilles, constantes)) for k, v in objet.items())
    if objet is None or isinstance(objet, (bool, int, float, str, bytes)):
        constantes.append(objet)
        return ("C",)
    raise TypeError(f"rejouable : argument de type {type(objet).__name__} (tenseurs, nombres, listes, dicts)")


def reconstruire(squelette, feuilles: list, constantes: list):
    """Inverse d'aplatir : feuilles et constantes consommées dans l'ordre (listes inversées, pop)."""
    from .calcul import PoidsGgml
    k = squelette[0]
    if k == "T":
        return feuilles.pop()
    if k == "P":
        n = feuilles.pop()
        return n if isinstance(n, PoidsGgml) else PoidsGgml.de_noeud(n.noeud if isinstance(n, Tenseur) else n,
                                                                    squelette[1], squelette[2], squelette[3])
    if k == "C":
        return constantes.pop()
    if k == "dict":
        return {cle: reconstruire(v, feuilles, constantes) for cle, v in squelette[1:]}
    valeurs = [reconstruire(s, feuilles, constantes) for s in squelette[1:]]
    return tuple(valeurs) if k == "tuple" else valeurs


class Trace:
    """Un graphe tracé pour une signature : son contexte, son ordonnanceur, et comment le rebrancher."""

    def __init__(self, m: Moteur):
        self.m = m
        self.ctx = None
        self.gf = None
        self.sched = None
        self.args: list[int] = []                 # tenseur feuille de chaque argument (0 : argument inutilisé)
        self.dependants: dict[int, list] = {}      # feuille rebranchable → [(struct, view_offs)]
        self.adresses: dict[int, tuple] = {}       # feuille rebranchable → (adresse, tampon, extra) courants
        self.sorties: list[tuple] = []             # comment rendre chaque sortie
        self.squelette_sortie = None
        self.constantes_sortie: list = []
        self.garde: list = []                      # stockages des constantes et des poids
        self.alloue = False
        self.ecrits: set[int] = set()              # arguments écrits sur place (set_rows)
        self.n_noeuds = 0
        self.appels = 0                            # appels de ce graphe (les deux premiers : tracé, puis CUDA graph)
        self.lot = False                           # lit un lot de jetons : fils de lecture (Moteur.est_un_lot)
        self.casse = False                         # un calcul de ce graphe a échoué : retracé au prochain appel
        self.arrets: list[tuple] = []              # (tenseurs ggml, fonction) : voir Etapes
        self.etapes: Etapes | None = None

    def liberer(self):
        G = self.m.G
        self.etapes = None
        if self.sched:
            G.ggml_backend_sched_free(self.sched)
            self.sched = None
        if self.ctx:
            G.ggml_free(self.ctx)
            self.ctx = None


class _Ensemble(ctypes.Structure):
    _fields_ = [("size", ctypes.c_size_t), ("used", ctypes.c_void_p), ("keys", ctypes.c_void_p)]


class _Graphe(ctypes.Structure):
    """ggml_cgraph, d'un en-tête privé de ggml (ggml-impl.h) : Etapes vérifie ces champs sur un graphe connu avant de s'en
    servir."""
    _fields_ = [("size", ctypes.c_int), ("n_nodes", ctypes.c_int), ("n_leafs", ctypes.c_int), ("nodes", ctypes.c_void_p),
                ("grads", ctypes.c_void_p), ("grad_accs", ctypes.c_void_p), ("leafs", ctypes.c_void_p),
                ("use_counts", ctypes.c_void_p), ("visited_hash_set", _Ensemble), ("order", ctypes.c_int),
                ("uid", ctypes.c_uint64)]


class Etapes:
    """
    Un graphe rejoué qui s'arrête en chemin (Moteur.arret) : la carte calcule jusqu'à l'arrêt, le Python lit un résultat
    et prépare la suite (experts à lire sur le SSD : architectures/experts_etages.py), puis la carte reprend.

    Un rappel hôte (F.rappel_hote) fait la même chose par l'ordonnanceur de ggml, mais chaque aller-retour y réveille
    tous les fils du processeur. Ici le graphe entier est alloué par l'ordonnanceur, une fois, puis ses nœuds sont donnés
    au backend de la carte par tranches (des ggml_cgraph sans rien à eux, comme ggml_graph_view), depuis le seul fil de
    calcul. Un arrêt coûte ≈ 15 µs (RTX 5080, 13/12/2026) : lancement, copie du résultat, attente.

    Chaque tranche porte un numéro à elle (uid) : ggml-cuda reconnaît son CUDA graph sans en comparer les nœuds. Les
    adresses des tenseurs de la carte ne changent jamais d'un appel à l'autre (voir Rejouable.__call__).

    Conditions, vérifiées ici : tout se calcule sur la carte, sauf ce qui ne lit que la RAM (plongement du jeton, quand sa
    table y reste) et les copies des sorties vers la RAM.
    """
    _uids = itertools.count(1 << 62)            # loin des numéros que ggml donne à ses propres graphes
    SANS_CALCUL = {L.GGML_OP_NONE, L.GGML_OP_RESHAPE, L.GGML_OP_VIEW, L.GGML_OP_PERMUTE, L.GGML_OP_TRANSPOSE}

    @staticmethod
    def sources(G, gf: int) -> dict[int, tuple]:
        """Les sources de chaque nœud, avant que l'ordonnanceur ne les remplace par des copies sur la carte."""
        return {t: tuple(struct(t).src) for t in (G.ggml_graph_node(gf, i) for i in range(G.ggml_graph_n_nodes(gf)))}

    def __init__(self, m: Moteur, trace: Trace, sources: dict[int, tuple]):
        G, gf = m.G, trace.gf
        self.m = m
        n = G.ggml_graph_n_nodes(gf)
        noeuds = [G.ggml_graph_node(gf, i) for i in range(n)]
        g = _Graphe.from_address(gf)
        tableau = (ctypes.c_void_p * n).from_address(g.nodes) if g.n_nodes == n and g.nodes else ()
        if g.size != G.ggml_graph_size(gf) or list(tableau) != noeuds or not g.visited_hash_set.size:
            raise ErreurCalcul("étapes : ggml_cgraph n'a pas la forme attendue")
        rang = {t: i for i, t in enumerate(noeuds)}
        arrets = sorted((max(rang[t] for t in ts), ts[0], f) for ts, f in trace.arrets)
        # ("entrees", [(copie sur la carte, struct de la source en RAM, octets)]) ; ("calcul", graphe de la carte) ;
        # ("processeur", graphe) ; ("arret", tenseur, vue, fonction) ; ("sortie", tenseur, struct de la copie, octets)
        self.actions: list[tuple] = []
        self._graphes, vues, entrees = [], set(), []
        debut, genre = 0, None

        def couper(fin: int) -> None:
            nonlocal debut, genre, entrees
            if genre is not None:
                if entrees:
                    self.actions.append(("entrees", entrees))
                    entrees = []
                v = _Graphe(size=0, n_nodes=fin - debut, n_leafs=0, nodes=g.nodes + 8 * debut,
                                  use_counts=g.use_counts, visited_hash_set=g.visited_hash_set, order=g.order,
                                  uid=next(self._uids))
                self._graphes.append(v)
                self.actions.append((genre, ctypes.addressof(v)))
            debut, genre = fin, None

        for i, t in enumerate(noeuds):
            s = struct(t)
            if s.op not in self.SANS_CALCUL:
                if G.ggml_backend_sched_get_tensor_backend(trace.sched, t) == m.be_carte:
                    if genre == "processeur":
                        couper(i)
                    genre = "calcul"
                    for a, b in zip(sources[t], s.src):
                        if a != b and b not in vues:
                            vues.add(b)
                            if self._carte(a) or not self._carte(b):
                                raise ErreurCalcul("étapes : copie inattendue entre la carte et la RAM")
                            entrees.append((b, struct(a), G.ggml_nbytes(a)))
                elif not any(self._carte(a) for a in sources[t] if a):
                    if genre == "calcul":
                        couper(i)
                    genre = "processeur"
                else:
                    a = sources[t][0]
                    if (s.op != L.GGML_OP_CPY or not self._carte(a) or struct(a).type != s.type
                            or G.ggml_nbytes(a) != G.ggml_nbytes(t) or not G.ggml_is_contiguous(a)
                            or not G.ggml_is_contiguous(t)):
                        raise ErreurCalcul(f"étapes : {G.ggml_op_desc(t).decode()} se calcule sur le processeur")
                    couper(i)
                    debut = i + 1
                    self.actions.append(("sortie", a, s, G.ggml_nbytes(a)))
            while arrets and arrets[0][0] == i:
                _, lu, fonction = arrets.pop(0)
                couper(i + 1)
                self.actions.append(("arret", lu, self._tampon(lu), fonction))
        couper(n)

    def _carte(self, t: int) -> bool:
        s = struct(t)
        tampon = struct(s.view_src).buffer if s.view_src else s.buffer
        return bool(tampon) and self.m.est_sur_carte(tampon)

    def _tampon(self, t: int) -> np.ndarray:
        """Un tableau en RAM épinglée (copie sans détour) pour lire le tenseur t de la carte."""
        s, G = struct(t), self.m.G
        if not self._carte(t) or not G.ggml_is_contiguous(t) or s.type not in (L.GGML_TYPE_I32, L.GGML_TYPE_F32):
            raise ErreurCalcul("étapes : un arrêt lit un tenseur i32 ou f32 contigu de la carte")
        octets = int(G.ggml_nbytes(t))
        S = Stockage(self.m.reserve, octets, type_tampon=G.ggml_backend_dev_host_buffer_type(self.m.dev_carte))
        self._graphes.append(S)                     # gardé vivant
        forme = tuple(d for d in reversed(tuple(s.ne)))
        while len(forme) > 1 and forme[0] == 1:
            forme = forme[1:]
        return S.vue_hote(0, octets).view(np.int32 if s.type == L.GGML_TYPE_I32 else np.float32).reshape(forme)

    def calculer(self) -> None:
        """Dans le fil de calcul. Une erreur d'une `fonction` remonte telle quelle (le graphe sera retracé)."""
        G, be = self.m.G, self.m.be_carte
        try:
            for action in self.actions:
                genre = action[0]
                if genre == "calcul":
                    statut = G.ggml_backend_graph_compute_async(be, action[1])
                    if statut != L.GGML_STATUS_SUCCESS:
                        raise ErreurCalcul(f"étapes : calcul {L.ggml_status(statut).name}")
                elif genre == "entrees":
                    for copie, source, octets in action[1]:
                        G.ggml_backend_tensor_set_async(be, copie, source.data, 0, octets)
                elif genre == "processeur":
                    self.m._fils_du_graphe(False)
                    statut = G.ggml_backend_graph_compute(self.m.be, action[1])
                    if statut != L.GGML_STATUS_SUCCESS:
                        raise ErreurCalcul(f"étapes : calcul {L.ggml_status(statut).name}")
                elif genre == "arret":
                    _, t, vue, fonction = action
                    G.ggml_backend_tensor_get_async(be, t, vue.ctypes.data, 0, vue.nbytes)
                    G.ggml_backend_synchronize(be)
                    fonction(vue)
                else:
                    _, t, sortie, octets = action
                    G.ggml_backend_tensor_get_async(be, t, sortie.data, 0, octets)
                    G.ggml_backend_synchronize(be)
        finally:
            G.ggml_backend_synchronize(be)


class Rejouable:
    """Voir F.rejouable (calcul/interface.py) : la fonction est tracée une fois par signature, puis rejouée."""

    def __init__(self, m: Moteur, fonction: Callable):
        self.m, self.fonction = m, fonction
        self.traces: dict[tuple, Trace] = {}
        self.appels = 0
        self.tracages = 0
        self.chauffe = False             # le dernier appel a tracé un graphe ou capturé son CUDA graph

    def __call__(self, *args):
        feuilles: list[Noeud] = []
        constantes: list = []
        squelette = aplatir(args, feuilles, constantes)
        if self.m.be_carte is not None:
            # carte : arguments matérialisés d'abord ; leur puce, et pour ceux de la carte leur adresse, entrent dans la
            # signature. ggml_backend_sched numérote chaque morceau du graphe à l'allocation, et ggml-cuda rejoue
            # alors son CUDA graph capturé sans plus rien vérifier : un tenseur de la carte rebranché ailleurs serait lu
            # et écrit à l'ANCIENNE adresse. Une adresse neuve (caches et états d'une nouvelle requête) donne donc un
            # graphe neuf ; d'un jeton à l'autre, caches et états sont écrits sur place et l'adresse ne change pas.
            attente = [n for n in feuilles if n.en_attente]
            if attente:
                self.m.calculer(attente, attendre=False)
            sig = (squelette, tuple(constantes),
                   tuple((n.type, n.ne, n.nb, n.stockage.puce, n.stockage.adresse + n.decalage if n.stockage.puce else 0)
                         for n in feuilles))
        else:
            sig = (squelette, tuple(constantes), tuple((n.type, n.ne, n.nb) for n in feuilles))
        trace = self.traces.pop(sig, None)
        if trace is not None and trace.casse:
            # un calcul de ce graphe a échoué (rebranchement ou allocation à moitié faits) : on ne le rejoue plus, on le
            # retrace ; sans cela chaque requête suivante échouait à son tour, jusqu'au redémarrage du moteur
            self.m.synchroniser()
            try:
                trace.liberer()
            except Exception:                                # noqa: BLE001 (état de ggml incertain après l'échec)
                pass
            trace = None
        if trace is None:
            trace = self._tracer(squelette, constantes, feuilles)
            if len(self.traces) >= TRACES_MAX:               # la plus ancienne (un palier de cache dépassé…) part
                self.m.synchroniser()
                self.traces.pop(next(iter(self.traces))).liberer()
        self.traces[sig] = trace                             # en dernier : l'ordre du dict est celui des usages
        self.appels += 1
        trace.appels += 1
        # appel « de chauffe » : graphe tracé et alloué (1er appel), ou CUDA graph capturé (2e) ; plus lent qu'un
        # appel ordinaire, il ne doit pas servir de mesure (réglage du MTP, speculation.Reglage)
        self.chauffe = trace.appels <= 2
        return self._lancer(trace, feuilles)

    def liberer(self):
        if threading.current_thread() is not self.m.travailleur:     # jamais attendre le fil de calcul depuis lui-même
            self.m.synchroniser()
        for t in self.traces.values():
            t.liberer()
        self.traces.clear()

    def __del__(self):
        """Sans attendre : le ramasse-miettes passe dans n'importe quel fil, y compris un fil qu'un calcul en cours
        attend (lecteurs des experts d'un rappel hôte, lot P4 : attendre ici le fil de calcul les bloquait tous les
        deux). Les traces sont rendues par le fil de calcul lui-même, après les calculs déjà lancés (file dans l'ordre ;
        de même dans le fil de calcul, qui peut être au milieu d'un graphe, dans un rappel hôte)."""
        try:
            if not self.traces:
                return
            traces = list(self.traces.values())
            self.traces.clear()
            self.m.soumettre(lambda traces=traces: [t.liberer() for t in traces], [], "traces rendues")
        except Exception:
            pass

    # ---------- traçage

    def _tracer(self, squelette, constantes, feuilles: list[Noeud]) -> Trace:
        m = self.m
        if m.trace_courante:
            raise ErreurCalcul("rejouable : une fonction rejouable n'en appelle pas une autre pendant son traçage")
        self.tracages += 1
        ident = next(m._traces)
        places = []                                      # un nœud « argument » par tenseur (mêmes type, ne, nb)
        for i, n in enumerate(feuilles):
            p = Noeud(n.type, n.forme, n.ne, n.nb)
            p.arg, p.trace = i, ident
            p.puce, p.poids = (n.stockage.puce if n.stockage is not None else n.puce), n.poids    # affinités
            places.append(p)
        # reconstruire() refait la structure des arguments (les Poids redeviennent des PoidsGgml)
        args_feuilles = list(reversed([Tenseur(p) for p in places]))
        m.trace_courante = ident
        effets_avant, arrets = [], []
        try:
            args = reconstruire(squelette, args_feuilles, list(reversed(constantes)))
            m._effets_trace, m._arrets_trace = effets_avant, arrets
            sortie = self.fonction(*args)
        finally:
            m.trace_courante = 0
            m._effets_trace = m._arrets_trace = None
        sorties: list[Noeud] = []
        consts_s: list = []
        trace = Trace(m)
        trace.squelette_sortie = aplatir(sortie, sorties, consts_s)
        trace.constantes_sortie = consts_s
        effets = [n for n in effets_avant if n.en_attente]
        racines = [n for n in sorties if n.en_attente] + effets + [n for ns, _ in arrets for n in ns]
        # nœuds en attente venus d'ailleurs que la trace : calculés d'abord, puis constantes du graphe
        graphe, externes = m.sous_graphe(racines, ident)
        if externes:
            m.calculer(externes, attendre=True)
            graphe, externes = m.sous_graphe(racines, ident)
        b = Construction(m, sum(n.cout for n in graphe) + 3 * len(graphe) + 3 * len(sorties) + len(places) + 8)
        try:
            for n in graphe:
                t = b.construire(n)
                if n.effet or n.groupe:
                    b.racines.append(t)
            trace.args = [b.base_args.get(i, 0) for i in range(len(places))]
            ordre = {b.t[id(n)]: n.ordre for n in graphe if n.effet or n.groupe}
            for ns, fonction in arrets:         # leurs nœuds sont développés à leur rang : rien de ce qui suit dans la
                for n in ns:                    # fonction (et qui dépend de ce que l'arrêt prépare) ne passe avant eux
                    b.racines.append(b.t[id(n)])
                    ordre[b.t[id(n)]] = max(x.ordre for x in ns)
                trace.arrets.append((tuple(b.t[id(n)] for n in ns), fonction))
            for n in sorties:
                avant = len(b.racines)
                trace.sorties.append(self._plan_sortie(b, trace, n, places))
                for r in b.racines[avant:]:
                    ordre[r] = n.ordre
            # chaque copie de sortie juste après sa source (et non toutes à la fin) : l'allocateur libère ces tenseurs
            # au fur et à mesure (vérification MTP du 27B : 140 Mio de moins sur la carte par graphe)
            b.racines.sort(key=lambda r: ordre.get(r, -1))
            gf = b.graphe()
            b.verifier(gf)
            trace.lot = m.est_un_lot(gf)
        except BaseException:
            m.G.ggml_free(b.ctx)
            raise
        trace.ctx, trace.gf = b.ctx, gf
        trace.garde = list(b.garde)
        G = m.G
        trace.n_noeuds = G.ggml_graph_n_nodes(gf)
        for i in range(trace.n_noeuds):                     # arguments écrits sur place (set_rows sur un argument)
            s = struct(G.ggml_graph_node(gf, i))
            if s.op == L.GGML_OP_SET_ROWS and s.view_src in b.args:
                trace.ecrits.add(b.args[s.view_src])
        taille = G.ggml_graph_size(gf) + G.ggml_graph_n_nodes(gf) + 64
        trace.sched = m.nouvel_ordonnanceur(taille)
        return trace

    def _plan_sortie(self, b: Construction, trace: Trace, n: Noeud, places: list[Noeud]) -> tuple:
        if n.arg >= 0:
            return ("argument", n.arg)
        if n.stockage is not None:
            return ("constante", n)
        t = b.t[id(n)]
        racine, offs = b.racine(t)
        if racine in b.args:
            i = b.args[racine]
            p = places[i]
            meme = n.ne == p.ne and n.nb == p.nb and offs == 0 and n.type == p.type
            return ("vue_argument", i, offs, n.type, n.forme, n.nb, meme)
        if racine in b.feuilles:
            S, dec = b.feuilles[racine]
            return ("constante_vue", S, dec + offs, n.type, n.forme, n.nb)
        # copie vers une destination rebranchable (Stockage neuf à chaque appel), toujours en RAM : avec une carte, un
        # tampon de la carte ne se rebranche jamais (CUDA graphs, voir _lancer) ; le cpy vers la RAM se fait dans un
        # morceau du processeur, hors du graphe capturé
        octets = max(self.m.octets(n.type, n.ne), 1)
        d = b.G.ggml_new_tensor_4d(b.ctx, n.type, *n.ne)
        b.racines.append(b.G.ggml_cpy(b.ctx, t, d))
        return ("copie", d, octets, n.type, n.forme, 0)

    # ---------- appel

    def _lancer(self, trace: Trace, feuilles: list[Noeud]):
        m = self.m
        attente = [n for n in feuilles if n.en_attente]
        if attente:
            m.calculer(attente, attendre=False)
        G = m.G
        # trace.adresses : adresses telles que les laisseront les calculs DÉJÀ soumis (file FIFO), tenue ici.
        # Le TAMPON compte autant que l'adresse : un bloc rendu quand la réserve est pleine est libéré, et un bloc neuf
        # peut retomber à la même adresse avec un autre tampon ggml ; la feuille gardait alors l'ancien tampon, déjà
        # libéré, que ggml lisait (« access violation reading 0xFFFFFFFFFFFFFFFF », réponses coupées). Rebrancher le
        # seul tampon ne touche pas à data : un CUDA graph capturé reste valable.
        liens: list[tuple[int, int, int, int]] = []     # (feuille, adresse, tampon, extra)
        garde: list = [trace]
        for a, n in zip(trace.args, feuilles):
            if not a:
                continue
            S = n.stockage
            garde.append(S)
            adresse = S.adresse + n.decalage
            cle = (adresse, S.tampon, S.extra)
            if trace.adresses.get(a) != cle:
                liens.append((a, adresse, S.tampon, S.extra))
                trace.adresses[a] = cle
        sorties_n: list = []
        nouveaux: list[tuple[Stockage, int]] = []
        for s in trace.sorties:
            k = s[0]
            if k == "argument":
                sorties_n.append(_poignee(feuilles[s[1]]))
            elif k == "constante":
                sorties_n.append(_poignee(s[1]))
            elif k == "vue_argument":
                _, i, offs, type_, forme, nb, meme = s
                src = feuilles[i]
                if meme:
                    sorties_n.append(_poignee(src))
                else:
                    sorties_n.append(m.feuille(type_, forme, src.stockage, src.decalage + offs, nb))
            elif k == "constante_vue":
                _, S, dec, type_, forme, nb = s
                sorties_n.append(m.feuille(type_, forme, S, dec, nb))
            else:
                _, d, octets, type_, forme, puce = s
                S = m.allouer(octets, puce=puce)
                if S.puce != puce:                   # carte pleine : le graphe a rangé ce cpy sur la carte
                    raise ErreurCalcul("rejouable : plus de place sur la carte pour une sortie du graphe")
                garde.append(S)
                nouveaux.append((S, d))
                cle = (S.adresse, S.tampon, 0)
                if trace.adresses.get(d) != cle:
                    liens.append((d, S.adresse, S.tampon, 0))
                    trace.adresses[d] = cle
                sorties_n.append(m.feuille(type_, forme, S))

        def faire(trace=trace):
            try:
                calcul_rejoue()
            except BaseException:
                trace.casse = True          # rebranchement ou allocation peut-être à moitié faits : retracé ensuite
                raise

        def calcul_rejoue(trace=trace, liens=liens):
            if not trace.alloue:
                for (a, adresse, tampon, _extra) in liens:
                    if G.ggml_backend_tensor_alloc(tampon, a, adresse) != L.GGML_STATUS_SUCCESS:
                        raise ErreurCalcul("rejouable : ggml_backend_tensor_alloc a refusé une entrée")
                sources = Etapes.sources(G, trace.gf) if trace.arrets else None
                if not G.ggml_backend_sched_alloc_graph(trace.sched, trace.gf):
                    raise ErreurCalcul("rejouable : allocation du graphe refusée")
                if sources is not None:
                    trace.etapes = Etapes(m, trace, sources)
                # vues des feuilles rebranchables (set_rows, cpy, vues) : décalage noté après l'allocation
                rebranchables = {a for (a, _, _, _) in liens}
                trace.dependants = {}
                for i in range(trace.n_noeuds):
                    s = struct(G.ggml_graph_node(trace.gf, i))
                    if s.view_src and s.view_src in rebranchables:
                        trace.dependants.setdefault(s.view_src, []).append((s, int(s.view_offs)))
                trace.alloue = True
            else:
                for (a, adresse, tampon, extra) in liens:
                    s = struct(a)
                    # extra : le format entrelacé d'un poids réarrangé (ce que init_tensor de son tampon y mettrait)
                    s.data, s.buffer, s.extra = adresse, tampon, extra or None
                    for (v, offs) in trace.dependants.get(a, ()):
                        v.data, v.buffer = adresse + offs, tampon
            if trace.etapes is not None:
                trace.etapes.calculer()
                return
            m._fils_du_graphe(trace.lot)
            statut = G.ggml_backend_sched_graph_compute(trace.sched, trace.gf)
            if statut != L.GGML_STATUS_SUCCESS:
                raise ErreurCalcul(f"rejouable : calcul {L.ggml_status(statut).name}")

        travail = m.soumettre(faire, garde, "rejoué")
        for (S, _) in nouveaux:
            S.ecrivain = travail
        for i in trace.ecrits:
            feuilles[i].stockage.ecrivain = travail
        sorties_rev = list(reversed(sorties_n))
        return reconstruire(trace.squelette_sortie, sorties_rev, list(reversed(trace.constantes_sortie)))


def _poignee(n: Noeud) -> Tenseur:
    p = n.poignee() if n.poignee is not None else None
    return p if p is not None else Tenseur(n)


__all__ = ["ErreurCalcul", "Moteur", "Noeud", "Rejouable", "Stockage", "Tenseur", "Travail", "coeurs_performants",
           "fils_par_defaut", "NOMS_F", "TYPES_F", "CODES_GGUF"]
