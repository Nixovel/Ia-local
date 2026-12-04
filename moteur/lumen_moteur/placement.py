# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Planificateur de placement (lot C3 ; docs/multiplateforme.md § 4.3, § 4.4 et § 5) : sur PC (F-ggml), quelle partie du
modèle va sur quelle puce, et combien de mémoire reçoit chaque arène, dans l'un des deux modes de mémoire de Lumen.

  detecter(chemin=None, ggml=None) -> Machine
      Les puces, par ggml_backend_dev_* (calcul/ggml/_lib.py, lot S3) quand il existe ; sinon un repli sans dépendance
      obligatoire : /proc/meminfo et sysfs (Linux), sysctl, vm_stat et diskutil (macOS), ctypes et PowerShell
      (Windows), nvidia-smi s'il est installé. Plus la RAM et le disque qui porte `chemin` (type et débit estimé).
      Aucun calcul, et rien sur la puce graphique (sauf ce que ggml fait pour lister ses puces). ggml=False : repli seul.
  resumer(gguf | chemin) -> ResumeModele
      Ce que le planificateur doit savoir du modèle, tiré de l'en-tête GGUF seul (aucun poids lu) : parties dense et
      experts, cache KV par jeton, couches, MoE ou non.
  planifier(resume, machine, memoire="rapide", contexte=None, backend=None) -> Plan
      Le plan : une répartition (ci-dessous), le type du cache KV, le budget de chaque arène, la vitesse estimée
      (§ 4.4) et une explication en français pour l'utilisateur. PlacementImpossible (message en français) si le
      modèle ne peut pas tourner sur cette machine.
  comparer_modes(resume, machine, …) -> {"rapide": Plan, "econome": Plan}
  Plan.vers_dict(), Plan.vers_ps()     ce que /props et /lumen/api/ps montreront du plan (forme : voir vers_ps).
  MicroBanc, Mesure, lancer_banc(), appliquer_banc()   le micro-banc du premier lancement (branché par le lot C2).
  planifier_carte(tenseurs, meta, libre, totale, octets_carte, mtp=…, processeur=…, dxgi=…) -> ChoixCarte
      Lot P3, branché au chargement par F-ggml avec une carte (CalculGgml) : nombre de couches sur la carte, tête de
      sortie et tête MTP, d'après la mémoire libre réelle de la carte, le budget DXGI (Windows) et les débits du
      micro-banc (processeur_mesure) ; voir la section « Carte de F-ggml au chargement ».

Répartitions (§ 4.3) :
  carte               tout sur la carte, ou sur la puce intégrée ;
  couches             N couches sur la carte, les autres sur le processeur (num_gpu d'Ollama, -ngl de llama.cpp) ;
  experts_processeur  partie dense et cache KV sur la carte ; experts en RAM, calculés par le processeur (--cpu-moe) ;
                      les plus utilisés (profil d'usage, outils/profil.py) restent aussi sur la carte, dans la mémoire
                      qui reste : un ensemble fixe, choisi au chargement, sans copie pendant la génération ;
  ssd                 modèle qui ne tient pas en mémoire (§ 5), en trois étages : experts chauds dans une arène sur la
                      carte, tièdes dans une arène en RAM épinglée (zones tampon du prompt comprises), froids lus sur le
                      SSD NVMe à la demande ; sans carte, deux étages (RAM et SSD) ;
  processeur          tout sur le processeur (pas de carte, ou carte qui n'accélère pas ce modèle).

Modes de mémoire : les mêmes que sur Mac (modele.py, MODES_MEMOIRE ; option --memoire, variable LUMEN_MEMOIRE,
/lumen/api/reglages côté Node).
  rapide   la mémoire sert la vitesse : RAM jusqu'à 85 % de l'ordinateur (65 % sous macOS ; dans la limite de la
           mémoire disponible : libre, plus les caches et pages que le système rend à la demande), cache KV
           f16 (q8_0 seulement s'il met plus du modèle sur la puce rapide), 4 instantanés de conversation.
  econome  RAM visée : 12 Gio au plus (≈ 12,9 Go, dans les « 11 à 14 Go » du mode econome du Mac) et la moitié de la
           RAM de l'ordinateur, pour laisser de la place aux autres applications ; cache KV q8_0 (moitié moins gros),
           2 instantanés ; un modèle géant garde moins d'experts en RAM et lit plus sur le SSD. Si le modèle a besoin de
           plus, le plus petit budget qui marche (jusqu'au budget rapide), avec un avertissement.
  Le plan econome est toujours un plan que le mode rapide aurait pu choisir (même budget de carte, budget de RAM plus
  petit, mêmes réglages possibles) : le mode rapide est donc au moins aussi rapide, d'après le modèle de vitesse.

Règles de sécurité :
  - jamais plus de 90 % de la mémoire d'une carte, ni plus que sa mémoire libre ;
  - sous Windows, rester sous le budget DXGI : au-delà, le pilote déborde en mémoire système sans erreur et tout
    ralentit (§ 5). ggml-vulkan le donne (VK_EXT_memory_budget : sa mémoire libre est le budget moins l'usage) ;
    inconnu, on reste sous 85 % de la carte ;
  - un modèle qui ne tient pas en mémoire doit relire des experts sur le disque à chaque mot : refusé, avec un message
    clair, sur un SSD SATA ou un disque dur ; un modèle dense trop gros est refusé tout court ;
  - refus seulement si c'est impossible avec la RAM de l'ordinateur : un modèle qui ne tient pas dans la mémoire
    disponible à l'instant (autre modèle chargé, applications ouvertes) est planifié pour la mémoire de l'ordinateur,
    avec un avertissement (« fermez des applications ») et Plan.ram_manquante.

Mémoire unifiée (puce intégrée, Mac) : une seule arène d'experts (LRU), lue directement par la puce et où le SSD
écrit directement (§ 5, point 5), bornée par la mémoire de la puce et par le budget de RAM. Sur ce Mac, Flash-Next
Q2_0 donne ≈ 14 Gio d'experts et ≈ 20 Gio en rapide, ≈ 6 Gio et 12 Gio en econome : les réglages mesurés du vrai
moteur (14 et 6,5 Gio ; 19,7 et 11,4 à 12,5 Gio).

Modèle de vitesse (§ 4.4) : la génération est bornée par la mémoire. Le temps d'un jeton est la somme, sur chaque
étage, des octets qu'il lit divisés par 0,75 × sa bande passante (rapport calé sur ce Mac : 122 Go/s utiles sur 153),
plus les lectures sur le disque (à son débit), les copies et passages entre puces, et l'attente du routeur quand des
experts sont lus à la demande (0,2 ms par couche : (39 − 29) ms sur 48 couches, Flash-Next tout en RAM sur ce Mac).
Taux de réussite d'un cache d'experts (LRU) : interpolé sur les mesures de Flash-Next (docs/mlx-et-ssd.md : 53 % à
2,1 Go, 69 % à 4,1, 86 % à 8,3, 95,6 % à 16,6 sur 34 Go d'experts) ; un ensemble fixe d'experts fait deux fois plus
de défauts qu'un LRU (même source). Cache KV q8_0 : moitié moins de mémoire, compté aussi lent à lire que f16
(quantification à l'écriture, déquantification dans l'attention). Ce sont des estimations : le micro-banc (lot C2) et
le banc du lot I2 remplacent les bandes passantes et les débits par des mesures.

Ce que les autres lots branchent :
  - S3 : calcul/ggml/_lib.py. detecter() y prend, dans l'ordre, une fonction puces() (liste de dictionnaires : nom,
    identifiant, type, backend, memoire_libre, memoire_totale ; voir _puces_ggml), sinon les fonctions ctypes
    ggml_backend_dev_count/get/name/description/type/memory et ggml_backend_dev_backend_reg + ggml_backend_reg_name,
    au niveau du module ou sur sa bibliothèque chargée (attribut lib ou bibliotheque). Les backends dynamiques
    (GGML_BACKEND_DL) sont chargés par _lib lui-même.
  - C2 : une classe qui réalise MicroBanc.mesurer(puce) ; lancer_banc() garde les mesures dans
    ~/.lumen/banc-puces.json (LUMEN_ETAT_DIR) et appliquer_banc() les reporte dans la Machine avant planifier().
    Le Plan donne à F-ggml : backend (LUMEN_CALCUL), couches_carte, sortie_carte, type_kv, contexte et les arènes
    (calcul/interface.py : arene(octets, ou), cache_kv(type)).
  - B4 et serveur.py : /props ajoute « lumen_plan » (Plan.vers_dict()) ; agent/strata.ts en tire /lumen/api/ps
    (Plan.vers_ps() en donne la forme : size, size_vram, context_length, lumen_plan).
  - P4 : les arènes « experts » et « zones » de la répartition ssd (places, emplacement) pour calcul/ggml/experts.py.

Ligne de commande : python -m lumen_moteur.placement [MODELE.gguf] [--memoire rapide|econome|les-deux]
                    [--contexte N] [--backend ggml-cpu|ggml-vulkan|…] [--sans-ggml] [--json]
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable, Protocol

GO = 10 ** 9
GIO = 1 << 30
MIO = 1 << 20

MODES = ("rapide", "econome")
REPARTITIONS = ("carte", "couches", "experts_processeur", "ssd", "processeur")
TYPES_PUCE = ("processeur", "carte", "integree")
TYPES_DISQUE = ("nvme", "sata", "hdd", "inconnu")
TYPES_KV = ("f16", "q8_0")

# Mémoire de la carte
PART_CARTE = 0.90                 # jamais plus de 90 % de la mémoire d'une carte
PART_WDDM = 0.85                  # Windows, budget DXGI inconnu : rester sous 85 % de la carte
# Mémoire de l'ordinateur (RAM)
PART_RAM_RAPIDE = 0.85            # mode rapide : au plus 85 % de la RAM…
# … 65 % sous macOS : la puce graphique n'y a que ≈ 75 % de la mémoire, et le moteur faisait échanger le système dès
# 23 à 24 Go sur 32 (modele.py) ; 65 % de 32 Go ≈ 20,8 Gio, le mode rapide mesuré du Mac (≈ 19,7 Gio)
PARTS_RAM_RAPIDE = {"darwin": 0.65}
RESERVE_SYSTEME = 512 * MIO       # … et ce qui est libre moins une réserve (512 Mio, ou 5 % de la RAM si c'est plus)
PART_RESERVE = 0.05
CIBLE_ECONOME = 12 * GIO          # mode econome : 12 Gio au plus (≈ 12,9 Go)…
PART_RAM_ECONOME = 0.50           # … et la moitié de la RAM
PAS_ECONOME = 128 * MIO           # modèle qui demande plus que le budget econome : budget augmenté par pas de 128 Mio

# Réglages de chaque mode (pendant de modele.MODES_MEMOIRE sur Mac). Le mode rapide essaie aussi les réglages du mode
# econome (q8_0, 2 instantanés) et garde le plus rapide : il est ainsi toujours au moins aussi rapide.
# Instantanés de conversation (copies de l'état en RAM, generateur.py) : un nombre maximal, et un budget en octets
# (part du budget de RAM) ; un instantané ne pèse que la conversation qu'il garde, le générateur garde les plus
# récents qui tiennent. Au moins une conversation de REMPLISSAGE jetons.
# essais : (type du cache KV, nombre maximal d'instantanés, part du budget de RAM pour eux). Le mode rapide essaie
# aussi le réglage econome : il garde ainsi toujours un plan au moins aussi rapide (même quand la machine est à sa
# limite et que les deux budgets se rejoignent).
MODES_PLACEMENT = {
    "rapide": {"essais": (("f16", 4, 0.20), ("q8_0", 4, 0.20), ("f16", 2, 0.10), ("q8_0", 2, 0.10))},
    "econome": {"essais": (("q8_0", 2, 0.10),)},
}

FACTEUR_KV = {"f16": 1.0, "q8_0": 34 / 64}    # octets relatifs à f16 (bloc q8_0 : 32 valeurs en 34 octets)
TEMPS_KV = {"f16": 1.0, "q8_0": 1.0}           # temps de lecture relatif à f16 (à mesurer, lot I2)

# Poids réarrangés par F-ggml (calcul/ggml/graphe.py, Moteur.rearranger) : les formats que ggml entrelace pour les
# noyaux du processeur (repack.cpp, ggml_repack_get_optimal_repack_type), par jeu d'instructions. Ces poids, quand le
# processeur les calcule, sont COPIÉS en RAM (tampon CPU_REPACK) au lieu d'être lus dans le mmap du fichier : même
# mémoire au bout du compte (le mmap rend ses pages), mais une mémoire que le système ne peut plus reprendre sans
# échanger, et la lecture des prompts ≈ 2 fois plus rapide. Matrices seulement : jamais les experts routés
# (mul_mat_id réarrangé n'a qu'un noyau gemv, qui n'arrondit pas comme le chemin d'origine), ni ceux du SSD.
# F-ggml ne garde que les formats dont le produit réarrangé arrondit EXACTEMENT comme le chemin d'origine (vérifié à
# l'exécution, CalculGgml._arrondi_identique) : sur Apple M5, Q4_K et Q6_K ; pas Q4_0, Q8_0, IQ4_NL ni Q5_K. Sur x86,
# seul Q4_K est candidat (non vérifié ici : la vérification à l'exécution tranche).
FORMATS_REARRANGES = {
    "arm64": ("Q4_K", "Q6_K"),          # NEON avec dotprod ou i8mm
    "x86_64": ("Q4_K",),                # AVX2
}

# Réarrangement selon le mode de mémoire (F-ggml, calcul/ggml/calcul.py, _pour_produit ; mesuré le 28/11/2026 sur
# Apple M5, séries alternées avec Ollama num_gpu 0, mesures/vitesse-cpu-*-20261128-*.json) :
#   rapide  « hybride » si la copie tient EN PLUS du fichier projeté : prompt sur la copie, jetons de génération sur
#           le fichier (l'ancien chemin) ; qwen2.5-coder 7B 93,6 / 16,8 jetons/s (lecture / génération), Qwen3.8 9B
#           32,7 / 10,8 ; empreinte 5,0 et 7,5 Go, plus les pages du fichier (RSS 9,4 et 14,2 Go) ;
#   econome « complété » : la copie remplace le fichier (même mémoire que l'ancien mmap d'un modèle dense, qui lit tous
#           ses poids à chaque mot), tous les lots sur la copie ; 7B 93,0 / 11,5, 9B 35,0 / 8,7 : le prompt garde
#           ses ≈ × 2,3, la génération perd 25 à 30 % (le noyau gemm calcule 4 lignes pour un jeton), et reste devant
#           Ollama (11,0 et 6,2). Gardé, borné par le budget econome (graphe.budget_rearrangement) : au-delà, mmap.
REARRANGER = {"rapide": True, "econome": True}

CONTEXTE_DEFAUT = 32768           # jetons, si l'appelant n'en demande pas (borné par le contexte du modèle)
CONTEXTE_MIN = 2048               # on réduit le contexte de moitié en moitié jusque-là pour faire tenir le modèle
REMPLISSAGE = 4096                # jetons de conversation supposés pour estimer la vitesse
UBATCH = 512                      # jetons d'un lot de lecture du prompt (taille des tampons de calcul)
SORTIES = 8                       # jetons d'un lot dont on calcule les logits (le dernier, plus ceux du MTP)

# Modèle de vitesse (§ 4.4)
ETA = 0.75                        # part utile de la bande passante en génération (0,7 à 0,8)
SURCOUT_JETON = 1e-3              # échantillonnage, lancement du graphe réutilisé (lot C2 : < 1 ms)
PASSAGE = 30e-6                   # passage des activations d'une puce à l'autre (PCIe + synchronisation)
ATTENTE_ROUTEUR = 0.2e-3          # par couche, quand les experts sont lus à la demande (routeur → Python → cache)
LATENCE_LOT = 0.1e-3              # par couche, lot de lectures sur le SSD
REUSSITE_LRU = ((0.0, 0.0), (0.062, 0.53), (0.12, 0.69), (0.244, 0.86), (0.488, 0.956), (1.0, 1.0))

# Mémoire fixe
SURCOUT_PROCESSUS = 512 * MIO     # Python, NumPy, ggml, tokeniseur
SURCOUT_PILOTE = 256 * MIO        # côté RAM, quand une carte sert (environnement CUDA ou Vulkan)
TAMPON_MIN = 128 * MIO            # tampon de calcul d'une puce qui calcule des couches
TAMPON_CPU_MIN = 64 * MIO         # tampon de calcul du processeur quand il ne fait presque rien
MARGE_ARENE = 16                  # arène des experts : au moins les 2 zones tampon du prompt (2 × experts d'une
                                  # couche, prêtées au cache hors long prompt) + 16 places (cache_experts.py)

# Valeurs par défaut des estimations (remplacées par le micro-banc)
BANDE_RAM_DEFAUT = 35e9           # DDR4 double canal (§ 4.4)
LIEN_DEFAUT = 25e9                # PCIe 4.0 x16, octets utiles par seconde (§ 5)
DEBITS_DISQUE = {"nvme": 3.5e9, "sata": 0.5e9, "hdd": 0.15e9, "inconnu": 1.0e9}
DEBIT_MIN_SSD = 1.5e9             # en dessous, pas de lecture d'experts à la volée
PRIORITE_PILOTES = {"vulkan": 0, "cuda": 1, "hip": 2, "sycl": 3, "metal": 4, "opencl": 5}

# Bande passante de la mémoire des cartes courantes (Go/s, fiches des constructeurs) : la plus précise d'abord
BANDES_CARTES = (
    ("rtx 5090", 1792), ("rtx 5080", 960), ("rtx 5070 ti", 896), ("rtx 5070", 672), ("rtx 5060 ti", 448),
    ("rtx 5060", 448), ("rtx 4090", 1008), ("rtx 4080", 717), ("rtx 4070 ti super", 672), ("rtx 4070 ti", 504),
    ("rtx 4070", 504), ("rtx 4060 ti", 288), ("rtx 4060", 272), ("rtx 3090 ti", 1008), ("rtx 3090", 936),
    ("rtx 3080 ti", 912), ("rtx 3080", 760), ("rtx 3070 ti", 608), ("rtx 3070", 448), ("rtx 3060 ti", 448),
    ("rtx 3060", 360), ("rtx 3050", 224), ("rtx 2080 ti", 616), ("rtx 2080", 448), ("rtx 2070", 448),
    ("rtx 2060", 336), ("gtx 1660", 192), ("gtx 1650", 128), ("gtx 1080 ti", 484), ("gtx 1080", 320),
    ("gtx 1070", 256), ("gtx 1060", 192), ("rx 9070", 640), ("rx 9060 xt", 322), ("rx 7900 xtx", 960),
    ("rx 7900 xt", 800), ("rx 7800 xt", 624), ("rx 7700 xt", 432), ("rx 7600", 288), ("rx 6900", 512),
    ("rx 6800", 512), ("rx 6700", 384), ("rx 6600", 224), ("arc b580", 456), ("arc b570", 380), ("arc a770", 560),
    ("arc a750", 512), ("arc a580", 512), ("arc a380", 186),
)
# Puces Apple (Go/s) : pour F-ggml-metal et les tests sur ce Mac
BANDES_APPLE = (
    ("m1 ultra", 800), ("m1 max", 400), ("m1 pro", 200), ("m1", 68), ("m2 ultra", 800), ("m2 max", 400),
    ("m2 pro", 200), ("m2", 100), ("m3 ultra", 819), ("m3 max", 400), ("m3 pro", 150), ("m3", 100), ("m4 max", 546),
    ("m4 pro", 273), ("m4", 120), ("m5", 153),
)


class PlacementImpossible(ValueError):
    """Le modèle ne peut pas tourner sur cette machine ; le message dit pourquoi, en français, pour l'utilisateur."""


# ---------------------------------------------------------------------------------------------------------------------
# Machine


@dataclass(frozen=True)
class Puce:
    """Une puce de calcul. type : « processeur », « carte » (carte graphique séparée) ou « integree » (puce graphique
    intégrée, qui partage la RAM). pilote : le backend ggml qui la fait calculer (cpu, vulkan, cuda, hip, sycl, metal) ;
    une même carte NVIDIA apparaît deux fois (cuda et vulkan). Mémoires en octets, bande passante en octets/s
    (estimée, ou mesurée par le micro-banc : mesuree=True). budget_dxgi : Windows, budget de la carte (octets) ;
    lien : octets/s utiles entre la RAM et la carte (PCIe) ; identifiant : bus PCI ou nom du périphérique ggml."""
    type: str
    nom: str
    memoire_totale: int
    memoire_libre: int
    bande_passante: float
    pilote: str
    version_pilote: str = ""
    budget_dxgi: int | None = None
    lien: float | None = None
    identifiant: str = ""
    mesuree: bool = False
    lots: tuple[float, ...] | None = None    # micro-banc : temps d'un produit de 1, 2, … lignes, relatif à une ligne

    def __post_init__(self):
        if self.type not in TYPES_PUCE:
            raise ValueError(f"type de puce « {self.type} » inconnu ({', '.join(TYPES_PUCE)})")


@dataclass(frozen=True)
class Disque:
    """Le disque qui porte le modèle : type (nvme, sata, hdd, inconnu) et débit en lecture (octets/s ; 0 : estimé
    d'après le type, DEBITS_DISQUE)."""
    type: str = "inconnu"
    debit: float = 0.0
    nom: str = ""
    mesure: bool = False

    def __post_init__(self):
        if self.type not in TYPES_DISQUE:
            raise ValueError(f"type de disque « {self.type} » inconnu ({', '.join(TYPES_DISQUE)})")

    @property
    def debit_utile(self) -> float:
        return self.debit or DEBITS_DISQUE[self.type]


@dataclass(frozen=True)
class Machine:
    """puces : le processeur et les puces graphiques ; RAM en octets ; systeme : linux, windows ou darwin.
    ram_libre : mémoire libre (pour information). ram_disponible : ce que le système peut donner tout de suite, libre
    compris, en reprenant les caches de fichiers et les pages inactives (Linux : MemAvailable ; macOS :
    kern.memorystatus_level ; Windows : AvailPhys) ; None : ram_libre. Les budgets partent de la mémoire disponible."""
    puces: tuple[Puce, ...]
    ram_totale: int
    ram_libre: int
    disque: Disque = field(default_factory=Disque)
    systeme: str = "linux"
    ram_disponible: int | None = None

    @property
    def disponible(self) -> int:
        return self.ram_libre if self.ram_disponible is None else self.ram_disponible

    @property
    def processeur(self) -> Puce:
        for p in self.puces:
            if p.type == "processeur":
                return p
        return Puce("processeur", "processeur", self.ram_totale, self.disponible, BANDE_RAM_DEFAUT, "cpu")

    @property
    def cartes(self) -> tuple[Puce, ...]:
        return tuple(p for p in self.puces if p.type != "processeur")

    def decrire(self) -> str:
        lignes = [f"Système : {self.systeme} ; RAM : {_gio(self.ram_totale)} ({_gio(self.ram_libre)} libres, "
                  f"{_gio(self.disponible)} disponibles) ; "
                  f"disque : {self.disque.type} (≈ {_debit(self.disque.debit_utile)})"]
        for p in self.puces:
            lignes.append(f"  {p.type} {p.nom} [{p.pilote}] : {_gio(p.memoire_totale)} ({_gio(p.memoire_libre)} "
                          "disponibles), "
                          f"≈ {_debit(p.bande_passante)}{' mesurés' if p.mesuree else ''}")
        return "\n".join(lignes)


def budget_carte(puce: Puce | None, systeme: str = "linux") -> int:
    """Octets que le plan peut mettre sur cette puce graphique : 90 % de sa mémoire, sa mémoire libre au plus, et sous
    Windows le budget DXGI (85 % de la carte s'il est inconnu)."""
    if puce is None or puce.type == "processeur":
        return 0
    b = min(int(PART_CARTE * puce.memoire_totale), puce.memoire_libre)
    if systeme == "windows" and puce.type == "carte":
        b = min(b, puce.budget_dxgi if puce.budget_dxgi is not None else int(PART_WDDM * puce.memoire_totale))
    return max(0, b)


def _part_rapide(machine: Machine) -> float:
    return PARTS_RAM_RAPIDE.get(machine.systeme, PART_RAM_RAPIDE)


def machine_liberee(machine: Machine) -> Machine | None:
    """La même machine si les autres applications rendaient leur mémoire : 85 % de la RAM disponibles (la puce intégrée
    suit, la mémoire des cartes séparées ne change pas). None : il n'y a rien de plus à libérer."""
    hyp = int(_part_rapide(machine) * machine.ram_totale)
    if machine.disponible >= hyp:
        return None
    puces = []
    for p in machine.puces:
        if p.type == "processeur":
            p = replace(p, memoire_libre=max(p.memoire_libre, hyp))
        elif p.type == "integree":
            p = replace(p, memoire_libre=max(p.memoire_libre, min(p.memoire_totale, hyp)))
        puces.append(p)
    return replace(machine, puces=tuple(puces), ram_disponible=hyp)


def budget_ram(machine: Machine, memoire: str) -> int:
    """Octets de RAM que le plan peut prendre dans ce mode (voir l'en-tête : modes de mémoire), d'après la mémoire
    disponible."""
    if memoire not in MODES:
        raise ValueError(f"réglage de mémoire « {memoire} » inconnu (rapide ou econome)")
    reserve = max(RESERVE_SYSTEME, int(PART_RESERVE * machine.ram_totale))
    rapide = max(0, min(machine.disponible - reserve, int(_part_rapide(machine) * machine.ram_totale)))
    if memoire == "rapide":
        return rapide
    return min(rapide, CIBLE_ECONOME, int(PART_RAM_ECONOME * machine.ram_totale))


# ---------------------------------------------------------------------------------------------------------------------
# Résumé du modèle


@dataclass(frozen=True)
class ResumeModele:
    """Ce que le planificateur sait d'un modèle (octets). Partie dense = octets_dense (couches, hors experts routés :
    attention, FFN dense, experts partagés, routeur, normes) + octets_sortie (tête de vocabulaire et tenseurs hors
    couches ; avec des plongements liés, la table des mots elle-même). octets_plongements : table des mots, lue ligne
    par ligne, gardée en RAM (comme llama.cpp). octets_tables : très grandes tables lues ligne par ligne (PLE de
    Flash-Next, 28,8 Go), laissées sur le disque (mmap). kv_par_jeton : cache KV f16 des couches à attention complète ;
    kv_fenetre_par_jeton : celui des couches à fenêtre glissante, borné par `fenetre` jetons. etat_fixe : états
    récurrents (GDN), f32. facteur_lecture : couches relues à chaque jeton (boucles d'inkling2_loop)."""
    nom: str
    nb_couches: int
    octets_dense: int
    octets_experts: int = 0
    kv_par_jeton: int = 0
    nb_experts: int = 0
    experts_actifs: int = 0
    octets_sortie: int = 0
    octets_plongements: int = 0
    octets_tables: int = 0
    octets_mtp: int = 0
    kv_fenetre_par_jeton: int = 0
    fenetre: int = 0
    etat_fixe: int = 0
    contexte_max: int = 0
    plongement: int = 0
    vocab: int = 0
    facteur_lecture: float = 1.0
    architecture: str = ""
    plongements_lies: bool = False     # la table des mots sert aussi de tête de sortie (comptée dans octets_sortie)
    # matrices (2 axes) d'un format que F-ggml réarrange sur ce processeur (FORMATS_REARRANGES) : partie dense et
    # sortie (la table des mots seulement si elle est liée à la sortie) ; jamais les experts routés (mul_mat_id)
    octets_rearrangeables: int = 0

    def __post_init__(self):
        if self.nb_couches <= 0:
            raise ValueError(f"{self.nom} : nombre de couches invalide ({self.nb_couches})")

    @property
    def moe(self) -> bool:
        return self.nb_experts > 0 and self.experts_actifs > 0 and self.octets_experts > 0

    @property
    def octets_poids(self) -> int:
        """Poids calculés : partie dense et experts (sans les tables lues ligne par ligne)."""
        return self.octets_dense + self.octets_experts + self.octets_sortie

    @property
    def octets_fichier(self) -> int:
        lies = self.octets_plongements if self.plongements_lies else 0
        return self.octets_poids + self.octets_plongements - lies + self.octets_tables + self.octets_mtp

    @property
    def taille_expert(self) -> int:
        """Octets d'un expert d'une couche ([gate | up | down]), en moyenne."""
        if not self.moe:
            return 0
        return max(1, self.octets_experts // (self.nb_couches * self.nb_experts))

    @property
    def part_active(self) -> float:
        return self.experts_actifs / self.nb_experts if self.moe else 0.0

    @property
    def octets_lus_par_jeton(self) -> int:
        """Poids lus à chaque jeton, sans le cache KV : partie dense, et les experts actifs seulement."""
        return int((self.octets_dense + self.octets_sortie + self.octets_experts * self.part_active)
                   * self.facteur_lecture)

    def octets_kv(self, contexte: int, type_kv: str = "f16") -> int:
        """Cache KV pour `contexte` jetons, au type demandé."""
        fen = min(contexte, self.fenetre) if self.fenetre else contexte
        return int((self.kv_par_jeton * contexte + self.kv_fenetre_par_jeton * fen) * FACTEUR_KV[type_kv])


def formats_rearranges(machine: str | None = None) -> tuple[str, ...]:
    """Formats que F-ggml réarrange sur ce processeur (platform.machine() : arm64, aarch64, x86_64, AMD64…)."""
    m = (machine or platform.machine()).lower()
    if m in ("arm64", "aarch64"):
        return FORMATS_REARRANGES["arm64"]
    if m in ("x86_64", "amd64", "x64"):
        return FORMATS_REARRANGES["x86_64"]
    return ()


def _par_couche(v, l: int, defaut):
    if isinstance(v, (list, tuple)):
        return v[l] if l < len(v) else defaut
    return defaut if v is None else v


def resumer(source, nom: str | None = None) -> ResumeModele:
    """Résumé d'un modèle d'après son en-tête GGUF (un objet gguf.Gguf, ou un chemin, ouvert en lecture légère)."""
    from .gguf import Gguf, ouvrir

    g, a_fermer = (source, False) if isinstance(source, Gguf) else (ouvrir(source, leger=True), True)
    try:
        m = g.meta
        arch = str(m.get("general.architecture", ""))

        def cle(suffixe, defaut=None):
            v = m.get(f"{arch}.{suffixe}")
            return defaut if v is None else v

        L = int(cle("block_count", 0)) - int(cle("nextn_predict_layers", 0) or 0)
        if L <= 0:
            raise ValueError(f"{nom or arch} : en-tête sans {arch}.block_count")
        dense = experts = sortie = plongements = tables = mtp = 0
        rea = 0                                              # octets que F-ggml réarrangerait (FORMATS_REARRANGES)
        formats_rea = formats_rearranges()
        lie = "output.weight" not in g.tenseurs              # plongements liés : la table des mots sert aussi de sortie
        for nom_t, t in g.tenseurs.items():
            produit = t.nom_type in formats_rea and len(t.dims) == 2
            mo = re.match(r"blk\.(\d+)\.", nom_t)
            if mo:
                if int(mo.group(1)) >= L:
                    mtp += t.nb_octets                       # couches MTP (nextn) : hors passe avant
                elif "_exps" in nom_t:
                    experts += t.nb_octets                   # ffn_{gate,up,down,gate_up}_exps (et leurs .scale)
                else:
                    dense += t.nb_octets
                    rea += t.nb_octets if produit and "embd" not in nom_t else 0
            elif nom_t == "token_embd.weight":
                plongements += t.nb_octets
                if lie:
                    sortie += t.nb_octets
                    rea += t.nb_octets if produit else 0     # tête de sortie liée : réarrangée pour son produit
            elif nom_t.endswith("embd.weight") or nom_t == "token_types.weight":
                if t.nb_octets > GIO:
                    tables += t.nb_octets                    # per_layer_token_embd de Flash-Next : 28,8 Go en mmap
                else:
                    plongements += t.nb_octets
            else:
                sortie += t.nb_octets                        # output.weight, output_norm, rope_freqs, output_hc_*…
                rea += t.nb_octets if produit else 0

        H = cle("attention.head_count", 0)
        Hkv = cle("attention.head_count_kv", H)
        E = int(cle("embedding_length", 0) or 0)
        h0 = int(_par_couche(H, 0, 1) or 1)
        dk = int(cle("attention.key_length", E // h0 if h0 else 0) or 0)
        dv = int(cle("attention.value_length", dk) or 0)
        dk_f = int(cle("attention.key_length_swa", dk) or 0)
        dv_f = int(cle("attention.value_length_swa", dv) or 0)
        motif = cle("attention.sliding_window_pattern")      # True : couche à fenêtre glissante (gemma4, inkling2)
        fenetre = int(cle("attention.sliding_window", 0) or 0)
        recurrentes = cle("attention.recurrent_layers")      # True : couche récurrente (CYBER-FROST)
        intervalle = int(cle("full_attention_interval", 0) or 0)   # qwen35, qwen4exp : attention toutes les 4 couches
        inner, etat_n = int(cle("ssm.inner_size", 0) or 0), int(cle("ssm.state_size", 0) or 0)
        groupes, noyau = int(cle("ssm.group_count", 0) or 0), int(cle("ssm.conv_kernel", 0) or 0)
        etat_couche = inner * etat_n * 4 + max(0, noyau - 1) * (inner + 2 * groupes * etat_n) * 4
        tours = int(cle("loop.count", 1) or 1)
        debut, fin = cle("loop.start"), cle("loop.end")
        kv_plein = kv_fen = etat = relues = 0
        for l in range(L):
            rep = tours if (debut is not None and fin is not None and int(debut) <= l < int(fin)) else 1
            relues += rep
            if isinstance(recurrentes, list) and l < len(recurrentes):
                rec = bool(recurrentes[l])
            else:
                rec = intervalle > 0 and (l + 1) % intervalle != 0
            if rec:
                etat += etat_couche * rep
                continue
            hkv = int(_par_couche(Hkv, l, h0) or 0)
            if fenetre and isinstance(motif, list) and l < len(motif) and motif[l]:
                kv_fen += rep * hkv * (dk_f + dv_f) * 2
            else:
                kv_plein += rep * hkv * (dk + dv) * 2

        nb_e = int(cle("expert_count", 0) or 0) if experts else 0
        k = int(cle("expert_used_count", 0) or 0) if experts else 0
        jetons = m.get("tokenizer.ggml.tokens")
        vocab = len(jetons) if jetons is not None else int(cle("vocab_size", 0) or 0)
        if not vocab and "token_embd.weight" in g.tenseurs:
            vocab = int(g.tenseurs["token_embd.weight"].dims[-1])
        return ResumeModele(
            nom=nom or str(m.get("general.name") or (Path(g.fichiers[0]).stem if g.fichiers else arch)),
            nb_couches=L, octets_dense=dense, octets_experts=experts, kv_par_jeton=kv_plein, nb_experts=nb_e,
            experts_actifs=k, octets_sortie=sortie, octets_plongements=plongements, octets_tables=tables,
            octets_mtp=mtp, kv_fenetre_par_jeton=kv_fen if fenetre else 0, fenetre=fenetre if kv_fen else 0,
            etat_fixe=etat, contexte_max=int(cle("context_length", 0) or 0), plongement=E, vocab=vocab,
            facteur_lecture=relues / L, architecture=arch, plongements_lies=lie and plongements > 0,
            octets_rearrangeables=rea)
    finally:
        if a_fermer:
            g.fermer()


# ---------------------------------------------------------------------------------------------------------------------
# Plan


@dataclass(frozen=True)
class Arene:
    """Un bloc de mémoire du plan. role : programme, plongements, poids, experts, zones, kv, calcul, instantanes.
    ou : « carte », « hote_epingle » ou « cpu » (calcul/interface.py, EMPLACEMENTS). places : experts qu'elle tient."""
    role: str
    ou: str
    octets: int
    puce: str = ""
    places: int = 0


@dataclass(frozen=True)
class RepartitionExperts:
    """Où vivent les experts d'un MoE, et qui sert chaque jeton (parts des experts actifs d'un jeton)."""
    taille_place: int
    places_carte: int
    places_ram: int
    octets_carte: int
    octets_ram: int
    octets_ssd: int
    reussite_carte: float          # part servie par la carte
    reussite_ram: float            # part servie par la RAM (en plus de la carte)
    calcul_ram: str                # experts en RAM : « processeur » (calculés sur place) ou « copie_carte »
    carte_fixe: bool               # experts de la carte : ensemble fixe (profil d'usage) plutôt qu'un LRU
    octets_ssd_par_jeton: int

    @property
    def reussite(self) -> float:
        return self.reussite_carte + self.reussite_ram


@dataclass
class Plan:
    repartition: str
    memoire: str
    modele: str
    backend: str                   # valeur de LUMEN_CALCUL pour F-ggml : ggml-cpu, ggml-vulkan, ggml-cuda…
    carte: str | None              # nom de la puce graphique utilisée
    type_carte: str | None         # « carte » ou « integree »
    couches_carte: int
    nb_couches: int
    sortie_carte: bool
    type_kv: str
    contexte: int
    contexte_demande: int
    instantanes: int
    arenes: list[Arene]
    experts: RepartitionExperts | None
    octets_carte: int              # sur la puce graphique (puce intégrée : comptés aussi dans octets_ram)
    octets_ram: int                # RAM de l'ordinateur, tout compris
    budget_carte: int
    budget_ram: int
    octets_disque_par_jeton: int
    jetons_s: float                # estimation (§ 4.4)
    goulot: str                    # carte, processeur, disque, lien
    temps: dict = field(default_factory=dict)
    ubatch: int = UBATCH
    explication: str = ""
    avertissements: list[str] = field(default_factory=list)
    ram_manquante: int = 0         # octets à libérer pour que le plan tienne dans la mémoire disponible à l'instant
    rearrangement: bool = False    # F-ggml réarrange les poids que le processeur calcule (copie en RAM, pas le mmap)
    octets_rearranges: int = 0     # la copie réarrangée
    mode_rearrangement: str = ""   # « hybride » (copie EN PLUS du mmap : arène « rearranges ») ou « complete » (à la
                                   # place du mmap, comptée dans les poids)
    mtp: str = ""                  # tête MTP (planifier_carte) : « carte », « processeur », « non » ; « » : non planifiée

    @property
    def octets_disque_long_prompt(self) -> int:
        """Un long prompt touche presque tous les experts de chaque couche : ceux qui ne sont ni sur la carte ni en RAM
        sont relus sur le disque (une fois par couche et par prompt)."""
        return self.experts.octets_ssd if self.experts is not None else 0

    def octets(self, role: str | None = None, ou: str | None = None) -> int:
        return sum(a.octets for a in self.arenes if (role is None or a.role == role) and (ou is None or a.ou == ou))

    def vers_dict(self) -> dict:
        """Le plan en JSON : champ « lumen_plan » de /props et de /lumen/api/ps."""
        d = {
            "repartition": self.repartition, "memoire": self.memoire, "modele": self.modele, "backend": self.backend,
            "carte": self.carte, "type_carte": self.type_carte, "couches_carte": self.couches_carte,
            "couches": self.nb_couches, "sortie_carte": self.sortie_carte, "type_kv": self.type_kv,
            "contexte": self.contexte, "contexte_demande": self.contexte_demande, "instantanes": self.instantanes,
            "ubatch": self.ubatch, "octets_carte": self.octets_carte, "octets_ram": self.octets_ram,
            "budget_carte": self.budget_carte, "budget_ram": self.budget_ram,
            "octets_disque_par_jeton": self.octets_disque_par_jeton,
            "octets_disque_long_prompt": self.octets_disque_long_prompt, "jetons_s_estimes": round(self.jetons_s, 1),
            "goulot": self.goulot, "arenes": [asdict(a) for a in self.arenes],
            "experts": None, "explication": self.explication, "avertissements": list(self.avertissements),
            "ram_manquante": self.ram_manquante, "rearrangement": self.rearrangement,
            "octets_rearranges": self.octets_rearranges, "mode_rearrangement": self.mode_rearrangement,
            "mtp": self.mtp,
        }
        if self.experts is not None:
            d["experts"] = {**asdict(self.experts), "reussite": round(self.experts.reussite, 4)}
        return d

    def vers_ps(self, nom: str | None = None, expire: str | None = None) -> dict:
        """Une entrée de /lumen/api/ps, à la forme de /api/ps d'Ollama : size = mémoire occupée en tout, size_vram = sur
        la carte (Ollama compte aussi la puce intégrée), context_length ; le plan complet sous « lumen_plan »."""
        total = self.octets_ram + (self.octets_carte if self.type_carte == "carte" else 0)
        return {"name": nom or self.modele, "model": nom or self.modele, "size": total, "size_vram": self.octets_carte,
                "context_length": self.contexte, "expires_at": expire, "lumen_plan": self.vers_dict()}


def reussite_lru(f: float) -> float:
    """Part des experts d'un jeton trouvés dans un cache LRU qui tient la part `f` de tous les experts."""
    f = min(1.0, max(0.0, f))
    for (x0, y0), (x1, y1) in zip(REUSSITE_LRU, REUSSITE_LRU[1:]):
        if f <= x1:
            return y0 + (y1 - y0) * (f - x0) / (x1 - x0)
    return 1.0


def reussite_fixe(f: float) -> float:
    """Même chose pour un ensemble fixe d'experts (les plus utilisés du profil) : deux fois plus de défauts qu'un LRU,
    jamais moins bien qu'un tirage au hasard."""
    f = min(1.0, max(0.0, f))
    return max(f, 1.0 - 2.0 * (1.0 - reussite_lru(f)))


def _tampon(r: ResumeModele) -> int:
    """Tampon de calcul d'une puce qui calcule des couches : activations d'un lot de UBATCH jetons, et les logits des
    SORTIES jetons dont le générateur a besoin (pas ceux de tout le lot)."""
    return max(TAMPON_MIN, UBATCH * r.plongement * 48 + SORTIES * r.vocab * 4)


class _Essai:
    """Construit les plans possibles pour un contexte, un type de cache KV, un nombre d'instantanés et un budget de
    RAM donnés. Chaque méthode rend un Plan (sans explication) ou None si la répartition ne tient pas."""

    def __init__(self, r: ResumeModele, m: Machine, memoire: str, contexte: int, demande: int, type_kv: str,
                 instantanes: int, b_ram: int, carte: Puce | None, b_carte: int, ignorer_disque: bool = False,
                 b_max: int | None = None, part_instantanes: float = 0.10):
        self.r, self.m, self.memoire, self.contexte, self.demande = r, m, memoire, contexte, demande
        self.type_kv, self.n_inst, self.b_ram, self.carte, self.b_carte = type_kv, instantanes, b_ram, carte, b_carte
        self.ignorer_disque = ignorer_disque
        self.b_max = b_ram if b_max is None else b_max   # budget le plus grand essayé (econome : celui du mode rapide)
        self.disque_lent = False                 # il aurait fallu lire des experts sur un disque trop lent
        L = r.nb_couches
        self.L = L
        self.kv = r.octets_kv(contexte, type_kv)
        self.kv_couche = self.kv / L
        self.dense_couche = r.octets_dense / L
        self.exp_couche = r.octets_experts / L
        f = r.facteur_lecture
        self.lu_couche = (self.dense_couche + self.exp_couche * r.part_active) * f
        self.lu_sortie = r.octets_sortie
        self.lu_kv = r.octets_kv(min(contexte, REMPLISSAGE), "f16") * TEMPS_KV[type_kv]
        self.tampon = _tampon(r)
        self.unite_inst = self.kv + r.etat_fixe                                     # un instantané plein
        self.min_inst = r.octets_kv(min(contexte, REMPLISSAGE), type_kv) + r.etat_fixe
        self.part_inst = part_instantanes
        cpu = m.processeur
        self.nom_cpu = cpu.nom
        self.bw_cpu = ETA * cpu.bande_passante
        if carte is not None:
            self.bw_c = ETA * carte.bande_passante
            self.lien = carte.lien or (cpu.bande_passante if carte.type == "integree" else LIEN_DEFAUT)
        self.debit = m.disque.debit_utile

    # -- briques communes

    def _base(self, carte_utilisee: bool, tampon_cpu: int, sortie_cpu: bool = False) -> list[Arene]:
        pilote = SURCOUT_PILOTE if carte_utilisee else 0
        # Plongements liés et sortie sur le processeur : la même table sert aux deux, déjà comptée dans les poids
        plongements = 0 if (self.r.plongements_lies and sortie_cpu) else self.r.octets_plongements
        return [Arene("programme", "cpu", SURCOUT_PROCESSUS + pilote, self.nom_cpu),
                Arene("plongements", "cpu", plongements, self.nom_cpu),
                Arene("calcul", "cpu", tampon_cpu, self.nom_cpu)]

    def _ram(self, arenes: Iterable[Arene]) -> int:
        integree = self.carte is not None and self.carte.type == "integree"
        return sum(a.octets for a in arenes if a.ou != "carte" or integree)

    def _instantanes(self, arenes: list[Arene], reserve: int = 0) -> tuple[int, int]:
        """Instantanés de conversation : (nombre maximal, budget en octets), pris dans ce qui reste du budget de RAM, à
        hauteur de la part du mode ; (0, 0) si une conversation de REMPLISSAGE jetons n'y tient pas."""
        if self.unite_inst <= 0:
            return self.n_inst, 0
        reste = min(self.b_ram - self._ram(arenes) - reserve, int(self.part_inst * self.b_ram))
        octets = max(0, min(self.n_inst * self.unite_inst, reste))
        if octets < self.min_inst:
            return 0, 0
        return self.n_inst, int(octets)

    def _plan(self, repartition: str, arenes: list[Arene], temps: dict, couches_carte: int, sortie_carte: bool,
              experts: RepartitionExperts | None = None, n_inst: int | None = None, octets_inst: int | None = None,
              disque_par_jeton: int = 0, rearranges: int = 0) -> Plan | None:
        if n_inst is None:
            n_inst, octets_inst = self._instantanes(arenes)
        if n_inst == 0 and self.unite_inst > 0 and self.b_ram < self.b_max:
            return None                                          # un budget plus grand garderait une conversation
        if octets_inst:
            arenes = arenes + [Arene("instantanes", "cpu", octets_inst, self.nom_cpu)]
        # Poids réarrangés (F-ggml) : en mode rapide, « hybride » si la copie tient EN PLUS des pages du fichier (les
        # jetons de génération lisent encore le fichier, à l'ancienne vitesse) ; sinon « complété » : la copie
        # remplace le fichier, et la génération y perd ≈ 25 à 35 % (calcul/ggml/calcul.py, _pour_produit)
        rearranges = int(rearranges) if REARRANGER[self.memoire] else 0
        mode_rea = "complete" if rearranges else ""
        if rearranges and self.memoire == "rapide" and self._ram(arenes) + rearranges <= self.b_ram:
            arenes = arenes + [Arene("rearranges", "cpu", rearranges, self.nom_cpu)]
            mode_rea = "hybride"
        octets_carte = sum(a.octets for a in arenes if a.ou == "carte")
        octets_ram = self._ram(arenes)
        if octets_carte > self.b_carte or octets_ram > self.b_ram:
            return None
        t = sum(temps.values())
        goulot = max((k for k in temps if k != "fixe"), key=lambda k: temps[k], default="processeur")
        carte = self.carte if octets_carte else None
        backend = f"ggml-{carte.pilote}" if carte is not None else "ggml-cpu"
        return Plan(repartition=repartition, memoire=self.memoire, modele=self.r.nom, backend=backend,
                    carte=carte.nom if carte else None, type_carte=carte.type if carte else None,
                    couches_carte=couches_carte, nb_couches=self.L, sortie_carte=sortie_carte, type_kv=self.type_kv,
                    contexte=self.contexte, contexte_demande=self.demande, instantanes=n_inst, arenes=arenes,
                    experts=experts, octets_carte=octets_carte, octets_ram=octets_ram, budget_carte=self.b_carte,
                    budget_ram=self.b_ram, octets_disque_par_jeton=int(disque_par_jeton), jetons_s=1.0 / t,
                    goulot=goulot, temps={k: round(v * 1000, 3) for k, v in temps.items()},
                    rearrangement=rearranges > 0, octets_rearranges=rearranges, mode_rearrangement=mode_rea)

    # -- les répartitions

    def tout_carte(self) -> Plan | None:
        c = self.carte
        if c is None:
            return None
        r = self.r
        arenes = self._base(True, TAMPON_CPU_MIN) + [
            Arene("poids", "carte", r.octets_dense + r.octets_sortie, c.nom),
            Arene("kv", "carte", self.kv, c.nom), Arene("calcul", "carte", self.tampon, c.nom)]
        if r.moe:
            arenes.append(Arene("experts", "carte", r.octets_experts, c.nom, r.nb_experts * self.L))
        lus = self.L * self.lu_couche + self.lu_sortie + self.lu_kv
        return self._plan("carte", arenes, {"carte": lus / self.bw_c, "fixe": SURCOUT_JETON}, self.L, True)

    def couches(self) -> Plan | None:
        c = self.carte
        if c is None:
            return None
        r, L = self.r, self.L
        par_couche = self.dense_couche + self.exp_couche + self.kv_couche
        meilleur = None
        for sortie_carte in (True, False):
            libre = self.b_carte - self.tampon - (r.octets_sortie if sortie_carte else 0)
            n = min(L, int(libre // par_couche)) if libre > 0 else 0
            if n < 1 or (n == L and sortie_carte):
                continue                                         # rien sur la carte, ou tout : voir tout_carte
            sur_cpu = L - n
            arenes = self._base(True, self.tampon, sortie_cpu=not sortie_carte) + [
                Arene("poids", "carte", int(n * (self.dense_couche + self.exp_couche))
                      + (r.octets_sortie if sortie_carte else 0), c.nom),
                Arene("kv", "carte", int(n * self.kv_couche), c.nom),
                Arene("calcul", "carte", self.tampon, c.nom),
                Arene("poids", "cpu", int(sur_cpu * (self.dense_couche + self.exp_couche))
                      + (0 if sortie_carte else r.octets_sortie), self.nom_cpu),
                Arene("kv", "cpu", int(sur_cpu * self.kv_couche), self.nom_cpu)]
            lu_kv_couche = self.lu_kv / L
            lus_carte = n * (self.lu_couche + lu_kv_couche) + (self.lu_sortie if sortie_carte else 0)
            lus_cpu = sur_cpu * (self.lu_couche + lu_kv_couche) + (0 if sortie_carte else self.lu_sortie)
            passages = 2 if 0 < n < L else 1
            temps = {"carte": lus_carte / self.bw_c, "processeur": lus_cpu / self.bw_cpu,
                     "fixe": SURCOUT_JETON + passages * PASSAGE}
            rea = r.octets_rearrangeables * sur_cpu / L
            plan = self._plan("couches", arenes, temps, n, sortie_carte, rearranges=rea)
            if plan is not None and (meilleur is None or plan.jetons_s > meilleur.jetons_s):
                meilleur = plan
        return meilleur

    def experts(self) -> Plan | None:
        """MoE : partie dense sur la carte (si elle y tient), experts répartis entre la carte, la RAM et le SSD."""
        r, L = self.r, self.L
        if not r.moe:
            return None
        c = self.carte
        taille = r.taille_expert
        tous = r.nb_experts * L
        dense_carte = r.octets_dense + r.octets_sortie + self.kv + self.tampon
        if c is not None and c.type == "integree" and dense_carte <= self.b_carte:
            return self._experts_unifies(c, taille, tous)
        if c is not None and c.type == "carte" and dense_carte <= self.b_carte:
            places_c = min(tous, int((self.b_carte - dense_carte) // taille))
            if places_c >= tous:
                return None                                      # tout tient sur la carte : voir tout_carte
            arenes = self._base(True, max(TAMPON_CPU_MIN, self.tampon // 4)) + [
                Arene("poids", "carte", r.octets_dense + r.octets_sortie, c.nom),
                Arene("kv", "carte", self.kv, c.nom), Arene("calcul", "carte", self.tampon, c.nom)]
            if places_c:
                arenes.append(Arene("experts", "carte", places_c * taille, c.nom, places_c))
            sur_carte = True
        else:
            c, places_c, sur_carte = None, 0, False
            arenes = self._base(False, self.tampon, sortie_cpu=True) + [
                Arene("poids", "cpu", r.octets_dense + r.octets_sortie, self.nom_cpu),
                Arene("kv", "cpu", self.kv, self.nom_cpu)]
        places_restantes = tous - places_c
        octets_c = places_c * taille
        # Experts en RAM : calculés sur place par le processeur, ou copiés vers la carte si le PCIe et la carte vont
        # plus vite que la mémoire du processeur (§ 5, point 4) ; une copie demande de la RAM épinglée.
        copie = sur_carte and (1 / self.lien + 1 / self.bw_c) < 1 / self.bw_cpu

        # Tous les experts restants en RAM ? Sinon, lecture sur le SSD (arène + zones tampon du prompt).
        n_inst, octets_inst = self._instantanes(arenes)
        libre = self.b_ram - self._ram(arenes) - octets_inst
        if libre >= places_restantes * taille:
            if not sur_carte:
                return None                                      # sans carte : c'est la répartition processeur
            places_r, ssd = places_restantes, False
        else:
            if self.m.disque.type in ("sata", "hdd") or self.debit < DEBIT_MIN_SSD:
                self.disque_lent = True
                if not self.ignorer_disque:
                    return None
            places_min = 2 * r.nb_experts + MARGE_ARENE
            places_r = int(libre // taille)
            if places_r < places_min:
                return None
            ssd = True
        ou_r = "hote_epingle" if (sur_carte and (ssd or copie)) else "cpu"
        if ssd:
            zones = min(places_r, 2 * r.nb_experts)
            arenes.append(Arene("experts", ou_r, (places_r - zones) * taille, self.nom_cpu, places_r - zones))
            arenes.append(Arene("zones", ou_r, zones * taille, self.nom_cpu, zones))
        else:
            arenes.append(Arene("experts", ou_r, places_r * taille, self.nom_cpu, places_r))

        f_c, f_cr = places_c / tous, (places_c + places_r) / tous
        h_c = reussite_fixe(f_c) if sur_carte else 0.0
        h_cr = 1.0 if not ssd else max(h_c, reussite_lru(f_cr))
        actifs = L * self.exp_couche * r.part_active * r.facteur_lecture      # octets d'experts d'un jeton
        lus_ram, lus_ssd = actifs * (h_cr - h_c), actifs * (1.0 - h_cr)
        dense_lus = L * self.dense_couche * r.facteur_lecture + self.lu_sortie + self.lu_kv
        temps = {"fixe": SURCOUT_JETON}
        calcul_ram = "processeur"
        if sur_carte:
            temps["carte"] = (dense_lus + actifs * h_c) / self.bw_c
            if copie:
                calcul_ram, temps["lien"] = "copie_carte", lus_ram / self.lien + lus_ram / self.bw_c
            else:
                temps["processeur"] = lus_ram / self.bw_cpu
            temps["fixe"] += 2 * L * PASSAGE
        else:
            temps["processeur"] = (dense_lus + lus_ram) / self.bw_cpu
        if ssd:
            temps["disque"] = lus_ssd / self.debit
            temps["processeur"] = temps.get("processeur", 0.0) + lus_ssd / self.bw_cpu
            temps["fixe"] += L * (ATTENTE_ROUTEUR + LATENCE_LOT)
        rep = RepartitionExperts(
            taille_place=taille, places_carte=places_c, places_ram=places_r, octets_carte=octets_c,
            octets_ram=places_r * taille, octets_ssd=(tous - places_c - places_r) * taille,
            reussite_carte=round(h_c, 4), reussite_ram=round(h_cr - h_c, 4), calcul_ram=calcul_ram,
            carte_fixe=True, octets_ssd_par_jeton=int(lus_ssd))
        # réarrangée : la partie dense quand elle reste sur le processeur (les experts, jamais)
        rea = 0 if sur_carte else r.octets_rearrangeables
        return self._plan("ssd" if ssd else "experts_processeur", arenes, temps, L if sur_carte else 0, sur_carte,
                          rep, n_inst, octets_inst, lus_ssd, rearranges=rea)

    def _experts_unifies(self, c: Puce, taille: int, tous: int) -> Plan | None:
        """Puce intégrée (mémoire partagée, § 5 point 5 ; c'est aussi le Mac) : une seule arène d'experts (LRU), que la
        puce lit directement et où le SSD écrit directement, zones tampon du prompt comprises (prêtées au cache hors
        long prompt). Elle est bornée à la fois par la mémoire de la puce et par le budget de RAM."""
        r, L = self.r, self.L
        arenes = self._base(True, TAMPON_CPU_MIN) + [
            Arene("poids", "carte", r.octets_dense + r.octets_sortie, c.nom),
            Arene("kv", "carte", self.kv, c.nom), Arene("calcul", "carte", self.tampon, c.nom)]
        n_inst, octets_inst = self._instantanes(arenes)
        libre = min(self.b_carte - sum(a.octets for a in arenes if a.ou == "carte"),
                    self.b_ram - self._ram(arenes) - octets_inst)
        places = min(tous, int(libre // taille)) if libre > 0 else 0
        if places >= tous:
            return None                                          # tout tient : voir tout_carte
        if self.m.disque.type in ("sata", "hdd") or self.debit < DEBIT_MIN_SSD:
            self.disque_lent = True
            if not self.ignorer_disque:
                return None
        if places < 2 * r.nb_experts + MARGE_ARENE:
            return None
        zones = 2 * r.nb_experts
        arenes += [Arene("experts", "carte", (places - zones) * taille, c.nom, places - zones),
                   Arene("zones", "carte", zones * taille, c.nom, zones)]
        h = reussite_lru(places / tous)
        actifs = L * self.exp_couche * r.part_active * r.facteur_lecture
        lus_ssd = actifs * (1.0 - h)
        dense_lus = L * self.dense_couche * r.facteur_lecture + self.lu_sortie + self.lu_kv
        temps = {"carte": (dense_lus + actifs) / self.bw_c, "disque": lus_ssd / self.debit,
                 "fixe": SURCOUT_JETON + L * (ATTENTE_ROUTEUR + LATENCE_LOT)}
        rep = RepartitionExperts(
            taille_place=taille, places_carte=places, places_ram=0, octets_carte=places * taille, octets_ram=0,
            octets_ssd=(tous - places) * taille, reussite_carte=round(h, 4), reussite_ram=0.0, calcul_ram="carte",
            carte_fixe=False, octets_ssd_par_jeton=int(lus_ssd))
        return self._plan("ssd", arenes, temps, L, True, rep, n_inst, octets_inst, lus_ssd)

    def processeur(self) -> Plan | None:
        r = self.r
        arenes = self._base(False, self.tampon, sortie_cpu=True) + [
            Arene("poids", "cpu", r.octets_dense + r.octets_sortie, self.nom_cpu),
            Arene("kv", "cpu", self.kv, self.nom_cpu)]
        if r.moe:
            arenes.append(Arene("experts", "cpu", r.octets_experts, self.nom_cpu, r.nb_experts * self.L))
        lus = self.L * self.lu_couche + self.lu_sortie + self.lu_kv
        return self._plan("processeur", arenes, {"processeur": lus / self.bw_cpu, "fixe": SURCOUT_JETON}, 0, False,
                          rearranges=r.octets_rearrangeables)

    def tous(self) -> list[Plan]:
        return [p for p in (self.tout_carte(), self.couches(), self.experts(), self.processeur()) if p is not None]


def _identite(p: Puce) -> tuple:
    """Une même carte vue par deux pilotes (CUDA et Vulkan) : même bus PCI, sinon même nom et même mémoire."""
    if p.identifiant and re.match(r"^[0-9a-fA-F:.]+$", p.identifiant):
        return ("pci", p.identifiant.lower().lstrip("0:"))
    nom = re.sub(r"\(r\)|\(tm\)|nvidia|geforce|amd|intel|[^a-z0-9]+", " ", p.nom.lower()).split()
    return (" ".join(nom), round(p.memoire_totale / GIO))


def choisir_carte(machine: Machine, backend: str | None = None) -> Puce | None:
    """La puce graphique du plan : une carte séparée avant une puce intégrée, puis la plus grande mémoire utilisable.
    Pour une carte vue par plusieurs pilotes : le plus rapide d'après le micro-banc, sinon l'ordre du § 4.3 (Vulkan
    d'abord, CUDA quand il sera mesuré plus rapide). backend (LUMEN_CALCUL) : ggml-cpu écarte les cartes,
    ggml-cuda ne garde que les puces de ce pilote."""
    if backend == "ggml-cpu":
        return None
    cartes = list(machine.cartes)
    if backend:
        pilote = backend.removeprefix("ggml-")
        cartes = [p for p in cartes if p.pilote == pilote]
    groupes: dict[tuple, list[Puce]] = {}
    for p in cartes:
        groupes.setdefault(_identite(p), []).append(p)
    choix = []
    for g in groupes.values():
        mesurees = [p for p in g if p.mesuree]
        choix.append(max(mesurees, key=lambda p: p.bande_passante) if mesurees
                     else min(g, key=lambda p: PRIORITE_PILOTES.get(p.pilote, 9)))
    if not choix:
        return None
    return max(choix, key=lambda p: (p.type == "carte", budget_carte(p, machine.systeme), p.bande_passante))


def _contextes(demande: int) -> list[int]:
    sortie = [demande]
    while sortie[-1] // 2 >= CONTEXTE_MIN:
        sortie.append(sortie[-1] // 2)
    return sortie


def _choisir(plans: list[Plan], memoire: str) -> Plan:
    """Le plus rapide ; à vitesse égale, en rapide : au moins un instantané de conversation, puis cache KV f16, plus
    d'instantanés, la carte plutôt que le processeur ; en econome : la carte plutôt que le processeur si cela ne coûte
    pas plus de 512 Mio, puis moins de RAM."""
    vmax = max(p.jetons_s for p in plans)
    egaux = [p for p in plans if p.jetons_s >= vmax * (1 - 1e-9)]
    if memoire == "rapide":
        return min(egaux, key=lambda p: (p.instantanes == 0, TYPES_KV.index(p.type_kv), -p.instantanes,
                                         p.repartition == "processeur", p.octets_ram))
    ram_min = min(p.octets_ram for p in egaux)
    return min(egaux, key=lambda p: (p.octets_ram > ram_min + 512 * MIO, p.repartition == "processeur", p.octets_ram))


def planifier(resume: ResumeModele, machine: Machine, memoire: str = "rapide", contexte: int | None = None,
              backend: str | None = None) -> Plan:
    """Le plan de placement du modèle `resume` sur `machine`, dans le mode `memoire` (« rapide » ou « econome »), pour
    `contexte` jetons (défaut : 32 768, borné par le modèle ; réduit de moitié en moitié jusqu'à 2 048 s'il le faut).
    backend : LUMEN_CALCUL imposé (ggml-cpu, ggml-vulkan…), sinon le meilleur choix.

    D'abord dans la mémoire disponible à l'instant. Si le modèle n'y tient pas mais tiendrait dans la RAM de
    l'ordinateur une fois les autres applications fermées (machine_liberee), ce n'est pas un refus : le plan est fait
    pour cette mémoire-là, avec un avertissement (ram_manquante). PlacementImpossible seulement si c'est impossible
    même ainsi."""
    if memoire not in MODES:
        raise ValueError(f"réglage de mémoire « {memoire} » inconnu (rapide ou econome)")
    try:
        return _planifier(resume, machine, memoire, contexte, backend)
    except PlacementImpossible:
        liberee = machine_liberee(machine)
        if liberee is None:
            raise
    plan = _planifier(resume, liberee, memoire, contexte, backend)       # PlacementImpossible : vraiment impossible
    plan.ram_manquante = max(0, plan.octets_ram - budget_ram(machine, memoire))
    alerte = (f"Il n'y a que {_gio(machine.disponible)} de mémoire disponible en ce moment, et ce plan en demande "
              f"{_gio(plan.octets_ram)} : fermez des applications (ou déchargez un autre modèle) pour qu'il démarre et "
              "aille vite ; sinon le système devra d'abord libérer de la mémoire.")
    plan.avertissements.insert(0, alerte)
    plan.explication += " " + alerte
    return plan


def _planifier(resume: ResumeModele, machine: Machine, memoire: str, contexte: int | None,
               backend: str | None) -> Plan:
    r = resume
    demande = int(contexte or CONTEXTE_DEFAUT)
    if r.contexte_max:
        demande = min(demande, r.contexte_max)
    demande = max(1, demande)
    carte = choisir_carte(machine, backend)
    b_carte = budget_carte(carte, machine.systeme)
    b_rapide = budget_ram(machine, "rapide")
    b_mode = budget_ram(machine, memoire)
    budgets = [b_mode]
    while budgets[-1] < b_rapide:                          # econome : le plus petit budget qui marche, au besoin
        budgets.append(min(b_rapide, budgets[-1] + PAS_ECONOME))
    disque_lent = False
    for ctx in _contextes(demande):
        for b in budgets:
            plans = []
            for type_kv, n_inst, part in MODES_PLACEMENT[memoire]["essais"]:
                e = _Essai(r, machine, memoire, ctx, demande, type_kv, n_inst, b, carte, b_carte, b_max=b_rapide,
                           part_instantanes=part)
                plans += e.tous()
                disque_lent |= e.disque_lent
            if plans:
                plan = _choisir(plans, memoire)
                plan.avertissements = _avertissements(plan, r, machine, b_mode)
                plan.explication = _expliquer(plan, r, machine, carte, backend)
                return plan
    raise PlacementImpossible(_pourquoi(r, machine, memoire, demande, carte, b_carte, b_rapide, disque_lent))


def comparer_modes(resume: ResumeModele, machine: Machine, contexte: int | None = None,
                   backend: str | None = None) -> dict[str, Plan]:
    """Les plans des deux modes (pour montrer à l'utilisateur ce que change le réglage de mémoire)."""
    return {mode: planifier(resume, machine, mode, contexte, backend) for mode in MODES}


# ---------------------------------------------------------------------------------------------------------------------
# Textes pour l'utilisateur. Unités : la mémoire (RAM, carte, budgets) en Gio, comme le README du moteur et les
# fiches des cartes (« 8 Go » = 8 Gio) ; la taille d'un fichier de modèle en Go (10⁹ octets), comme sur le disque.

NOMS_DISQUE = {"nvme": "SSD NVMe", "sata": "SSD SATA", "hdd": "disque dur", "inconnu": "disque de type inconnu"}


def _nombre(n: float, decimales: int = 1) -> str:
    return f"{n:.{decimales}f}".replace(".", ",")


def _gio(octets: float) -> str:
    if octets >= 0.95 * GIO:
        return f"{_nombre(octets / GIO)} Gio"
    return f"{octets / MIO:.0f} Mio"


def _go(octets: float) -> str:
    if octets >= 0.95 * GO:
        return f"{_nombre(octets / GO)} Go"
    return f"{octets / 1e6:.0f} Mo"


def _debit(octets_s: float) -> str:
    return f"{_nombre(octets_s / GO, 0 if octets_s >= 10 * GO else 1)} Go/s"


def _jetons(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def _vitesse(v: float) -> str:
    return f"{_nombre(v, 0 if v >= 10 else 1)} {'jetons' if v >= 2 else 'jeton'}/s"


def _secondes(s: float) -> str:
    return f"{_nombre(s, 0 if s >= 10 else 1)} s"


def _limite_carte(carte: Puce, machine: Machine) -> str:
    b = budget_carte(carte, machine.systeme)
    if machine.systeme == "windows" and carte.type == "carte" and b < min(int(PART_CARTE * carte.memoire_totale),
                                                                           carte.memoire_libre):
        return f"{_gio(b)} utilisables (budget DXGI de Windows)"
    if b < int(PART_CARTE * carte.memoire_totale):
        return f"{_gio(b)} utilisables (sa mémoire libre)"
    return f"{_gio(b)} utilisables (90 % de {_gio(carte.memoire_totale)})"


def _expliquer(plan: Plan, r: ResumeModele, machine: Machine, carte: Puce | None, backend: str | None) -> str:
    phrases = []
    if carte is None:
        la_carte = ""
    elif carte.type == "integree":
        la_carte = f"la puce intégrée {carte.nom}"
    else:
        la_carte = f"la carte {carte.nom}"
    rep, e = plan.repartition, plan.experts
    kv = plan.octets("kv")
    if rep == "carte":
        phrases.append(f"Tout le modèle sur {la_carte} : {_gio(plan.octets_carte)} sur les "
                       f"{_limite_carte(carte, machine)}.")
        if carte.type == "integree":
            phrases.append("Elle partage la mémoire du processeur : même vitesse d'écriture des réponses, mais lecture "
                           "du prompt bien plus rapide.")
    elif rep == "couches":
        sur_cpu = plan.nb_couches - plan.couches_carte
        phrases.append(f"{plan.couches_carte} couches sur {la_carte}, {sur_cpu} sur le processeur, car le modèle "
                       f"({_gio(r.octets_poids + kv)} avec le cache KV) dépasse les {_limite_carte(carte, machine)}.")
        phrases.append("La tête de sortie est sur la carte." if plan.sortie_carte else
                       "La tête de sortie reste sur le processeur.")
        if plan.goulot == "processeur":
            phrases.append(f"La part du processeur limite la vitesse : sa mémoire lit ≈ "
                           f"{_debit(machine.processeur.bande_passante)}, celle de la carte ≈ "
                           f"{_debit(carte.bande_passante)}.")
    elif rep == "experts_processeur":
        phrases.append(f"Partie dense et cache KV sur {la_carte} ({_gio(plan.octets('poids', 'carte') + kv)}) ; "
                       f"experts sur le processeur ({_gio(e.octets_ram)} en RAM), car les experts "
                       f"({_gio(r.octets_experts)}) ne tiennent pas dans les {_limite_carte(carte, machine)}.")
        if e.places_carte:
            phrases.append(f"Les experts les plus utilisés ({_gio(e.octets_carte)}) restent aussi sur la carte : ils "
                           f"servent ≈ {e.reussite_carte * 100:.0f} % des experts de chaque mot.")
        lus = r.octets_experts * r.part_active * e.reussite_ram * r.facteur_lecture
        if e.calcul_ram == "copie_carte":
            phrases.append(f"Seuls {r.experts_actifs} experts sur {r.nb_experts} servent à chaque mot : ≈ {_gio(lus)} "
                           "par mot sont copiés de la RAM vers la carte, plus vite que le processeur ne les calculerait.")
        else:
            phrases.append(f"Seuls {r.experts_actifs} experts sur {r.nb_experts} servent à chaque mot : le processeur "
                           f"en lit ≈ {_gio(lus)} par mot.")
    elif rep == "ssd":
        disque = NOMS_DISQUE[machine.disque.type]
        phrases.append(f"Le modèle (fichier de {_go(r.octets_fichier)}) ne tient pas en mémoire : une partie de ses "
                       f"experts est lue à la demande sur le {disque} (≈ {_debit(machine.disque.debit_utile)}).")
        if plan.type_carte == "integree":
            phrases.append(f"Mémoire unifiée : partie dense et cache KV ({_gio(plan.octets('poids', 'carte') + kv)}) "
                           f"et une seule arène d'experts ({_gio(e.octets_carte)}, {_jetons(e.places_carte)} places, "
                           f"zones tampon du prompt comprises), que {la_carte} lit directement ; le reste "
                           f"({_gio(e.octets_ssd)}) sur le disque.")
        elif plan.carte:
            phrases.append(f"Partie dense et cache KV sur {la_carte} ({_gio(plan.octets('poids', 'carte') + kv)}).")
        else:
            phrases.append(f"Partie dense et cache KV en RAM ({_gio(plan.octets('poids', 'cpu') + kv)}), calculés par "
                           "le processeur.")
        etages = []
        if e.places_carte:
            etages.append(f"experts chauds sur la carte ({_gio(e.octets_carte)}, {_jetons(e.places_carte)} places)")
        ram = "RAM épinglée" if plan.carte else "RAM"
        etages.append(f"experts tièdes en {ram} ({_gio(e.octets_ram)}, {_jetons(e.places_ram)} places, zones tampon "
                      "du prompt comprises)")
        etages.append(f"le reste ({_gio(e.octets_ssd)}) sur le disque")
        if plan.type_carte != "integree":
            phrases.append(_capitale(" ; ".join(etages)) + ".")
        debit = machine.disque.debit_utile
        phrases.append(f"Réussite estimée du cache d'experts : {e.reussite * 100:.0f} % ; ≈ "
                       f"{_gio(e.octets_ssd_par_jeton)} lus sur le disque par mot, et jusqu'à "
                       f"{_gio(plan.octets_disque_long_prompt)} (≈ {_secondes(plan.octets_disque_long_prompt / debit)})"
                       " pour un long message.")
    else:
        if backend == "ggml-cpu":
            raison = "le calcul est réglé sur le processeur (LUMEN_CALCUL=ggml-cpu)"
        elif carte is None:
            raison = "il n'y a pas de carte graphique utilisable"
        else:
            raison = f"{la_carte} n'accélère pas ce modèle (il n'y tient pas en entier)"
        phrases.append(f"Tout sur le processeur ({_gio(plan.octets_ram)} de RAM), car {raison}.")
    ligne_kv = f"Cache KV en {plan.type_kv} pour {_jetons(plan.contexte)} jetons ({_gio(kv)})"
    if plan.contexte < plan.contexte_demande:
        ligne_kv += (f" ; contexte ramené de {_jetons(plan.contexte_demande)} à {_jetons(plan.contexte)} jetons pour "
                     "tenir en mémoire")
    phrases.append(ligne_kv + ".")
    inst = f"{plan.instantanes} instantané{'s' if plan.instantanes > 1 else ''} de conversation"
    if plan.octets("instantanes"):
        inst += f" ({_gio(plan.octets('instantanes'))})"
    if plan.memoire == "rapide":
        phrases.append(f"Mode rapide : la mémoire sert la vitesse, {_gio(plan.octets_ram)} de RAM sur "
                       f"{_gio(plan.budget_ram)} permis ; {inst}.")
    else:
        phrases.append(f"Mode économe : {_gio(plan.octets_ram)} de RAM (visé : {_gio(budget_ram(machine, 'econome'))} "
                       f"au plus), pour laisser de la place aux autres applications ; {inst}.")
    if plan.mode_rearrangement == "hybride":
        phrases.append(f"Poids du processeur réarrangés pour ses noyaux ({_gio(plan.octets_rearranges)} copiés en RAM au "
                       "chargement, en plus du fichier projeté, qui sert encore à l'écriture des réponses) : lecture du "
                       "prompt ≈ 2 fois plus rapide.")
    elif plan.rearrangement:
        phrases.append(f"Poids du processeur réarrangés pour ses noyaux ({_gio(plan.octets_rearranges)} copiés en RAM au "
                       "chargement, à la place du fichier projeté) : lecture du prompt ≈ 2 fois plus rapide, écriture "
                       "des réponses un peu plus lente.")
    phrases.append(f"Vitesse estimée : ≈ {_vitesse(plan.jetons_s)} (à mesurer).")
    return " ".join(phrases)


def _capitale(s: str) -> str:
    return s[:1].upper() + s[1:]


def _avertissements(plan: Plan, r: ResumeModele, machine: Machine, b_mode: int) -> list[str]:
    sortie = []
    if plan.memoire == "econome" and plan.budget_ram > b_mode:
        sortie.append(f"Le mode économe ne peut pas descendre sous ≈ {_gio(plan.octets_ram)} de RAM avec ce modèle "
                      f"(visé : {_gio(b_mode)}) : il en a besoin pour tourner.")
    liberee = machine_liberee(machine)
    if plan.repartition == "ssd" and liberee is not None and plan.budget_ram < 0.75 * budget_ram(liberee, plan.memoire):
        sortie.append(f"Mémoire disponible limitée en ce moment ({_gio(machine.disponible)}) : le cache d'experts est "
                      "réduit d'autant. Fermez des applications pour qu'il grandisse et que le modèle aille plus vite.")
    if plan.repartition == "ssd" and machine.disque.type == "inconnu":
        sortie.append("Type de disque inconnu : supposé assez rapide. Sur un SSD SATA ou un disque dur, ce modèle "
                      "serait très lent ; un SSD NVMe convient.")
    if plan.instantanes == 0:
        sortie.append("Pas de place pour un instantané de conversation : un tour suivant relira toute la conversation.")
    if len({_identite(p) for p in machine.cartes}) > 1 and plan.carte:
        sortie.append("Plusieurs puces graphiques : seule la meilleure sert pour l'instant.")
    if not any(p.mesuree for p in machine.puces):
        sortie.append("Vitesses estimées d'après les fiches des puces : le micro-banc du premier lancement les mesurera.")
    return sortie


def _pourquoi(r: ResumeModele, machine: Machine, memoire: str, demande: int, carte: Puce | None, b_carte: int,
              b_rapide: int, disque_lent: bool) -> str:
    """Message de refus, pour l'utilisateur."""
    dispo = f"{_gio(b_rapide)} de RAM utilisables" + (f" et {_gio(b_carte)} sur la carte" if b_carte else "")
    if disque_lent:
        relire = None
        for ctx in _contextes(demande):
            plan = _Essai(r, machine, "rapide", ctx, demande, "q8_0", 2, b_rapide, carte, b_carte,
                          ignorer_disque=True).experts()
            if plan is not None:
                relire = plan.octets_disque_long_prompt
                break
        disque = NOMS_DISQUE.get(machine.disque.type, "disque lent")
        cout = ""
        if relire:
            cout = (f" : chaque long message obligerait à relire jusqu'à {_gio(relire)} d'experts, soit ≈ "
                    f"{_secondes(relire / machine.disque.debit_utile)} d'attente (≈ "
                    f"{_secondes(relire / DEBITS_DISQUE['nvme'])} sur un SSD NVMe), et chaque changement de sujet "
                    "ralentirait la réponse")
        return (f"{r.nom} est un modèle géant (fichier de {_go(r.octets_fichier)}) : il ne tient pas en mémoire "
                f"({dispo}), une partie de ses experts doit être relue sur le disque pendant qu'il répond. Ce disque est "
                f"un {disque} (≈ {_debit(machine.disque.debit_utile)}), bien trop lent{cout}. Placez le modèle sur un "
                "SSD NVMe, ou choisissez un modèle plus petit.")
    if r.moe:
        return (f"{r.nom} (fichier de {_go(r.octets_fichier)}) ne tient pas sur cette machine, même en lisant ses "
                f"experts sur le SSD : sa partie dense, son cache KV et le minimum d'experts en RAM demandent plus que "
                f"les {dispo}. Fermez des applications, ou choisissez un modèle plus petit.")
    besoin = r.octets_poids + r.octets_plongements + r.octets_kv(CONTEXTE_MIN, "q8_0") + SURCOUT_PROCESSUS
    return (f"{r.nom} ({_go(r.octets_fichier)}) ne tient pas sur cette machine : il lui faut au moins {_gio(besoin)} "
            f"de mémoire (poids, cache KV pour {_jetons(CONTEXTE_MIN)} jetons, programme), il y a {dispo}. Choisissez "
            "une version plus compressée (quantification plus forte) ou un modèle plus petit.")


# ---------------------------------------------------------------------------------------------------------------------
# Micro-banc du premier lancement (branché par le lot C2)


@dataclass(frozen=True)
class Mesure:
    """Résultat du micro-banc pour une puce et un pilote. bande_passante : octets/s UTILES mesurés en génération
    (produit matrice × vecteur sur des poids Q4_0 plus gros que les caches) ; appliquer_banc() la ramène à l'échelle
    du modèle de vitesse (÷ ETA). erreur : le pilote ne marche pas sur cette puce (elle est alors écartée)."""
    pilote: str
    puce: str
    bande_passante: float | None = None
    duree_s: float = 0.0
    erreur: str | None = None
    version_pilote: str = ""
    lots: tuple[float, ...] | None = None     # temps d'un produit de 1, 2, … LOTS_BANC lignes, relatif à une ligne

    def __post_init__(self):
        if self.lots is not None:                # relu du JSON : une liste
            object.__setattr__(self, "lots", tuple(float(v) for v in self.lots))


class MicroBanc(Protocol):
    """À réaliser par le lot C2 avec F-ggml, pour chaque pilote disponible (Vulkan, CUDA, processeur) :
    mesurer(puce) charge 256 Mio de poids Q4_0 sur la puce, répète un produit matrice × vecteur pendant ~1 s et rend
    les octets lus par seconde. Ne doit jamais lever d'exception pour un pilote absent : Mesure(erreur=…)."""

    def mesurer(self, puce: Puce) -> Mesure: ...


def chemin_banc() -> Path:
    racine = os.environ.get("LUMEN_ETAT_DIR") or os.path.join(os.path.expanduser("~"), ".lumen")
    return Path(racine) / "banc-puces.json"


def _cle_banc(p: Puce) -> str:
    return f"{p.pilote}|{p.nom}|{p.memoire_totale // MIO}|{p.version_pilote}"


def lancer_banc(machine: Machine, banc: MicroBanc, chemin: str | os.PathLike | None = None,
                forcer: bool = False, lots: bool = False) -> list[Mesure]:
    """Mesure chaque puce une seule fois (par pilote et version de pilote) : les mesures sont gardées dans
    ~/.lumen/banc-puces.json et resservent aux lancements suivants. forcer : tout remesurer. lots : le processeur doit
    avoir le coût des petits lots (Mesure.lots, lot P3) ; une mesure gardée sans lui est refaite."""
    chemin = Path(chemin) if chemin else chemin_banc()
    try:
        cache = json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else {}
    except (OSError, ValueError):
        cache = {}
    mesures, change = [], False
    for p in machine.puces:
        cle = _cle_banc(p)
        if not forcer and isinstance(cache.get(cle), dict):
            try:
                m = Mesure(**cache[cle])
                if not (lots and p.type == "processeur" and not m.erreur and not m.lots):
                    mesures.append(m)
                    continue
            except TypeError:
                pass
        try:
            m = banc.mesurer(p)
        except Exception as ex:                                  # un pilote cassé ne doit pas empêcher le démarrage
            m = Mesure(p.pilote, p.nom, erreur=f"{type(ex).__name__} : {ex}", version_pilote=p.version_pilote)
        mesures.append(m)
        cache[cle], change = asdict(m), True
    if change:
        try:
            chemin.parent.mkdir(parents=True, exist_ok=True)
            tmp = chemin.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, chemin)
        except OSError:
            pass
    return mesures


def appliquer_banc(machine: Machine, mesures: Iterable[Mesure]) -> Machine:
    """La machine avec les bandes passantes mesurées (mesuree=True). Une puce dont le pilote a échoué est écartée
    (sauf le processeur) ; choisir_carte() prend ensuite, pour une carte vue par CUDA et Vulkan, le plus rapide."""
    par_cle = {(m.pilote, m.puce): m for m in mesures}
    puces = []
    for p in machine.puces:
        m = par_cle.get((p.pilote, p.nom))
        if m is None:
            puces.append(p)
        elif m.erreur:
            if p.type == "processeur":
                puces.append(p)
        elif m.bande_passante:
            puces.append(replace(p, bande_passante=m.bande_passante / ETA, mesuree=True, lots=m.lots or p.lots))
        else:
            puces.append(p)
    return replace(machine, puces=tuple(puces))


# ---------------------------------------------------------------------------------------------------------------------
# Carte de F-ggml au chargement (lot P3) : combien de couches, la tête de sortie, la tête MTP
#
# CalculGgml (calcul/ggml/calcul.py) appelle planifier_carte au premier poids d'un modèle, avec la mémoire libre RÉELLE
# de la carte (ggml_backend_dev_memory, après la création du contexte CUDA), le budget DXGI sous Windows et le
# processeur mesuré par le micro-banc (bande passante et coût des petits lots, gardés dans ~/.lumen/banc-puces.json).
# calcul/ggml/carte.repartir range les tenseurs (tailles réelles sur la carte, cache KV et états prévus, marge) ; ici on
# essaie les répartitions possibles (tête de sortie sur la carte ou non, tête MTP sur la carte ou non) et l'on garde la
# plus rapide d'après le modèle de vitesse du § 4.4 :
#   jeton seul       lus sur la carte / bande de la carte + lus sur le processeur / bande du processeur ;
#   vérification     de T jetons (brouillon MTP de T − 1 jetons) : la part du processeur coûte max(lots[T],
#                    VERIFICATION[T]) fois celle d'un jeton (lots : produits seuls, micro-banc ; sans mesure, T fois :
#                    un processeur limité par le calcul), celle de la carte une fois (lecture des poids, comme un
#                    jeton) ;
#   brouillon        une étape : couches MTP et tête de sortie lues sur la carte, plus SURCOUT_BROUILLON ;
#   MTP              n jetons de brouillon gardent en moyenne 1 + α + … + αⁿ jetons (α = ALPHA_MTP a priori) ; la
#                    meilleure valeur de n, ou aucun brouillon (speculation.Reglage fait de même en marche).
# La tête MTP prend sur la carte la place d'environ une couche et demie (27B : 335 Mio) : en « auto », elle n'y va que
# si le modèle de vitesse lui promet GAIN_MTP de plus que la meilleure répartition sans elle ; sinon elle n'est pas
# chargée (Qwen35.charger donne la raison) et speculation.Reglage n'a rien à couper. « oui » la met sur la carte si elle
# y tient (sinon sur le processeur, comme avant). Ce n'est qu'une estimation : en marche, le réglage automatique coupe
# encore le brouillon s'il ne paie pas.
# Mémoire : jamais plus que la mémoire libre réelle moins la marge mesurée (carte.MARGE_DEFAUT : contexte CUDA, cuBLAS,
# graphes rejoués, tampons d'un long prompt), ni, sous Windows, plus que ce que le budget DXGI laisse à ce processus
# (budget − usage, moins MARGE_DXGI) : au-delà, le pilote WDDM « déborde » en mémoire partagée sans erreur et tout
# ralentit. Ensuite, graphe.ReserveCarte garde LIBRE_CARTE libres pendant la marche (cache qui grandit, instantanés : en
# RAM au-delà). Mesuré (RTX 5080, Windows 11, 04/12/2026) : au chargement, budget − usage = la mémoire libre de CUDA
# (14,63 Gio ; NVML, qui compte aussi la réserve du pilote et les autres processus, 13,15) ; puis le budget DXGI
# baisse à mesure que le processus alloue (14,85 → 11,56 Gio une fois 11 Gio pris : le gestionnaire de mémoire vidéo
# garde ≈ 1,8 Gio d'avance) et la mémoire libre de CUDA le suit. S'y tenir coûterait ≈ 9 couches au 27B sans gain mesuré
# (50 couches au moins aussi rapides que 47 ou 41) : la borne reste le budget vu au chargement, plus la marge mesurée.

LOTS_BANC = 5                     # micro-banc : produits de 1 à 5 lignes (vérification d'un brouillon de 1 à 4 jetons)
SURCOUT_BROUILLON = 4.5e-3        # une étape de brouillon MTP sur la carte, hors lecture des poids : graphe construit
                                  # en Python, lancements, lecture du mot choisi (27B, RTX 5080 : 6 à 7 ms l'étape, dont
                                  # ≈ 2 ms de lecture de la tête MTP et de la tête de sortie)
RENDEMENT_PROCESSEUR = 0.62       # part du débit du micro-banc (produit Q4_0 seul) qu'atteignent les couches d'un vrai
                                  # modèle sur le processeur (formats mêlés, cœur GDN, normes, attention) : 27B, 14
                                  # couches en 75 ms pour 3,3 Go, soit ≈ 44 Go/s, contre 71 au micro-banc
ALPHA_MTP = 0.70                  # acceptation d'une position du brouillon : mesurée sur le 27B (conte en français,
                                  # glouton, tête MTP sur la carte : 70 % des premiers jetons du brouillon justes)
N_MTP_MAX = 4                     # jetons de brouillon au plus (speculation.N_MAX)
GAIN_MTP = 1.10                   # auto : la tête MTP ne prend la place de couches que pour 10 % de vitesse en plus
                                  # (l'erreur du modèle de vitesse ; 27B sur la RTX 5080 : ≈ 6 % promis, donc non)
ECART_SORTIE = 1.03               # tête de sortie au processeur seulement si le modèle de vitesse y gagne 3 % (sa
                                  # place sur la carte vaut à peu près autant d'octets de couches : la différence est
                                  # dans l'erreur du modèle ; 27B : 50 couches et la tête, mesurées, contre 55 sans)
MARGE_DXGI = 0                    # Windows : place gardée sous le budget DXGI vu au chargement, en plus de la marge
                                  # mesurée de carte.py (qui compte déjà les tampons de ggml au pic) ; voir ci-dessus
# Part du processeur dans la vérification d'un brouillon de T − 1 jetons, relative à un jeton seul : tirée de la mesure
# du 27B (RTX 5080, 41 couches sur la carte, tête MTP comprise, 04/12/2026 : jeton 168 ms, dont ≈ 16 sur la carte ;
# vérification de T = 2 à 5 jetons 289 / 317 / 382 / 375 ms, soit 1,72 / 1,88 / 2,27 / 2,23 fois). Bien plus que les
# produits seuls du micro-banc (1,09 / 1,25 / 1,45 / 1,72) : le reste des couches du processeur ne profite pas du lot.
# Tant que ce surcoût n'est pas réduit (lot P3, « reste »), le modèle de vitesse prend le plus grand des deux.
VERIFICATION = (1.0, 1.80, 1.98, 2.42, 2.37)
VAR_PLANIFICATEUR = "LUMEN_GGML_PLANIFICATEUR"     # 0 / non : répartition de carte.py seule (ni banc, ni tête MTP)


@dataclass
class ChoixCarte:
    """Ce que planifier_carte décide. repartition : la carte.Repartition retenue ; plan : sa forme pour /props
    (« lumen_plan ») et /lumen/api/ps ; mtp : « carte » (tête MTP sur la carte), « processeur » (gardée par --mtp oui
    sans place sur la carte) ou « non » ; raison_mtp : pourquoi elle n'est pas sur la carte ; candidats : les
    répartitions essayées (vitesses estimées)."""
    repartition: object
    plan: Plan
    mtp: str
    raison_mtp: str
    jetons_s: float
    jetons_s_mtp: float | None
    candidats: list[dict]
    libre_utile: int


def _lot(lots: tuple[float, ...] | None, T: int) -> float:
    """Coût relatif d'un produit de T lignes sur le processeur : mesuré (micro-banc), prolongé en ligne droite au-delà
    des mesures ; sans mesure, T (limité par le calcul : le cas prudent, où le brouillon ne paie pas)."""
    if T <= 1:
        return 1.0
    if not lots:
        return float(T)
    if T <= len(lots):
        return max(1.0, float(lots[T - 1]))
    pente = (lots[-1] - lots[0]) / (len(lots) - 1) if len(lots) > 1 else 1.0
    return max(1.0, float(lots[-1]) + pente * (T - len(lots)))


def _verification(lots: tuple[float, ...] | None, T: int, plancher: tuple[float, ...] | None = VERIFICATION) -> float:
    """Coût relatif de la part du processeur dans une vérification de T jetons : le produit seul (_lot), et au moins
    la vérification mesurée sur un vrai modèle (VERIFICATION), prolongée de même au-delà."""
    return max(_lot(lots, T), _lot(plancher, T) if plancher else 1.0)


def esperance_mtp(alpha: float, n: int) -> float:
    """Jetons gardés en moyenne par tour avec n jetons de brouillon : 1 + α + … + αⁿ."""
    return float(sum(alpha ** j for j in range(n + 1)))


def planifier_carte(tenseurs, meta, libre: int, totale: int, octets_carte, *, nom_carte: str = "",
                    mtp: str = "non", exclus=None, environ=None, processeur: Puce | None = None,
                    carte: Puce | None = None, dxgi: tuple[int, int] | None = None, nom_modele: str = "",
                    alpha: float = ALPHA_MTP, verification: tuple[float, ...] | None = VERIFICATION) -> ChoixCarte:
    """
    La répartition de la carte pour F-ggml (voir le commentaire de la section). tenseurs, meta : le GGUF ; libre,
    totale : mémoire de la carte (ggml_backend_dev_memory) ; octets_carte(t) : place d'un tenseur sur la carte. mtp :
    « non », « auto » ou « oui » (la tête MTP est lisible et voulue : Qwen35.charger). processeur : la puce mesurée
    (processeur_mesure ; None : bande passante par défaut, sans coût des lots) ; carte : sa Puce (None : bande d'après
    la fiche) ; dxgi : (budget, usage du processus) de budget_dxgi, sous Windows ; verification : plancher du coût
    d'une vérification (VERIFICATION ; None : les produits du micro-banc seuls).
    """
    from .calcul.ggml.carte import COUCHE, couches_mtp, repartir

    env = os.environ if environ is None else environ
    if mtp not in ("non", "auto", "oui"):
        raise ValueError(f"mtp = « {mtp} » : non, auto ou oui")
    utile = int(libre)
    if dxgi is not None:                                  # Windows : sous le budget DXGI, moins MARGE_DXGI
        budget, usage = dxgi
        if budget > 0:
            utile = max(0, min(utile, int(budget) - int(usage) - MARGE_DXGI))
    cpu = processeur or Puce("processeur", "processeur", 0, 0, BANDE_RAM_DEFAUT, "cpu")
    if carte is None:
        carte = Puce("carte", nom_carte or "carte", int(totale), utile, bande_carte(nom_carte, int(totale)), "cuda")
    bw_cpu = ETA * cpu.bande_passante * (RENDEMENT_PROCESSEUR if cpu.mesuree else 1.0)
    bw_c = ETA * carte.bande_passante
    lots = cpu.lots

    # Octets LUS par jeton (fichier) : couches, tête de sortie, couches MTP
    arch = str(meta.get("general.architecture", ""))
    nb = int(meta.get(f"{arch}.block_count", 0) or 0) - int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
    lus: dict[int, int] = {}
    for nom, t in tenseurs.items():
        if exclus is not None and exclus(nom):
            continue
        m = COUCHE.match(nom)
        if m:
            lus[int(m.group(1))] = lus.get(int(m.group(1)), 0) + int(t.nb_octets)
    principales = [c for c in sorted(lus) if c < nb] if nb > 0 else sorted(lus)
    mtp_c = couches_mtp(tenseurs, meta)
    lus_mtp = sum(lus.get(c, 0) for c in mtp_c)
    nom_sortie = "output.weight" if "output.weight" in tenseurs else (
        "token_embd.weight" if "token_embd.weight" in tenseurs else None)
    lus_sortie = sum(int(tenseurs[n].nb_octets) for n in ([nom_sortie] if nom_sortie else [])
                     + [n for n in ("output_norm.weight", "output_norm.bias") if n in tenseurs])
    total_couches = sum(lus[c] for c in principales)

    def temps(rep, T: int = 1) -> dict:
        carte_l = sum(lus[c] for c in rep.couches) + (lus_sortie if rep.sortie else 0)
        cpu_l = total_couches + lus_sortie - carte_l
        passages = 0 if not carte_l else (1 if not cpu_l else 2)
        return {"carte": carte_l / bw_c, "processeur": cpu_l * _verification(lots, T, verification) / bw_cpu,
                "fixe": SURCOUT_JETON + passages * PASSAGE}

    def vitesse_mtp(rep) -> tuple[float, int]:
        """(jetons/s avec le meilleur n de brouillon, n) ; n = 0 : aucun brouillon ne paie."""
        t_b = (lus_mtp + lus_sortie) / bw_c + SURCOUT_BROUILLON
        meilleur, n_choisi = 1.0 / sum(temps(rep).values()), 0
        for n in range(1, N_MTP_MAX + 1):
            v = esperance_mtp(alpha, n) / (sum(temps(rep, n + 1).values()) + n * t_b)
            if v > meilleur * (1 + 1e-9):
                meilleur, n_choisi = v, n
        return meilleur, n_choisi

    def essayer(sortie: bool | None, avec_mtp: bool):
        return repartir(tenseurs, meta, utile, totale, octets_carte, nom_carte, env, exclus, mtp=avec_mtp,
                        sortie=sortie)

    candidats, essais = [], []
    for sortie in ((True, False) if nom_sortie else (None,)):
        for avec_mtp in ((False, True) if (mtp != "non" and mtp_c and sortie is not False) else (False,)):
            rep = essayer(sortie, avec_mtp)
            if avec_mtp and not rep.mtp:
                continue                                  # la tête MTP n'y tient pas
            v = 1.0 / sum(temps(rep).values())
            vm, n = vitesse_mtp(rep) if rep.mtp else (None, 0)
            essais.append((rep, v, vm))
            candidats.append({"couches_carte": len(rep.couches), "sortie_carte": rep.sortie, "mtp_carte": rep.mtp,
                              "jetons_s": round(v, 2), "jetons_s_mtp": None if vm is None else round(vm, 2),
                              "brouillon": n if rep.mtp else None})
    sans = [e for e in essais if not e[0].mtp]
    # La tête de sortie sur la carte, sauf si la laisser au processeur promet plus de ECART_SORTIE : à octets égaux,
    # elle (Q6_K le plus souvent) coûte plus de calcul au processeur que des couches Q4_K, et le MTP la relit
    a, va, _ = max(sans, key=lambda e: e[1] * (ECART_SORTIE if e[0].sortie else 1.0))
    avec = [e for e in essais if e[0].mtp]
    b, _, vb = max(avec, key=lambda e: e[2]) if avec else (None, 0.0, None)
    raison, choix, quoi = "", (a, va), "non"
    if mtp == "oui":
        if b is not None:
            choix, quoi = (b, 1.0 / sum(temps(b).values())), "carte"
        else:
            quoi = "processeur"
            raison = "pas de place pour elle sur la carte : gardée sur le processeur (--mtp oui)"
    elif mtp == "auto":
        if b is None:
            raison = (f"pas de place pour elle sur la carte ({_gio(lus_mtp)}) à côté des couches ; sur le processeur, "
                      f"elle ne paierait pas")
        elif vb >= GAIN_MTP * va:
            choix, quoi = (b, 1.0 / sum(temps(b).values())), "carte"
        else:
            en_moins = len(a.couches) - len(b.couches)
            couts = ", ".join(_nombre(_verification(lots, T, verification), 2) for T in range(2, LOTS_BANC + 1))
            raison = (f"sur la carte, elle prendrait la place de {en_moins} couche{'s' if en_moins > 1 else ''} pour "
                      f"un gain estimé trop faible (≈ {_nombre(vb)} jetons/s avec, {_nombre(va)} sans ; vérifier 2 à "
                      f"{LOTS_BANC} jetons coûte {couts} fois un jeton sur le processeur"
                      f"{'' if lots else ', petits lots non mesurés'})")
    rep, v = choix
    vm = vitesse_mtp(rep)[0] if rep.mtp else None
    cpu_l = total_couches + lus_sortie - sum(lus[c] for c in rep.couches) - (lus_sortie if rep.sortie else 0)
    plan = _plan_carte(rep, temps(rep), v, quoi, raison, vm, utile, carte, cpu, tenseurs, cpu_l, nom_modele or arch)
    return ChoixCarte(repartition=rep, plan=plan, mtp=quoi, raison_mtp=raison, jetons_s=v, jetons_s_mtp=vm,
                      candidats=candidats, libre_utile=utile)


def _plan_carte(rep, temps: dict, v: float, mtp: str, raison: str, vm: float | None, utile: int, carte: Puce,
                cpu: Puce, tenseurs, cpu_l: int, modele: str) -> Plan:
    """Le Plan (forme de /props et /lumen/api/ps) d'une répartition de planifier_carte. cpu_l : octets de poids
    calculés par le processeur (couches et tête de sortie qui restent en RAM)."""
    plongements = int(tenseurs["token_embd.weight"].nb_octets) if "token_embd.weight" in tenseurs else 0
    arenes = [Arene("programme", "cpu", SURCOUT_PROCESSUS + SURCOUT_PILOTE, cpu.nom),
              Arene("plongements", "cpu", plongements, cpu.nom),
              Arene("poids", "carte", rep.octets, carte.nom), Arene("kv", "carte", rep.reserve_kv, carte.nom),
              Arene("poids", "cpu", cpu_l, cpu.nom)]
    tout = len(rep.couches) == rep.nb_couches and rep.sortie
    explication = rep.explication() + "."
    if mtp == "carte":
        explication += (f" Tête MTP sur la carte : ≈ {_vitesse(vm)} estimés avec le brouillon, {_vitesse(v)} sans."
                        if vm else " Tête MTP sur la carte.")
    elif raison:
        explication += f" Tête MTP {'gardée' if mtp == 'processeur' else 'non chargée'} : {raison}."
    explication += (f" Vitesse estimée : ≈ {_vitesse(v)} (processeur ≈ {_debit(cpu.bande_passante)}"
                    f"{' mesurés' if cpu.mesuree else ''}, carte ≈ {_debit(carte.bande_passante)}).")
    goulot = max((k for k in temps if k != "fixe"), key=lambda k: temps[k], default="carte")
    return Plan(repartition="carte" if tout else "couches", memoire="rapide", modele=modele, backend="ggml-cuda",
                carte=carte.nom, type_carte="carte", couches_carte=len(rep.couches), nb_couches=rep.nb_couches,
                sortie_carte=rep.sortie, type_kv="f16", contexte=0, contexte_demande=0, instantanes=0,
                arenes=arenes, experts=None, octets_carte=rep.octets + rep.reserve_kv,
                octets_ram=SURCOUT_PROCESSUS + SURCOUT_PILOTE + plongements + cpu_l, budget_carte=utile - rep.marge,
                budget_ram=0, octets_disque_par_jeton=0, jetons_s=v, goulot=goulot,
                temps={k: round(t * 1000, 3) for k, t in temps.items()}, explication=explication, mtp=mtp)


def processeur_mesure(banc: MicroBanc | None = None, chemin: str | os.PathLike | None = None) -> Puce:
    """Le processeur de cette machine, avec sa bande passante et le coût des petits lots mesurés par le micro-banc
    (une fois : ~/.lumen/banc-puces.json, LUMEN_ETAT_DIR). banc None : valeurs par défaut, sans mesure."""
    systeme = _systeme()
    totale, libre, disponible = _ram(systeme)
    cpu = Puce("processeur", _nom_processeur(systeme), totale, disponible, BANDE_RAM_DEFAUT, "cpu")
    if banc is None:
        return cpu
    m = Machine((cpu,), totale, libre, systeme=systeme, ram_disponible=disponible)
    return appliquer_banc(m, lancer_banc(m, banc, chemin, lots=True)).processeur


class _GUID(ctypes.Structure):
    _fields_ = [("d1", ctypes.c_uint32), ("d2", ctypes.c_uint16), ("d3", ctypes.c_uint16), ("d4", ctypes.c_ubyte * 8)]


class _DESC1(ctypes.Structure):
    _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint), ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                ("LuidBas", ctypes.c_uint32), ("LuidHaut", ctypes.c_int32), ("Flags", ctypes.c_uint)]


class _INFO_MEMOIRE(ctypes.Structure):
    _fields_ = [("Budget", ctypes.c_uint64), ("CurrentUsage", ctypes.c_uint64),
                ("AvailableForReservation", ctypes.c_uint64), ("CurrentReservation", ctypes.c_uint64)]


def _guid(texte: str) -> _GUID:
    import uuid
    g = _GUID()
    ctypes.memmove(ctypes.byref(g), uuid.UUID(texte).bytes_le, 16)
    return g


class _MEMOIRE_NVML(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def memoire_nvml(nom: str = "") -> tuple[int, int] | None:
    """(libre, totale) d'une carte NVIDIA d'après NVML (nvml.dll ou libnvidia-ml, livrés avec le pilote ; ce que montre
    nvidia-smi) : la première dont le nom contient `nom`, sinon la première. Sous Windows, NVML compte ce que les
    autres processus tiennent sur la carte (bureau, navigateurs, autres moteurs) et la réserve du pilote, que la
    mémoire libre de CUDA ne voit pas toujours. None sans NVML. Ne lève jamais d'exception."""
    try:
        bib = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
    except OSError:
        return None
    try:
        if bib.nvmlInit_v2() != 0:
            return None
    except (OSError, AttributeError):
        return None
    try:
        n = ctypes.c_uint(0)
        if bib.nvmlDeviceGetCount_v2(ctypes.byref(n)) != 0:
            return None
        cartes = []
        for i in range(n.value):
            h = ctypes.c_void_p()
            if bib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)) != 0:
                continue
            tampon = ctypes.create_string_buffer(96)
            bib.nvmlDeviceGetName(h, tampon, 96)
            m = _MEMOIRE_NVML()
            if bib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)) == 0 and m.total:
                cartes.append((tampon.value.decode("utf-8", "replace"), int(m.free), int(m.total)))
        cle = nom.lower().strip()
        choisie = next((c for c in cartes if cle and (cle in c[0].lower() or c[0].lower() in cle)), None)
        choisie = choisie or (cartes[0] if cartes else None)
        return (choisie[1], choisie[2]) if choisie else None
    except (OSError, AttributeError, ValueError):
        return None
    finally:
        try:
            bib.nvmlShutdown()
        except (OSError, AttributeError):
            pass


def budget_dxgi(nom: str = "") -> tuple[int, int] | None:
    """Windows : (budget, usage) de la mémoire locale de la carte pour CE processus, d'après DXGI
    (IDXGIAdapter3::QueryVideoMemoryInfo, mémoire « locale ») : au-delà du budget, le gestionnaire de mémoire vidéo de
    WDDM renvoie des allocations en mémoire partagée. La carte : la première dont le nom contient `nom` (sinon la plus
    grande mémoire dédiée). None ailleurs, ou si DXGI ne répond pas. Ne lève jamais d'exception."""
    if os.name != "nt":
        return None
    objets = []
    try:
        dxgi = ctypes.WinDLL("dxgi")

        def methode(obj, rang, *types):
            table = ctypes.cast(ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *types)(table[rang])

        fabrique = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(_guid("770aae78-f26f-4dba-a829-253c83d1b387")),
                                   ctypes.byref(fabrique)) != 0 or not fabrique:
            return None
        objets.append(fabrique)
        trouve = []
        for i in range(16):
            a = ctypes.c_void_p()
            if methode(fabrique, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(fabrique, i, ctypes.byref(a)):
                break                                            # EnumAdapters1 : DXGI_ERROR_NOT_FOUND à la fin
            objets.append(a)
            d = _DESC1()
            if methode(a, 10, ctypes.POINTER(_DESC1))(a, ctypes.byref(d)) == 0:       # GetDesc1
                trouve.append((a, d.Description, int(d.DedicatedVideoMemory)))
        if not trouve:
            return None
        cle = nom.lower().strip()
        choisi = next((t for t in trouve if cle and (cle in t[1].lower() or t[1].lower() in cle)), None)
        if choisi is None:
            choisi = max(trouve, key=lambda t: t[2])
        a3 = ctypes.c_void_p()
        if methode(choisi[0], 0, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
                choisi[0], ctypes.byref(_guid("645967a4-1392-4310-a798-8053ce3e93fd")), ctypes.byref(a3)) != 0:
            return None                                          # pas d'IDXGIAdapter3 (avant Windows 10)
        objets.append(a3)
        info = _INFO_MEMOIRE()
        if methode(a3, 14, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(_INFO_MEMOIRE))(a3, 0, 0, ctypes.byref(info)):
            return None
        return int(info.Budget), int(info.CurrentUsage)
    except (OSError, AttributeError, ValueError, TypeError):
        return None
    finally:
        for o in reversed(objets):                               # Release (rang 2 de IUnknown)
            try:
                table = ctypes.cast(ctypes.cast(o, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(table[2])(o)
            except (OSError, ValueError):
                pass


# ---------------------------------------------------------------------------------------------------------------------
# Détection de la machine


def _executer(commande: list[str], delai: float = 8.0) -> str | None:
    """Sortie d'une commande (None si elle n'existe pas, échoue ou dépasse le délai). Jamais de shell."""
    if not commande or shutil.which(commande[0]) is None:
        return None
    try:
        r = subprocess.run(commande, capture_output=True, text=True, timeout=delai,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return r.stdout if r.returncode == 0 else None


def _powershell(script: str) -> str | None:
    exe = shutil.which("powershell") or shutil.which("pwsh")
    if exe is None:
        return None
    return _executer([exe, "-NoProfile", "-NonInteractive", "-Command", script], delai=15.0)


def _json(texte: str | None):
    """JSON de PowerShell (ConvertTo-Json rend un objet seul pour un élément, une liste sinon) → liste."""
    if not texte or not texte.strip():
        return []
    try:
        v = json.loads(texte)
    except ValueError:
        return []
    return v if isinstance(v, list) else [v]


def _lire(chemin) -> str | None:
    try:
        return Path(chemin).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _entier(texte) -> int | None:
    try:
        return int(str(texte).strip(), 0)
    except (TypeError, ValueError):
        return None


def _systeme() -> str:
    s = platform.system().lower()
    return "windows" if s.startswith("win") or s.startswith("cygwin") else s


def lire_meminfo(texte: str) -> tuple[int, int, int] | None:
    """/proc/meminfo → (totale, libre, disponible) en octets : MemFree, et MemAvailable (ce que le noyau peut rendre
    sans échanger sur le disque ; noyaux anciens : MemFree + Cached)."""
    valeurs = {}
    for ligne in texte.splitlines():
        mo = re.match(r"^(\w+):\s+(\d+)\s*kB", ligne)
        if mo:
            valeurs[mo.group(1)] = int(mo.group(2)) * 1024
    if "MemTotal" not in valeurs:
        return None
    libre = valeurs.get("MemFree", 0)
    return valeurs["MemTotal"], libre, valeurs.get("MemAvailable", libre + valeurs.get("Cached", 0))


def lire_vm_stat(texte: str) -> tuple[int, int] | None:
    """vm_stat (macOS) → (libre, disponible) en octets : pages libres ; et libres + inactives + spéculatives +
    purgeables, que le système rend dès qu'on les demande."""
    mo = re.search(r"page size of (\d+) bytes", texte)
    if not mo:
        return None
    page = int(mo.group(1))
    pages = {}
    for nom in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
        m2 = re.search(rf"{nom}:\s+(\d+)", texte)
        pages[nom] = int(m2.group(1)) if m2 else 0
    return pages["Pages free"] * page, sum(pages.values()) * page


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def _ram(systeme: str) -> tuple[int, int, int]:
    """(totale, libre, disponible) en octets."""
    if systeme == "linux":
        v = lire_meminfo(_lire("/proc/meminfo") or "")
        if v:
            return v
    elif systeme == "darwin":
        totale = _entier(_executer(["sysctl", "-n", "hw.memsize"]))
        if totale:
            libre, somme = lire_vm_stat(_executer(["vm_stat"]) or "") or (int(0.3 * totale), int(0.6 * totale))
            # kern.memorystatus_level : la part de mémoire disponible selon le noyau (celle de memory_pressure), qui
            # compte aussi les caches de fichiers et ce que le compresseur peut reprendre
            niveau = _entier(_executer(["sysctl", "-n", "kern.memorystatus_level"]))
            disponible = max(somme, totale * niveau // 100) if niveau and 0 < niveau <= 100 else somme
            return totale, libre, max(libre, disponible)
    elif systeme == "windows":
        try:
            etat = _MEMORYSTATUSEX()
            etat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(etat)):   # type: ignore[attr-defined]
                return int(etat.ullTotalPhys), int(etat.ullAvailPhys), int(etat.ullAvailPhys)
        except (AttributeError, OSError):
            pass
    try:
        totale = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        return totale, int(0.3 * totale), int(0.6 * totale)
    except (AttributeError, OSError, ValueError):
        return 8 * GIO, 2 * GIO, 5 * GIO


def _nom_processeur(systeme: str) -> str:
    if systeme == "linux":
        mo = re.search(r"^model name\s*:\s*(.+)$", _lire("/proc/cpuinfo") or "", re.M)
        if mo:
            return mo.group(1).strip()
    elif systeme == "darwin":
        nom = (_executer(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip()
        if nom:
            return nom
    elif systeme == "windows":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except (ImportError, OSError):
            pass
    return platform.processor() or platform.machine() or "processeur"


def bande_apple(nom: str) -> float | None:
    n = nom.lower()
    for motif, go_s in BANDES_APPLE:
        if re.search(rf"\b{motif}\b", n):
            return go_s * GO
    return None


def bande_carte(nom: str, memoire: int) -> float:
    """Bande passante de la mémoire d'une carte : sa fiche si elle est connue, sinon d'après sa mémoire."""
    n = re.sub(r"\s+", " ", nom.lower())
    for motif, go_s in BANDES_CARTES:
        if motif in n:
            return go_s * GO
    for limite, go_s in ((4, 128), (6, 192), (8, 256), (12, 360), (16, 450)):
        if memoire <= limite * GIO + 256 * MIO:
            return go_s * GO
    return 700 * GO


def bande_windows(barrettes: list[dict]) -> float | None:
    """Win32_PhysicalMemory → bande passante estimée : MT/s × 8 octets × canaux (2 au plus) × 0,7 (DDR4-3200 double
    canal ≈ 36 Go/s, DDR5-6400 ≈ 72 Go/s : les valeurs du § 4.4)."""
    vitesses = [int(b.get("ConfiguredClockSpeed") or b.get("Speed") or 0) for b in barrettes]
    vitesses = [v for v in vitesses if v > 0]
    if not vitesses:
        return None
    return min(vitesses) * 1e6 * 8 * min(2, len(vitesses)) * 0.7


def _bande_ram(systeme: str, nom_cpu: str) -> float:
    if systeme == "darwin":
        return bande_apple(nom_cpu) or BANDE_RAM_DEFAUT
    if systeme == "windows":
        v = bande_windows(_json(_powershell(
            "Get-CimInstance Win32_PhysicalMemory | Select-Object Speed,ConfiguredClockSpeed | ConvertTo-Json -Compress")))
        if v:
            return v
    return BANDE_RAM_DEFAUT          # Linux : il faudrait dmidecode (root) ; le micro-banc mesurera


def lire_nvidia_smi(texte: str, systeme: str = "linux") -> list[Puce]:
    """Sortie de nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version,pcie.link.gen.max,
    pcie.link.width.max,pci.bus_id --format=csv,noheader,nounits → cartes (pilote vulkan : le choix par défaut du
    § 4.3 ; CUDA quand il sera mesuré plus rapide)."""
    debits_ligne = {1: 0.25e9, 2: 0.5e9, 3: 0.985e9, 4: 1.969e9, 5: 3.938e9}
    puces = []
    for ligne in texte.splitlines():
        champs = [c.strip() for c in ligne.split(",")]
        if len(champs) < 4:
            continue
        totale, libre = _entier(champs[2]), _entier(champs[3])
        if not totale:
            continue
        totale, libre = totale * MIO, (libre if libre is not None else int(0.95 * totale)) * MIO
        gen = _entier(champs[5]) if len(champs) > 5 else None
        largeur = _entier(champs[6]) if len(champs) > 6 else None
        lien = debits_ligne[gen] * largeur * 0.8 if gen in debits_ligne and largeur else None
        puces.append(Puce("carte", champs[1], totale, min(libre, totale), bande_carte(champs[1], totale), "vulkan",
                          version_pilote=champs[4] if len(champs) > 4 else "", lien=lien,
                          identifiant=champs[7] if len(champs) > 7 else ""))
    return puces


_INTEGREES = re.compile(r"uhd|iris|hd graphics|radeon\(tm\) graphics|radeon graphics|vega \d|\b\d{3}m\b|arc\(tm\) graphics"
                        r"|intel\(r\) graphics|adreno|apple m")


def cartes_windows(adaptateurs: list[dict], ram_totale: int, bande_ram: float) -> list[Puce]:
    """Adaptateurs lus dans le registre (DriverDesc, HardwareInformation.qwMemorySize) → puces graphiques. Mémoire
    libre et budget DXGI inconnus par cette voie : la règle des 85 % s'applique (budget_carte)."""
    puces, vus = [], set()
    for a in adaptateurs:
        nom = str(a.get("nom") or "").strip()
        if not nom or nom in vus or re.search(r"basic|microsoft|remote|virtual|parsec|dameware", nom, re.I):
            continue
        vus.add(nom)
        memoire = a.get("memoire") or a.get("memoire32") or 0
        if isinstance(memoire, list):                            # REG_BINARY : octets en petit-boutiste
            memoire = int.from_bytes(bytes(int(x) & 0xFF for x in memoire), "little")
        memoire = _entier(memoire) or 0
        if _INTEGREES.search(nom.lower()) or memoire < 1 * GIO:
            totale = ram_totale // 2                             # mémoire partagée : la moitié de la RAM sous Windows
            puces.append(Puce("integree", nom, totale, int(0.9 * totale), bande_ram, "vulkan",
                              version_pilote=str(a.get("version") or "")))
        else:
            puces.append(Puce("carte", nom, memoire, int(0.9 * memoire), bande_carte(nom, memoire), "vulkan",
                              version_pilote=str(a.get("version") or "")))
    return puces


_SCRIPT_CARTES = (
    "$k='HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}';"
    "Get-ChildItem $k -ErrorAction SilentlyContinue | ForEach-Object {"
    " $p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue;"
    " if ($p.DriverDesc) { [pscustomobject]@{nom=$p.DriverDesc; memoire=$p.'HardwareInformation.qwMemorySize';"
    " memoire32=$p.'HardwareInformation.MemorySize'; version=$p.DriverVersion} } } | ConvertTo-Json -Compress")


def cartes_sysfs(racine: str | os.PathLike = "/sys/class/drm", ram_totale: int = 0,
                 bande_ram: float = BANDE_RAM_DEFAUT) -> list[Puce]:
    """Linux, cartes AMD et Intel (NVIDIA passe par nvidia-smi) : amdgpu donne mem_info_vram_total et _used ; une
    puce intégrée a peu de VRAM réservée et partage la RAM (GTT)."""
    puces = []
    for carte in sorted(Path(racine).glob("card[0-9]*")):
        if "-" in carte.name:                                    # connecteurs (card0-HDMI-A-1…)
            continue
        dev = carte / "device"
        vendeur = _entier(_lire(dev / "vendor"))
        if vendeur not in (0x1002, 0x8086):
            continue
        nom = _lire(dev / "product_name") or ("AMD Radeon" if vendeur == 0x1002 else "Intel Graphics")
        ident = _lire(dev / "device") or ""
        if ident and not _lire(dev / "product_name"):
            nom = f"{nom} ({ident})"
        vram, utilisee = _entier(_lire(dev / "mem_info_vram_total")), _entier(_lire(dev / "mem_info_vram_used"))
        gtt = _entier(_lire(dev / "mem_info_gtt_total"))
        if vendeur == 0x1002 and vram and vram >= 2 * GIO:
            puces.append(Puce("carte", nom, vram, vram - (utilisee or 0), bande_carte(nom, vram), "vulkan",
                              identifiant=Path(os.path.realpath(dev)).name))
        else:
            totale = gtt or (ram_totale // 2)
            puces.append(Puce("integree", nom, totale, int(0.9 * totale), bande_ram, "vulkan",
                              identifiant=Path(os.path.realpath(dev)).name))
    return puces


def _cartes_repli(systeme: str, ram_totale: int, ram_disponible: int, bande_ram: float, nom_cpu: str) -> list[Puce]:
    puces = lire_nvidia_smi(_executer([
        "nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version,pcie.link.gen.max,"
        "pcie.link.width.max,pci.bus_id", "--format=csv,noheader,nounits"]) or "", systeme)
    if systeme == "linux":
        puces += cartes_sysfs(ram_totale=ram_totale, bande_ram=bande_ram)
    elif systeme == "windows":
        nvidia = {p.nom for p in puces}
        puces += [p for p in cartes_windows(_json(_powershell(_SCRIPT_CARTES)), ram_totale, bande_ram)
                  if p.nom not in nvidia]
    elif systeme == "darwin" and platform.machine() == "arm64":
        totale = int(0.75 * ram_totale)                          # ≈ recommendedMaxWorkingSetSize de Metal
        puces.append(Puce("integree", f"{nom_cpu} (GPU)", totale, min(totale, ram_disponible), bande_ram, "metal"))
    return puces


# Types de périphériques de ggml-backend.h (enum ggml_backend_dev_type, version figée par le lot S3)
_TYPES_GGML = {0: "processeur", 1: "carte", 2: "integree"}
_PILOTES_GGML = {"cpu": "cpu", "cuda": "cuda", "vulkan": "vulkan", "metal": "metal", "mtl": "metal", "hip": "hip",
                 "rocm": "hip", "sycl": "sycl", "opencl": "opencl", "blas": "blas"}


def _texte(v) -> str:
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return "" if v is None else str(v)


def _lire_ggml_ctypes(module) -> list[dict]:
    """Les périphériques par les fonctions C de ggml-backend.h, prises sur le module ou sur sa bibliothèque."""
    lib = getattr(module, "lib", None) or getattr(module, "bibliotheque", None)
    if callable(lib) and not isinstance(lib, ctypes.CDLL):
        lib = lib()

    def f(nom, restype=None, argtypes=None):
        g = getattr(module, nom, None)
        if g is None and lib is not None:
            g = getattr(lib, nom, None)
        if g is None:
            raise AttributeError(nom)
        if isinstance(g, ctypes._CFuncPtr):                      # vraie fonction C : types d'appel
            if restype is not None:
                g.restype = restype
            if argtypes is not None:
                g.argtypes = argtypes
        return g

    vp, cp, sz = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
    compter = f("ggml_backend_dev_count", sz, [])
    prendre = f("ggml_backend_dev_get", vp, [sz])
    nom_dev = f("ggml_backend_dev_name", cp, [vp])
    desc_dev = f("ggml_backend_dev_description", cp, [vp])
    type_dev = f("ggml_backend_dev_type", ctypes.c_int, [vp])
    memoire_dev = f("ggml_backend_dev_memory", None, [vp, ctypes.POINTER(sz), ctypes.POINTER(sz)])
    try:
        reg_dev = f("ggml_backend_dev_backend_reg", vp, [vp])
        nom_reg = f("ggml_backend_reg_name", cp, [vp])
    except AttributeError:
        reg_dev = nom_reg = None
    igpu = getattr(module, "GGML_BACKEND_DEVICE_TYPE_IGPU", 2)
    accel = getattr(module, "GGML_BACKEND_DEVICE_TYPE_ACCEL", 3)
    sortie = []
    for i in range(int(compter())):
        dev = prendre(i)
        t = int(type_dev(dev))
        if t == accel:
            continue                                             # BLAS, AMX… : accélérateurs du processeur
        libre, totale = sz(0), sz(0)
        memoire_dev(dev, ctypes.byref(libre), ctypes.byref(totale))
        backend = _texte(nom_reg(reg_dev(dev))) if reg_dev is not None else ""
        sortie.append({"nom": _texte(desc_dev(dev)) or _texte(nom_dev(dev)), "identifiant": _texte(nom_dev(dev)),
                       "type": {0: "processeur", 1: "carte", igpu: "integree"}.get(t, "carte"),
                       "backend": backend or _texte(nom_dev(dev)), "memoire_libre": int(libre.value),
                       "memoire_totale": int(totale.value)})
    return sortie


def _puces_ggml(module, systeme: str, ram_totale: int, ram_disponible: int, bande_ram: float,
                nom_cpu: str) -> list[Puce] | None:
    """Puces lues par ggml (lot S3). module : calcul/ggml/_lib.py ou un faux module de test ; False : pas de ggml."""
    if module is False:
        return None
    if module is None:
        try:
            from .calcul.ggml import _lib as module              # lot S3 (charge libggml et ses backends)
        except Exception:
            return None
    try:
        brutes = module.puces() if hasattr(module, "puces") else _lire_ggml_ctypes(module)
    except Exception:
        return None
    puces = []
    for b in brutes:
        type_p = b.get("type")
        if isinstance(type_p, int):
            type_p = _TYPES_GGML.get(type_p, "carte")
        if type_p not in TYPES_PUCE:
            continue
        backend = str(b.get("backend") or "").lower()
        pilote = next((v for k, v in _PILOTES_GGML.items() if backend.startswith(k)), backend or "cpu")
        nom = str(b.get("nom") or b.get("identifiant") or pilote)
        if type_p == "processeur":
            puces.append(Puce("processeur", nom_cpu or nom, ram_totale, ram_disponible, bande_ram, "cpu"))
            continue
        totale, libre = int(b.get("memoire_totale") or 0), int(b.get("memoire_libre") or 0)
        if totale <= 0:
            continue
        if type_p == "integree":
            bande = (bande_apple(nom) if pilote == "metal" else None) or bande_ram
        else:
            bande = bande_carte(nom, totale)
        # Windows + Vulkan : la mémoire libre de ggml vient de VK_EXT_memory_budget, c'est-à-dire du budget DXGI
        dxgi = libre if (systeme == "windows" and pilote == "vulkan") else None
        puces.append(Puce(type_p, nom, totale, min(libre, totale), bande, pilote, budget_dxgi=dxgi,
                          identifiant=str(b.get("identifiant") or ""), version_pilote=str(b.get("version") or "")))
    return puces or None


def type_disque_linux(dev: tuple[int, int], racine: str | os.PathLike = "/sys") -> tuple[str, str]:
    """(majeur, mineur) d'un périphérique bloc → (type, nom) : nvme*, rotatif = disque dur, sd* = SSD SATA. Une
    partition remonte à son disque ; LVM, chiffrement ou RAID (dm-*, md*) suivent leur premier périphérique."""
    p = Path(racine) / "dev" / "block" / f"{dev[0]}:{dev[1]}"
    if not p.exists():
        return "inconnu", ""
    reel = Path(os.path.realpath(p))
    for _ in range(4):
        if (reel / "partition").exists():
            reel = reel.parent
        esclaves = reel / "slaves"
        if esclaves.is_dir() and any(esclaves.iterdir()):
            reel = Path(os.path.realpath(next(iter(sorted(esclaves.iterdir())))))
            continue
        break
    nom = reel.name
    if nom.startswith("nvme"):
        return "nvme", nom
    if _lire(reel / "queue" / "rotational") == "1":
        return "hdd", nom
    if nom.startswith(("sd", "hd")):
        return "sata", nom
    return "inconnu", nom


def type_disque_mac(info: dict) -> str:
    """diskutil info -plist → type : un disque interne Apple (« Apple Fabric ») ou PCI-Express est un NVMe."""
    if info.get("SolidState") is False:
        return "hdd"
    bus = str(info.get("BusProtocol") or "").lower()
    if bus in ("apple fabric", "pci-express", "pci", "nvme", "nvm express"):
        return "nvme"
    if bus == "sata":
        return "sata"
    return "inconnu"


def type_disque_windows(info: dict) -> str:
    """Get-PhysicalDisk (BusType, MediaType ; texte ou numéros selon la version de PowerShell) → type."""
    bus, media = info.get("bus"), info.get("media")
    bus = {17: "nvme", 11: "sata", 3: "ata"}.get(bus, bus) if isinstance(bus, int) else str(bus or "").lower()
    media = {3: "hdd", 4: "ssd"}.get(media, "") if isinstance(media, int) else str(media or "").lower()
    if media == "hdd":
        return "hdd"
    if bus == "nvme":
        return "nvme"
    if bus in ("sata", "ata"):
        return "sata"
    return "inconnu"


def _disque(chemin: str | os.PathLike | None, systeme: str) -> Disque:
    chemin = os.path.abspath(os.path.expanduser(str(chemin or "~")))
    while not os.path.exists(chemin) and os.path.dirname(chemin) != chemin:
        chemin = os.path.dirname(chemin)
    try:
        if systeme == "linux":
            st = os.stat(chemin)
            t, nom = type_disque_linux((os.major(st.st_dev), os.minor(st.st_dev)))
            return Disque(t, nom=nom)
        if systeme == "darwin":
            lignes = (_executer(["df", "-P", chemin]) or "").strip().splitlines()
            point = lignes[-1].split(None, 5)[-1] if len(lignes) > 1 else "/"
            brut = subprocess.run(["diskutil", "info", "-plist", point], capture_output=True, timeout=8).stdout
            info = plistlib.loads(brut) if brut else {}
            t = type_disque_mac(info)
            # SSD interne des Mac à puce Apple : 6,7 Go/s mesurés sur ce Mac (docs/mlx-et-ssd.md)
            debit = 6.7e9 if str(info.get("BusProtocol")) == "Apple Fabric" else 0.0
            return Disque(t, debit, nom=str(info.get("DeviceNode") or ""))
        if systeme == "windows":
            lettre = os.path.splitdrive(chemin)[0].rstrip(":")
            if lettre:
                info = _json(_powershell(
                    f"$p = Get-Partition -DriveLetter {lettre[0]} -ErrorAction SilentlyContinue | Select-Object -First 1;"
                    " $d = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq [string]$p.DiskNumber } |"
                    " Select-Object -First 1; [pscustomobject]@{bus=$d.BusType; media=$d.MediaType; nom=$d.FriendlyName}"
                    " | ConvertTo-Json -Compress"))
                if info:
                    return Disque(type_disque_windows(info[0]), nom=str(info[0].get("nom") or ""))
    except (OSError, ValueError, subprocess.SubprocessError, plistlib.InvalidFileException):
        pass
    return Disque("inconnu")


def detecter(chemin: str | os.PathLike | None = None, ggml=None) -> Machine:
    """La machine : puces (ggml si disponible, sinon le repli), RAM, et le disque qui porte `chemin` (le modèle).
    ggml : None (calcul/ggml/_lib.py s'il existe), False (repli seul), ou un module qui en a la forme (tests)."""
    systeme = _systeme()
    ram_totale, ram_libre, disponible = _ram(systeme)
    nom_cpu = _nom_processeur(systeme)
    bande_ram = _bande_ram(systeme, nom_cpu)
    cpu = Puce("processeur", nom_cpu, ram_totale, disponible, bande_ram, "cpu")
    puces = _puces_ggml(ggml, systeme, ram_totale, disponible, bande_ram, nom_cpu)
    if puces is None:
        puces = [cpu] + _cartes_repli(systeme, ram_totale, disponible, bande_ram, nom_cpu)
    elif not any(p.type == "processeur" for p in puces):
        puces.insert(0, cpu)
    return Machine(tuple(puces), ram_totale, ram_libre, _disque(chemin, systeme), systeme, ram_disponible=disponible)


# ---------------------------------------------------------------------------------------------------------------------
# Ligne de commande


def _principal(arguments: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m lumen_moteur.placement",
                                description="Plan de placement d'un modèle sur cette machine (seul l'en-tête est lu).")
    p.add_argument("modele", nargs="?", help="fichier GGUF")
    p.add_argument("--memoire", choices=("rapide", "econome", "les-deux"), default="les-deux")
    p.add_argument("--contexte", type=int, default=None)
    p.add_argument("--backend", default=None, help="LUMEN_CALCUL imposé (ggml-cpu, ggml-vulkan, ggml-cuda…)")
    p.add_argument("--sans-ggml", action="store_true", help="détection par le repli seul (sans libggml)")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(arguments)
    machine = detecter(a.modele, ggml=False if a.sans_ggml else None)
    modes = MODES if a.memoire == "les-deux" else (a.memoire,)
    if not a.json:
        print(machine.decrire())
    if not a.modele:
        if a.json:
            print(json.dumps(asdict(machine), ensure_ascii=False, indent=1))
        return 0
    r = resumer(a.modele)
    sortie = {}
    for mode in modes:
        try:
            plan = planifier(r, machine, mode, a.contexte, a.backend)
        except PlacementImpossible as ex:
            sortie[mode] = {"erreur": str(ex)}
            if not a.json:
                print(f"\n[{mode}] {ex}")
            continue
        sortie[mode] = plan.vers_dict()
        if not a.json:
            print(f"\n[{mode}] {plan.explication}")
            for av in plan.avertissements:
                print(f"  ! {av}")
    if a.json:
        print(json.dumps(sortie, ensure_ascii=False, indent=1))
    return 0


__all__ = ["Arene", "ChoixCarte", "Disque", "Machine", "Mesure", "MicroBanc", "MODES", "Plan", "PlacementImpossible",
           "Puce", "REPARTITIONS", "RepartitionExperts", "ResumeModele", "appliquer_banc", "budget_carte",
           "budget_dxgi", "budget_ram", "choisir_carte", "comparer_modes", "detecter", "esperance_mtp", "lancer_banc",
           "planifier", "planifier_carte", "processeur_mesure", "resumer", "reussite_fixe", "reussite_lru"]

if __name__ == "__main__":
    sys.exit(_principal())
