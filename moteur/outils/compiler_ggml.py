# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Compilation de ggml (copie figée de moteur/ggml/, décrite par moteur/ggml/VERSION.txt) en bibliothèques partagées pour le
moteur de Lumen (lots S3 et P1, docs/multiplateforme.md § 11) : GGML_BACKEND_DL, une bibliothèque par backend, chargée à
l'exécution (libggml-<backend>.so sous macOS et Linux, ggml-<backend>.dll sous Windows), et pour le processeur toutes
les variantes (GGML_CPU_ALL_VARIANTS) : au chargement, on garde celle qui a le meilleur score sur le processeur présent
(AVX2, AVX-512, NEON avec dotprod, SME…).

Sorties, dans moteur/ggml/build-<système>-<arch>/ (système : darwin, linux, windows ; arch : arm64, x64) :
  libggml-base.*, libggml.*        cœur (tenseurs, graphes, quantification) et registre des backends : toujours
  libggml-cpu-<variante>.so        une par variante processeur (haswell, skylakex, armv8.2_1, apple_m4…)
  libggml-metal.so, -vulkan, -cuda, -hip   backends des cartes graphiques, selon les variantes demandées
  SHA256SUMS                       empreintes SHA-256 de ces fichiers (format de « shasum -a 256 ») : install.sh et
                                   install.ps1 les vérifient (outils/controle_installation.py)
  compilation.json                 commit de ggml, chaîne de compilation, options de CMake, durées, tailles, et les
                                   bibliothèques dont dépend chaque fichier (glibc, DLL), par variante
Les arbres de travail de CMake vont dans moteur/ggml/travail/<système>-<arch>/<variante>/ (ignorés par git).

Variantes par système (une compilation CMake chacune ; « cpu » fait aussi le cœur, les autres seulement leur backend)
  darwin-arm64   cpu, metal (compilé seulement : les tests ne lancent jamais Metal) ; vulkan : plus tard (lot P2)
  linux-*        cpu, vulkan, cuda, hip (vulkan et cuda : lots P2 et P3)
  windows-*      cpu, vulkan, cuda. Windows ARM64 : ggml n'y sait pas faire GGML_CPU_ALL_VARIANTS (« Unsupported ARM
                 target OS ») ; un seul module processeur, ggml-cpu.dll, pour ARMv8.2 avec dotprod (tous les PC ARM
                 qui font tourner Windows 11 : Snapdragon 850, 7c, 8cx, X…), que _lib.py charge quand il n'y a pas de variantes.

Compilation croisée (lot P1) : --systeme linux-x64 | linux-arm64 | windows-x64 | windows-arm64, et --chaine :
  native       le compilateur de la machine (défaut quand la cible est la machine elle-même)
  zig          « zig cc » (un seul téléchargement, depuis macOS ou Linux, pour les quatre cibles) : Linux visé en glibc
               2.28 (le minimum des roues de NumPy), libc++ liée en statique ; Windows en mingw-w64 (UCRT). Des relais
               (travail/<cible>/chaine-zig/) traduisent « -march=armv8.2-a+dotprod… » en « -mcpu=generic+v8_2a+dotprod… »
  llvm-mingw   <triple>-clang de llvm-mingw (dans LUMEN_LLVM_MINGW, le PATH, ou C:\\llvm-mingw : déjà dans la VM
               Windows des labos) ; runtime C++ lié en statique (GGML_STATIC)
  gcc          <triple>-gcc/g++ croisés (paquets crossbuild-essential-amd64, g++-mingw-w64) ; Windows x64 seulement
  auto         (défaut) native si possible, sinon la première chaîne présente parmi zig, llvm-mingw, gcc
Sous Linux (native, gcc), libstdc++ et libgcc sont liés en statique (--runtime-dynamique pour ne pas le faire).

Usage
  python outils/compiler_ggml.py                         variantes par défaut du système (cpu, et metal sur Mac)
  python outils/compiler_ggml.py --variante cpu --variante vulkan
  python outils/compiler_ggml.py --systeme windows-x64 --chaine zig      compilation croisée
  python outils/compiler_ggml.py --taches 4 --nice 19    (défauts : 4 tâches en parallèle, priorité la plus basse)
  python outils/compiler_ggml.py --a-blanc [--systeme linux-x64]   affiche la chaîne et les commandes, sans rien lancer
  python outils/compiler_ggml.py --outils                ce qui est déjà sur la machine, et ce qui manque, par cible
  python outils/compiler_ggml.py --verifier [--systeme …]   revérifie les SHA-256 et les dépendances d'un dossier build-*
  python outils/compiler_ggml.py --empreinte             empreinte de la copie de ggml (à comparer à VERSION.txt)

Ce script n'installe et ne télécharge rien : CMake (3.14 ou plus) et un compilateur C/C++ doivent être présents.
CMake est cherché dans LUMEN_CMAKE, le PATH, puis quelques emplacements connus (application CMake, SDK Android,
Visual Studio). S'il manque un outil, le script s'arrête et dit lequel. Les options de CMake qui téléchargent
(OpenMP de LLVM, KleidiAI, CCCL) restent éteintes, et FetchContent est coupé du réseau.
Le code de ggml n'est jamais modifié : avant de compiler, l'empreinte de la copie est comparée à celle de VERSION.txt.
Un correctif indispensable irait dans moteur/ggml/correctifs/*.patch (à nous), appliqué sur une copie de travail ;
il n'y en a aucun pour l'instant.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

MOTEUR = Path(__file__).resolve().parent.parent
GGML = MOTEUR / "ggml"
FICHIER_VERSION = GGML / "VERSION.txt"    # pas « VERSION » : sur un disque insensible à la casse, ce nom
#   masquerait l'en-tête C++ <version> (ggml met sa racine dans le chemin des inclusions)
CORRECTIFS = GGML / "correctifs"
# Ce que la copie figée contient de ggml (le reste du dossier est à nous : VERSION.txt, .gitignore, build-*, travail)
AMONT = ("CMakeLists.txt", "cmake", "include", "src", "ggml.pc.in", "LICENSE", "AUTHORS")

VARIANTES = {
    "darwin": ("cpu", "metal", "vulkan"),
    "linux": ("cpu", "vulkan", "cuda", "hip"),
    "windows": ("cpu", "vulkan", "cuda"),
}
PAR_DEFAUT = {"darwin": ("cpu", "metal"), "linux": ("cpu",), "windows": ("cpu",)}
PLUS_TARD = {("darwin", "vulkan"): "Vulkan sur Mac (KosmicKrisp) viendra avec le lot P2"}

# Options communes à toutes les compilations. Tout ce qui pourrait télécharger est éteint.
COMMUNES = [
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=ON",
    "-DGGML_BACKEND_DL=ON",           # un module par backend, chargé à l'exécution
    "-DGGML_NATIVE=OFF",              # jamais optimisé pour la seule machine qui compile
    "-DGGML_BUILD_TESTS=OFF",
    "-DGGML_BUILD_EXAMPLES=OFF",
    "-DGGML_CCACHE=OFF",
    "-DGGML_OPENMP=OFF",              # fils de ggml : pas de libgomp à livrer sous Linux, pas de vcomp sous Windows
    "-DGGML_OPENMP_FETCH=OFF",
    "-DGGML_CPU_KLEIDIAI=OFF",        # téléchargerait KleidiAI
    "-DGGML_BLAS=OFF",                # Accelerate ou OpenBLAS : hors du périmètre pour l'instant
    "-DGGML_RPC=OFF",
    "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
]
TOUS_BACKENDS = ("METAL", "VULKAN", "CUDA", "HIP", "SYCL", "MUSA", "CANN", "OPENCL", "WEBGPU", "ZDNN", "ZENDNN",
                 "HEXAGON", "VIRTGPU", "OPENVINO")
OPTIONS_VARIANTE = {
    "cpu": ["-DGGML_CPU=ON", "-DGGML_CPU_ALL_VARIANTS=ON"],
    "metal": ["-DGGML_CPU=OFF", "-DGGML_METAL=ON", "-DGGML_METAL_EMBED_LIBRARY=ON"],
    "vulkan": ["-DGGML_CPU=OFF", "-DGGML_VULKAN=ON"],
    "cuda": ["-DGGML_CPU=OFF", "-DGGML_CUDA=ON"],
    "hip": ["-DGGML_CPU=OFF", "-DGGML_HIP=ON"],
}
# Windows ARM64 : pas de GGML_CPU_ALL_VARIANTS dans ggml ; un module unique pour le plus petit processeur de Windows 11
WINDOWS_ARM64_ARCH = "armv8.2-a+dotprod"
MACOS_MIN = "14.0"
CMAKE_MIN = (3, 14)
GLIBC_MIN = "2.28"                    # roues de NumPy (manylinux_2_28) : le moteur n'ira pas plus bas de toute façon

# Cibles de la compilation croisée : triple de chaque chaîne, et CMAKE_SYSTEM_PROCESSOR (lu par ggml_get_system_arch)
CIBLES = {
    ("linux", "x64"): {"zig": f"x86_64-linux-gnu.{GLIBC_MIN}", "gcc": "x86_64-linux-gnu", "processeur": "x86_64"},
    ("linux", "arm64"): {"zig": f"aarch64-linux-gnu.{GLIBC_MIN}", "gcc": "aarch64-linux-gnu", "processeur": "aarch64"},
    ("windows", "x64"): {"zig": "x86_64-windows-gnu", "llvm-mingw": "x86_64-w64-mingw32", "gcc": "x86_64-w64-mingw32",
                         "processeur": "AMD64"},
    ("windows", "arm64"): {"zig": "aarch64-windows-gnu", "llvm-mingw": "aarch64-w64-mingw32", "processeur": "ARM64"},
}
CHAINES = ("auto", "native", "zig", "llvm-mingw", "gcc")


class Arret(SystemExit):
    """Arrêt propre, avec un message en français et un code de sortie (2 : outil manquant, 3 : échec)."""

    def __init__(self, message: str, code: int = 2):
        print(f"\n[compiler_ggml] {message}", file=sys.stderr)
        super().__init__(code)


# ------------------------------------------------------------------------------------------------ système, outils

def systeme_courant() -> tuple[str, str]:
    """(système, arch) : darwin | linux | windows, arm64 | x64."""
    s = platform.system().lower()
    m = platform.machine().lower()
    arch = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x64", "amd64": "x64"}.get(m, m)
    return s, arch


def nom_dossier(systeme: str, arch: str) -> str:
    return f"build-{systeme}-{arch}"


def _version_cmake(cmake: str) -> tuple[int, ...] | None:
    try:
        sortie = subprocess.run([cmake, "--version"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"cmake version (\d+)\.(\d+)(?:\.(\d+))?", sortie)
    return tuple(int(x or 0) for x in m.groups()) if m else None


def _candidats_cmake(systeme: str):
    if os.environ.get("LUMEN_CMAKE"):
        yield os.environ["LUMEN_CMAKE"]
    if shutil.which("cmake"):
        yield shutil.which("cmake")
    maison = Path.home()
    motifs = []
    if systeme == "darwin":
        motifs = ["/Applications/CMake.app/Contents/bin/cmake", "/opt/homebrew/bin/cmake", "/usr/local/bin/cmake",
                  str(maison / "Library/Android/sdk/cmake/*/bin/cmake")]
    elif systeme == "linux":
        motifs = ["/usr/bin/cmake", "/usr/local/bin/cmake", str(maison / "Android/Sdk/cmake/*/bin/cmake")]
    elif systeme == "windows":
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        lad = os.environ.get("LOCALAPPDATA", "")
        motifs = [rf"{pf}\CMake\bin\cmake.exe",
                  rf"{pf}\Microsoft Visual Studio\*\*\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
                  rf"{lad}\Android\Sdk\cmake\*\bin\cmake.exe", r"C:\cmake\bin\cmake.exe"]
    for motif in motifs:
        yield from sorted(glob.glob(motif), reverse=True)        # la version la plus récente d'abord


def trouver_cmake(systeme: str) -> tuple[str, tuple[int, ...]]:
    vus = []
    for c in _candidats_cmake(systeme):
        if c in vus or not Path(c).exists():
            continue
        vus.append(c)
        v = _version_cmake(c)
        if v and v[:2] >= CMAKE_MIN:
            return c, v
    raise Arret("CMake introuvable (3.14 ou plus). Rien n'a été installé : installez CMake vous-même, ou donnez son "
                "chemin par LUMEN_CMAKE." + (f" Essayés : {', '.join(vus)}" if vus else ""))


def trouver_ninja(cmake: str) -> str | None:
    """Ninja dans le PATH, ou à côté de CMake (le SDK Android livre les deux)."""
    if shutil.which("ninja"):
        return shutil.which("ninja")
    voisin = Path(cmake).parent / ("ninja.exe" if os.name == "nt" else "ninja")
    return str(voisin) if voisin.exists() else None


def _premiere_ligne(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "?"
    lignes = (p.stdout or p.stderr).strip().splitlines()
    return lignes[0] if lignes else "?"


def trouver_compilateur(systeme: str) -> str:
    """Le compilateur C++ que CMake prendra (CXX, sinon le premier trouvé), et sa première ligne de version."""
    noms = [os.environ["CXX"]] if os.environ.get("CXX") else []
    noms += ["cl", "clang-cl", "clang++", "g++"] if systeme == "windows" else ["c++", "clang++", "g++"]
    for n in noms:
        chemin = shutil.which(n)
        if chemin:
            ligne = _premiere_ligne([chemin, "--version"] if not n.endswith("cl") else [chemin])
            if ligne != "?":
                return f"{chemin} : {ligne}"
    raise Arret("aucun compilateur C/C++ trouvé (c++, clang++, g++ ; cl ou clang-cl sous Windows). Rien n'a été "
                "installé : installez-en un vous-même (Xcode Command Line Tools, build-essential, Visual Studio).")


def prerequis_variante(variante: str, systeme: str) -> str | None:
    """None si la variante peut se compiler ici ; sinon la raison, en français."""
    if (systeme, variante) in PLUS_TARD:
        return PLUS_TARD[(systeme, variante)]
    if variante == "metal":
        if systeme != "darwin":
            return "Metal n'existe que sur macOS"
        if not shutil.which("xcrun"):
            return "xcrun absent (outils de développement d'Apple)"
    elif variante == "vulkan":
        if not (shutil.which("glslc") or (os.environ.get("VULKAN_SDK") and
                                          list(Path(os.environ["VULKAN_SDK"]).glob("**/glslc*")))):
            return "SDK Vulkan absent (glslc introuvable ; VULKAN_SDK non défini)"
    elif variante == "cuda":
        racine = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        if not (shutil.which("nvcc") or (racine and list(Path(racine).glob("bin/nvcc*")))):
            return "boîte à outils CUDA absente (nvcc introuvable)"
    elif variante == "hip":
        racine = os.environ.get("HIP_PATH") or os.environ.get("ROCM_PATH") or "/opt/rocm"
        if not (shutil.which("hipcc") or list(Path(racine).glob("bin/hipcc*"))):
            return "ROCm/HIP absent (hipcc introuvable)"
    return None


# ------------------------------------------------------------------------------------------------ chaînes croisées

EXE = ".exe" if os.name == "nt" else ""


def trouver_zig() -> str | None:
    """zig : LUMEN_ZIG (le programme ou son dossier), le PATH, puis ~/.lumen/outils/zig-*/ (la plus récente)."""
    env = os.environ.get("LUMEN_ZIG", "").strip()
    if env:
        p = Path(env).expanduser()
        p = p / f"zig{EXE}" if p.is_dir() else p
        return str(p) if p.exists() else None
    if shutil.which("zig"):
        return shutil.which("zig")
    trouves = sorted(glob.glob(str(Path.home() / ".lumen" / "outils" / "zig-*" / f"zig{EXE}")), reverse=True)
    return trouves[0] if trouves else None


def trouver_llvm_mingw(triple: str) -> Path | None:
    """Le dossier bin/ de llvm-mingw qui contient <triple>-clang : LUMEN_LLVM_MINGW, le PATH, C:\\llvm-mingw."""
    candidats = []
    if os.environ.get("LUMEN_LLVM_MINGW"):
        candidats.append(Path(os.environ["LUMEN_LLVM_MINGW"]).expanduser() / "bin")
    if shutil.which(f"{triple}-clang"):
        candidats.append(Path(shutil.which(f"{triple}-clang")).parent)
    candidats += [Path(r"C:\llvm-mingw\bin"), Path.home() / ".lumen" / "outils" / "llvm-mingw" / "bin"]
    return next((d for d in candidats if (d / f"{triple}-clang{EXE}").exists()), None)


@dataclass
class Chaine:
    """Une chaîne de compilation croisée : de quoi écrire le fichier de chaîne de CMake (CMAKE_TOOLCHAIN_FILE)."""
    nom: str
    systeme: str
    arch: str
    triple: str
    cc: str = ""
    cxx: str = ""
    ar: str = ""
    ranlib: str = ""
    manque: str = ""                  # vide si la chaîne est complète sur cette machine ; sinon ce qui manque
    version: str = ""
    zig: str = ""                     # pour la chaîne zig : le programme (les relais sont écrits au moment de compiler)
    options: list = field(default_factory=list)

    def decrire(self) -> str:
        quoi = self.version or self.cc
        return f"{self.nom} ({self.triple})" + (f" : {quoi}" if quoi else "")


def chaine_pour(nom: str, systeme: str, arch: str) -> Chaine:
    """La chaîne `nom` pour la cible (systeme, arch) ; .manque dit ce qui manque sur cette machine."""
    cible = CIBLES.get((systeme, arch))
    if cible is None or nom not in cible:
        possibles = ", ".join(k for k in (cible or {}) if k != "processeur") or "aucune"
        raise Arret(f"chaîne « {nom} » impossible pour {systeme}-{arch} (possibles : {possibles})")
    c = Chaine(nom, systeme, arch, cible[nom])
    if nom == "zig":
        z = trouver_zig()
        if os.name == "nt":
            c.manque = "la chaîne zig s'utilise depuis macOS ou Linux (ses relais sont des scripts sh)"
        elif not z:
            c.manque = "zig introuvable (LUMEN_ZIG, PATH, ~/.lumen/outils/zig-*/)"
        else:
            c.zig, c.version = z, f"zig {_premiere_ligne([z, 'version'])}"
    elif nom == "llvm-mingw":
        d = trouver_llvm_mingw(c.triple)
        if not d:
            c.manque = f"{c.triple}-clang introuvable (LUMEN_LLVM_MINGW, PATH, C:\\llvm-mingw)"
        else:
            c.cc, c.cxx = str(d / f"{c.triple}-clang{EXE}"), str(d / f"{c.triple}-clang++{EXE}")
            c.ar, c.ranlib = str(d / f"llvm-ar{EXE}"), str(d / f"llvm-ranlib{EXE}")
            c.version = _premiere_ligne([c.cc, "--version"])
    elif nom == "gcc":
        cc, cxx = shutil.which(f"{c.triple}-gcc"), shutil.which(f"{c.triple}-g++")
        if not (cc and cxx):
            c.manque = f"{c.triple}-g++ introuvable"
        else:
            c.cc, c.cxx = cc, cxx
            c.ar = shutil.which(f"{c.triple}-gcc-ar") or shutil.which(f"{c.triple}-ar") or ""
            c.ranlib = shutil.which(f"{c.triple}-gcc-ranlib") or shutil.which(f"{c.triple}-ranlib") or ""
            c.version = _premiere_ligne([cxx, "--version"])
    # Runtime C++ (et winpthread, libgcc) lié en statique dans chaque DLL : rien d'autre à livrer qu'elles
    if systeme == "windows" and nom in ("llvm-mingw", "gcc"):
        c.options.append("-DGGML_STATIC=ON")
    # zig garde les informations de débogage (DWARF : ×7 sur la taille des .so) : bibliothèques livrées allégées (-s)
    if nom == "zig":
        c.options += ["-DCMAKE_SHARED_LINKER_FLAGS=-s", "-DCMAKE_MODULE_LINKER_FLAGS=-s"]
    return c


def choisir_chaine(nom: str, systeme: str, arch: str, hote: tuple[str, str], a_blanc: bool) -> Chaine | None:
    """None : compilation native (le compilateur de la machine). Sinon la chaîne croisée retenue."""
    croise = (systeme, arch) != hote
    if nom == "native" or (nom == "auto" and not croise):
        if croise:
            raise Arret(f"compilation native impossible : cette machine est {hote[0]}-{hote[1]}, la cible "
                        f"{systeme}-{arch}. Choisissez --chaine zig (conseillé), llvm-mingw ou gcc.")
        return None
    if systeme == "darwin":
        raise Arret("pas de compilation croisée vers macOS : compilez sur un Mac (--chaine native)")
    if nom != "auto":
        c = chaine_pour(nom, systeme, arch)
        if c.manque and not a_blanc:
            raise Arret(f"chaîne {nom} incomplète : {c.manque}. Rien n'a été installé ni téléchargé "
                        f"(« --outils » dit ce qui est déjà là).")
        return c
    essais = [chaine_pour(n, systeme, arch) for n in ("zig", "llvm-mingw", "gcc") if n in CIBLES[(systeme, arch)]]
    for c in essais:
        if not c.manque:
            return c
    if a_blanc:
        return essais[0]
    raise Arret(f"aucune chaîne de compilation croisée pour {systeme}-{arch} sur cette machine : "
                + " ; ".join(f"{c.nom} : {c.manque}" for c in essais)
                + ". Rien n'a été installé ni téléchargé (voir « --outils »).")


# Relais de « zig cc » : ggml passe -march=armv8.2-a+dotprod… (clang) ; zig veut son nom de processeur, -mcpu=generic+…
RELAIS_ZIG = r'''# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# ÉCRIT par moteur/outils/compiler_ggml.py : relais entre CMake et « zig cc / zig c++ ». Usage : relais.py ZIG OUTIL CIBLE ARGS…
import os, re, sys
zig, outil, cible, args = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
NOMS = {"fp16": "fullfp16", "crypto": "aes+sha2"}

def mcpu(valeur):
    base, *ext = valeur.split("+")
    m = re.fullmatch(r"armv(\d+)(?:\.(\d+))?-a", base)
    if not m:
        return None
    morceaux = ["generic", "v%s%sa" % (m.group(1), "_" + m.group(2) if m.group(2) else "")]
    for e in ext:
        if e.startswith("no"):
            morceaux.append("-" + NOMS.get(e[2:], e[2:]))
        else:
            morceaux.append("+" + NOMS.get(e, e))
    return "-mcpu=" + morceaux[0] + "+" + morceaux[1] + "".join(morceaux[2:])

def lieur(a):
    # Versions d'image PE que CMake met sur les DLL : sans effet, et pas toutes connues de zig
    morceaux = a[4:].split(",")
    garde, i = [], 0
    while i < len(morceaux):
        if morceaux[i] in ("--major-image-version", "--minor-image-version"):
            i += 2
            continue
        garde.append(morceaux[i])
        i += 1
    return ("-Wl," + ",".join(garde)) if garde else None

# Windows : ggml exporte son API par « visibility » sous MinGW, pas par dllexport ; lld exporte alors TOUS les symboles
# de la DLL, y compris ceux du démarrage C de zig (dllcrt2.obj : atexit, _CRT_INIT…), de libunwind et de libc++. Une
# DLL liée ensuite à libggml-base.dll.a y prendrait atexit en double (« duplicate symbol »). Donc : premier lien,
# lecture de la table d'exportation, puis second lien avec un .def sans ces symboles d'exécution.
EXECUTION = re.compile(r"^(atexit|_CRT_INIT|DllMain|_?DllMainCRTStartup|__mingw_|__unw_|unw_|_Unwind_|__cxa_|__gxx_|"
                       r"__emutls|_+chkstk|_ZN?K?St|_ZT[VIS]N?K?St|_ZZN?K?St|_Zn[wa]|_Zd[la])")

def exports_pe(chemin):
    import struct
    d = open(chemin, "rb").read()
    pe = struct.unpack_from("<I", d, 0x3C)[0]
    nsec, taille_opt = struct.unpack_from("<H", d, pe + 6)[0], struct.unpack_from("<H", d, pe + 20)[0]
    opt = pe + 24
    rva_exp = struct.unpack_from("<I", d, opt + 112)[0]
    secs = [struct.unpack_from("<8sIIIIIIHHI", d, opt + taille_opt + i * 40) for i in range(nsec)]
    def section(rva):
        for s in secs:
            if s[2] <= rva < s[2] + max(s[1], s[3]):
                return s
    def dec(rva):
        s = section(rva)
        return rva - s[2] + s[4]
    if not rva_exp:
        return []
    e = dec(rva_exp)
    nfonc, nnoms, a_fonc, a_noms, a_ord = struct.unpack_from("<IIIII", d, e + 20)
    sortie = []
    for i in range(nnoms):
        o = dec(struct.unpack_from("<I", d, dec(a_noms) + 4 * i)[0])
        nom = d[o:d.index(b"\0", o)].decode()
        rva = struct.unpack_from("<I", d, dec(a_fonc) + 4 * struct.unpack_from("<H", d, dec(a_ord) + 2 * i)[0])[0]
        s = section(rva)
        sortie.append((nom, not (s and s[9] & 0x20000000)))        # hors d'une section exécutable : une donnée
    return sortie

sortie = []
for a in args:
    if a.startswith("-march=") and cible.startswith("aarch64"):
        a = mcpu(a[7:]) or a
    elif a.startswith("-Wl,") and "image-version" in a:
        a = lieur(a)
    if a:
        sortie.append(a)
cmd = [zig, outil, "-target", cible] + sortie
if "windows" not in cible or "-shared" not in sortie or "-o" not in sortie:
    os.execv(zig, cmd)
import subprocess
dll = sortie[sortie.index("-o") + 1]
code = subprocess.run(cmd).returncode
if code:
    sys.exit(code)
noms = exports_pe(dll)
gardes = [(n, donnee) for n, donnee in noms if not EXECUTION.match(n)]
if len(gardes) == len(noms):
    sys.exit(0)
fichier_def = os.path.splitext(dll)[0] + ".exports.def"
with open(fichier_def, "w") as f:
    f.write("EXPORTS\n" + "".join("    %s%s\n" % (n, " DATA" if donnee else "") for n, donnee in gardes))
sys.exit(subprocess.run(cmd + [fichier_def]).returncode)
'''


def preparer_chaine(c: Chaine, dossier: Path) -> Path:
    """Écrit le fichier de chaîne de CMake (et, pour zig, les relais) dans `dossier` ; rend son chemin."""
    dossier.mkdir(parents=True, exist_ok=True)
    if c.nom == "zig":
        relais = dossier / "relais.py"
        relais.write_text(RELAIS_ZIG, encoding="utf-8")
        for outil, commande in (("cc", f'"{sys.executable}" -I -S "{relais}" "{c.zig}" cc "{c.triple}" "$@"'),
                                ("c++", f'"{sys.executable}" -I -S "{relais}" "{c.zig}" c++ "{c.triple}" "$@"'),
                                ("ar", f'"{c.zig}" ar "$@"'), ("ranlib", f'"{c.zig}" ranlib "$@"')):
            f = dossier / outil
            f.write_text(f"#!/bin/sh\n# Écrit par moteur/outils/compiler_ggml.py (chaîne zig, {c.triple})\n"
                         f"exec {commande}\n", encoding="utf-8")
            f.chmod(0o755)
        c.cc, c.cxx, c.ar, c.ranlib = (str(dossier / n) for n in ("cc", "c++", "ar", "ranlib"))
    fichier = dossier / "chaine.cmake"
    fichier.write_text(texte_chaine(c), encoding="utf-8")
    return fichier


def texte_chaine(c: Chaine) -> str:
    cmake_nom = {"linux": "Linux", "windows": "Windows"}[c.systeme]
    proc = CIBLES[(c.systeme, c.arch)]["processeur"]
    lignes = [f"# Écrit par moteur/outils/compiler_ggml.py : chaîne « {c.nom} », cible {c.triple}. Ne pas modifier.",
              f"set(CMAKE_SYSTEM_NAME {cmake_nom})", f"set(CMAKE_SYSTEM_PROCESSOR {proc})",
              f'set(CMAKE_C_COMPILER "{Path(c.cc or "<cc>").as_posix()}")',
              f'set(CMAKE_CXX_COMPILER "{Path(c.cxx or "<c++>").as_posix()}")']
    if c.ar:
        lignes.append(f'set(CMAKE_AR "{Path(c.ar).as_posix()}" CACHE FILEPATH "archiveur")')
    if c.ranlib:
        lignes.append(f'set(CMAKE_RANLIB "{Path(c.ranlib).as_posix()}" CACHE FILEPATH "ranlib")')
    # Rien de la machine qui compile (Homebrew, /usr/lib…) ne doit entrer dans les bibliothèques de la cible
    lignes += ["set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)", "set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)",
               "set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)", "set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)"]
    return "\n".join(lignes) + "\n"


# ------------------------------------------------------------------------------------------------ dépendances

def _cstr(data: bytes, debut: int) -> str:
    fin = data.find(b"\0", debut)
    return data[debut:fin if fin >= 0 else len(data)].decode("ascii", "replace")


def _dependances_elf(data: bytes) -> dict:
    """DT_NEEDED et versions demandées (GLIBC_2.x, GLIBCXX_3.4.x…) d'un ELF 64 bits petit-boutiste."""
    if data[4] != 2 or data[5] != 1:
        return {"format": "ELF (pas 64 bits petit-boutiste : non lu)"}
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    necessaires, versions = [], {}
    for _nom, typ, _fl, _ad, off, taille, lien, info, _al, _es in sections:
        chaines = sections[lien][4] if lien < len(sections) else 0
        if typ == 6:                                            # SHT_DYNAMIC
            for j in range(0, taille, 16):
                tag, val = struct.unpack_from("<qQ", data, off + j)
                if tag == 0:
                    break
                if tag == 1:                                    # DT_NEEDED
                    necessaires.append(_cstr(data, chaines + val))
        elif typ == 0x6FFFFFFE:                                 # SHT_GNU_verneed
            p = off
            for _ in range(info):
                _v, cnt, _f, aux, suiv = struct.unpack_from("<HHIII", data, p)
                q = p + aux
                for _ in range(cnt):
                    _h, _fl2, _o, nom, suiv_aux = struct.unpack_from("<IHHII", data, q)
                    m = re.fullmatch(r"([A-Z]+)_(\d+(?:\.\d+)*)", _cstr(data, chaines + nom))
                    if m:
                        v = tuple(int(x) for x in m.group(2).split("."))
                        if v > versions.get(m.group(1), ()):
                            versions[m.group(1)] = v
                    q += suiv_aux
                    if not suiv_aux:
                        break
                p += suiv
                if not suiv:
                    break
    return {"format": "ELF", "necessaires": necessaires,
            "versions": {k: ".".join(map(str, v)) for k, v in sorted(versions.items())}}


def _dependances_pe(data: bytes) -> dict:
    """DLL importées par un PE32+ (table des importations)."""
    pe, = struct.unpack_from("<I", data, 0x3C)
    if data[pe:pe + 4] != b"PE\0\0":
        return {"format": "PE (en-tête illisible)"}
    machine, nsec = struct.unpack_from("<HH", data, pe + 4)
    taille_opt, = struct.unpack_from("<H", data, pe + 20)
    opt = pe + 24
    if struct.unpack_from("<H", data, opt)[0] != 0x20B:
        return {"format": "PE (pas PE32+ : non lu)"}
    rva_imp, _taille = struct.unpack_from("<II", data, opt + 112 + 8)
    secs = [struct.unpack_from("<8sIIII", data, opt + taille_opt + i * 40) for i in range(nsec)]

    def decalage(rva: int) -> int | None:
        for _n, vtaille, va, brute, ptr in secs:
            if va <= rva < va + max(vtaille, brute):
                return rva - va + ptr
        return None

    dlls, p = [], decalage(rva_imp) if rva_imp else None
    while p is not None and p + 20 <= len(data):
        oft, _t, _f, nom, ft = struct.unpack_from("<IIIII", data, p)
        if not (oft or nom or ft):
            break
        o = decalage(nom)
        if o is not None:
            dlls.append(_cstr(data, o))
        p += 20
    return {"format": "PE", "machine": {0x8664: "x64", 0xAA64: "arm64"}.get(machine, hex(machine)),
            "necessaires": dlls}


def dependances(p: Path) -> dict:
    """Ce dont dépend une bibliothèque compilée (ELF : DT_NEEDED et versions de glibc ; PE : DLL importées)."""
    data = p.read_bytes()
    try:
        if data[:4] == b"\x7fELF":
            return _dependances_elf(data)
        if data[:2] == b"MZ":
            return _dependances_pe(data)
    except (struct.error, IndexError) as e:
        return {"format": f"illisible ({e})"}
    return {"format": "Mach-O" if data[:4] in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe") else "inconnu"}


SYSTEME_LINUX = re.compile(r"^(libc\.so|libm\.so|libpthread\.so|libdl\.so|librt\.so|ld-linux|libggml)")
SYSTEME_WINDOWS = re.compile(r"^(api-ms-win-|kernel32|advapi32|ucrtbase|msvcrt|bcrypt|ntdll|user32|ws2_32|ole32|"
                             r"shell32|ggml)", re.I)


def alertes(dep: dict) -> list[str]:
    """Ce qui empêcherait la bibliothèque de se charger sur un PC ordinaire, en français."""
    sortie = []
    if dep.get("format") == "ELF":
        glibc = dep.get("versions", {}).get("GLIBC")
        if glibc and tuple(map(int, glibc.split("."))) > tuple(map(int, GLIBC_MIN.split("."))):
            sortie.append(f"demande glibc {glibc} (plus que {GLIBC_MIN} : ne se chargera pas sur les distributions "
                          f"plus anciennes)")
        sortie += [f"dépend de {n} (à lier en statique)" for n in dep.get("necessaires", [])
                   if not SYSTEME_LINUX.match(n)]
    elif dep.get("format") == "PE":
        sortie += [f"dépend de {n} (absente d'un Windows ordinaire : à lier en statique)"
                   for n in dep.get("necessaires", []) if not SYSTEME_WINDOWS.match(n)]
    return sortie


# ------------------------------------------------------------------------------------------------ copie figée

def lire_version() -> dict:
    """Paires « clé = valeur » de moteur/ggml/VERSION.txt (les lignes qui commencent par # sont des commentaires)."""
    info = {}
    if FICHIER_VERSION.exists():
        for ligne in FICHIER_VERSION.read_text(encoding="utf-8").splitlines():
            if "=" in ligne and not ligne.lstrip().startswith("#"):
                cle, _, valeur = ligne.partition("=")
                info[cle.strip()] = valeur.strip()
    return info


def _sha256(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for morceau in iter(lambda: f.read(1 << 20), b""):
            h.update(morceau)
    return h.hexdigest()


def empreinte_copie(racine: Path = GGML) -> tuple[str, int, int]:
    """Empreinte de la copie de ggml : SHA-256 de la liste triée « sha256  chemin » de chaque fichier d'amont (chemins
    relatifs, séparateur /). Rend (empreinte, nombre de fichiers, octets)."""
    lignes, n, octets = [], 0, 0
    for nom in AMONT:
        p = racine / nom
        fichiers = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
        for f in fichiers:
            rel = f.relative_to(racine).as_posix()
            lignes.append(f"{_sha256(f)}  {rel}\n")
            n += 1
            octets += f.stat().st_size
    lignes.sort(key=lambda l: l.split("  ", 1)[1])
    return hashlib.sha256("".join(lignes).encode("utf-8")).hexdigest(), n, octets


def verifier_copie(accepter: bool) -> dict:
    info = lire_version()
    if not info.get("commit"):
        raise Arret(f"{FICHIER_VERSION} absent ou incomplet : la copie figée de ggml n'est pas en place")
    attendue = info.get("empreinte_arbre", "")
    obtenue, n, _ = empreinte_copie()
    if attendue and obtenue != attendue and not accepter:
        raise Arret(f"la copie de ggml a changé depuis {info.get('etiquette', info['commit'][:12])} "
                    f"(empreinte {obtenue[:16]}… au lieu de {attendue[:16]}…, {n} fichiers). Le code de ggml reste "
                    f"tel quel : un correctif va dans {CORRECTIFS.relative_to(MOTEUR)}/. --accepter-modifs pour "
                    f"passer outre.", 3)
    if list(CORRECTIFS.glob("*.patch")):
        raise Arret(f"des correctifs sont présents dans {CORRECTIFS} : leur application n'est pas encore écrite "
                    f"(aucun n'est nécessaire au lot S3)", 3)
    return info


# ------------------------------------------------------------------------------------------------ commandes CMake

def options_cmake(variante: str, systeme: str, arch: str, ninja: str | None, macos_min: str,
                  chaine: Chaine | None = None, fichier_chaine: Path | None = None,
                  runtime_statique: bool = True) -> list[str]:
    opts = list(COMMUNES)
    propres = list(OPTIONS_VARIANTE[variante])
    if variante == "cpu" and (systeme, arch) == ("windows", "arm64"):
        # ggml : « Unsupported ARM target OS » avec GGML_CPU_ALL_VARIANTS sous Windows ; un module unique, ggml-cpu.dll
        propres = ["-DGGML_CPU=ON", "-DGGML_CPU_ALL_VARIANTS=OFF", f"-DGGML_CPU_ARM_ARCH={WINDOWS_ARM64_ARCH}"]
    eteints = [b for b in TOUS_BACKENDS if f"-DGGML_{b}=ON" not in propres]
    opts += [f"-DGGML_{b}=OFF" for b in eteints]
    opts += propres
    if chaine is not None:
        opts.append(f"-DCMAKE_TOOLCHAIN_FILE={(fichier_chaine or Path('<chaine.cmake>')).as_posix()}")
        opts += chaine.options
    if systeme == "darwin":
        # Les modules trouvent libggml-base à côté d'eux, où qu'on range le dossier
        opts += ["-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=@loader_path",
                 f"-DCMAKE_OSX_DEPLOYMENT_TARGET={macos_min}", f"-DCMAKE_OSX_ARCHITECTURES={arch}"]
    elif systeme == "linux":
        opts += ["-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN"]
        # libstdc++ et libgcc dans chaque bibliothèque : aucune exigence de version sur ceux de la distribution
        # (zig lie déjà sa libc++ en statique)
        if chaine is None or chaine.nom == "gcc":
            drapeaux = ("-static-libstdc++ -static-libgcc " if runtime_statique else "") + "-s"   # -s : sans symboles de débogage
            opts += [f"-DCMAKE_SHARED_LINKER_FLAGS={drapeaux}", f"-DCMAKE_MODULE_LINKER_FLAGS={drapeaux}"]
    elif systeme == "windows" and chaine is None:
        # MSVC ne compile pas les variantes ARM de ggml : clang obligatoire sur ARM64, préféré sur x64 s'il est là
        if arch == "arm64" or shutil.which("clang"):
            opts += ["-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++"]
        if not ninja:
            opts += ["-A", "ARM64" if arch == "arm64" else "x64"]
    if ninja:
        opts = ["-G", "Ninja"] + opts
        if not shutil.which("ninja"):
            opts.append(f"-DCMAKE_MAKE_PROGRAM={ninja}")
    return opts


def _priorite(nice: int):
    """Fonction de démarrage du sous-processus (POSIX) : priorité abaissée de `nice`."""
    if os.name == "nt" or nice <= 0:
        return None
    return lambda: os.nice(nice)


def _lancer(cmd: list[str], *, nice: int, env: dict, journal: Path) -> None:
    print("  $ " + " ".join(cmd), flush=True)
    kw = {}
    if os.name == "nt" and nice > 0:
        kw["creationflags"] = subprocess.IDLE_PRIORITY_CLASS if nice >= 15 else subprocess.BELOW_NORMAL_PRIORITY_CLASS
    with open(journal, "a", encoding="utf-8") as j:
        j.write("$ " + " ".join(cmd) + "\n")
        j.flush()
        p = subprocess.run(cmd, stdout=j, stderr=subprocess.STDOUT, env=env, preexec_fn=_priorite(nice), **kw)
    if p.returncode != 0:
        fin = journal.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        print("\n".join("    | " + l for l in fin), file=sys.stderr)
        raise Arret(f"échec de « {Path(cmd[0]).name} {cmd[1]} » (code {p.returncode}) ; journal complet : {journal}", 3)


EXTENSIONS = (".dylib", ".so", ".dll")


def _est_bibliotheque(p: Path) -> bool:
    nom = p.name
    return nom.startswith(("libggml", "ggml")) and (nom.endswith(EXTENSIONS) or re.search(r"\.so\.\d", nom) or
                                                     re.search(r"\.\d+(\.\d+)*\.dylib$", nom) is not None)


def artefacts(arbre: Path, variante: str) -> list[Path]:
    """Bibliothèques produites par une compilation : bin/ (modules, DLL) et src/ (libggml-base, libggml)."""
    vus = []
    for sous in ("bin", "src"):
        d = arbre / sous
        if d.exists():
            vus += [p for p in d.rglob("*") if (p.is_file() or p.is_symlink()) and _est_bibliotheque(p)]
    if variante != "cpu":            # une compilation de carte graphique ne rend que son backend
        vus = [p for p in vus if p.name.startswith(("libggml-" + variante, "ggml-" + variante))]
    return sorted(set(vus))


def copier_artefacts(fichiers: list[Path], sortie: Path) -> list[str]:
    sortie.mkdir(parents=True, exist_ok=True)
    noms = []
    for f in fichiers:
        cible = sortie / f.name
        if cible.is_symlink() or cible.exists():
            cible.unlink()
        if f.is_symlink():
            os.symlink(os.readlink(f), cible)          # libggml-base.dylib → libggml-base.1.dylib, comme CMake
        else:
            shutil.copy2(f, cible)
        noms.append(f.name)
    return noms


def ecrire_empreintes(sortie: Path) -> dict:
    fichiers = {}
    for p in sorted(sortie.iterdir()):
        if p.is_file() and not p.is_symlink() and _est_bibliotheque(p):
            fichiers[p.name] = {"octets": p.stat().st_size, "sha256": _sha256(p), "dependances": dependances(p)}
    liens = {p.name: os.readlink(p) for p in sorted(sortie.iterdir()) if p.is_symlink()}
    (sortie / "SHA256SUMS").write_text("".join(f"{v['sha256']}  {n}\n" for n, v in fichiers.items()),
                                       encoding="utf-8")
    return {"fichiers": fichiers, "liens": liens}


def afficher_dependances(sortie: Path) -> int:
    """Résumé des dépendances de chaque bibliothèque, et les alertes ; rend le nombre d'alertes."""
    n = 0
    for p in sorted(sortie.iterdir()):
        if not (p.is_file() and not p.is_symlink() and _est_bibliotheque(p)):
            continue
        dep = dependances(p)
        if dep.get("format") in ("ELF", "PE"):
            versions = ", ".join(f"{k} {v}" for k, v in dep.get("versions", {}).items() if k in ("GLIBC", "GLIBCXX"))
            print(f"    {p.name} : {', '.join(dep.get('necessaires', [])) or '—'}{f' ; {versions}' if versions else ''}")
        for a in alertes(dep):
            print(f"      ! {a}")
            n += 1
    return n


def verifier_empreintes(sortie: Path) -> bool:
    sommes = sortie / "SHA256SUMS"
    if not sommes.exists():
        print(f"{sommes} absent")
        return False
    bon = True
    for ligne in sommes.read_text(encoding="utf-8").splitlines():
        sha, _, nom = ligne.partition("  ")
        p = sortie / nom
        ok = p.exists() and _sha256(p) == sha
        bon &= ok
        print(f"  {'ok  ' if ok else 'FAUX'}  {nom}")
    return bon


# ------------------------------------------------------------------------------------------------ inventaire

def inventaire(hote: tuple[str, str]) -> int:
    """Ce qui est déjà sur la machine pour compiler ggml, et ce qui manque, par cible (n'installe rien)."""
    print(f"Machine : {hote[0]}-{hote[1]}. Rien n'est installé ni téléchargé.\n")
    try:
        cmake, v = trouver_cmake(hote[0])
        ninja = trouver_ninja(cmake)
        print(f"  CMake        {'.'.join(map(str, v))}  {cmake}")
        print(f"  Ninja        {_premiere_ligne([ninja, '--version']) + '  ' + ninja if ninja else 'absent (CMake prendra make)'}")
    except Arret:
        print("  CMake        absent : rien ne peut se compiler ici")
        cmake = None
    try:
        print(f"  natif        {trouver_compilateur(hote[0])}")
    except Arret:
        print("  natif        aucun compilateur C/C++")
    z = trouver_zig()
    print(f"  zig          {_premiere_ligne([z, 'version']) + '  ' + z if z else 'absent (LUMEN_ZIG, PATH, ~/.lumen/outils/zig-*/)'}")
    for triple in ("x86_64-w64-mingw32", "aarch64-w64-mingw32"):
        d = trouver_llvm_mingw(triple)
        print(f"  llvm-mingw   {triple} : {d if d else 'absent'}")
    for triple in ("x86_64-linux-gnu", "aarch64-linux-gnu", "x86_64-w64-mingw32"):
        g = shutil.which(f"{triple}-g++")
        print(f"  gcc croisé   {triple}-g++ : {g or 'absent'}")
    ndk = sorted(glob.glob(str(Path.home() / "Library/Android/sdk/ndk/*/toolchains/llvm/prebuilt/*/bin/clang")) +
                 glob.glob(str(Path.home() / "Android/Sdk/ndk/*/toolchains/llvm/prebuilt/*/bin/clang")), reverse=True)
    if ndk:
        print(f"  NDK Android  {_premiere_ligne([ndk[0], '--version'])[:60]}… : clang et lld savent produire de l'ELF et du "
              f"PE, mais sans glibc ni mingw-w64 pour la cible : non utilisé")
    print("\nCibles :")
    for (s, a) in [("darwin", "arm64"), ("linux", "x64"), ("linux", "arm64"), ("windows", "x64"), ("windows", "arm64")]:
        if (s, a) == hote:
            print(f"  {s + '-' + a:14} possible (native)" if cmake else f"  {s + '-' + a:14} impossible (CMake absent)")
            continue
        if s == "darwin":
            print(f"  {s + '-' + a:14} seulement sur un Mac")
            continue
        essais = [chaine_pour(n, s, a) for n in ("zig", "llvm-mingw", "gcc") if n in CIBLES[(s, a)]]
        bonne = next((c for c in essais if not c.manque), None)
        if bonne and cmake:
            print(f"  {s + '-' + a:14} possible : --chaine {bonne.nom}")
        else:
            print(f"  {s + '-' + a:14} impossible ici : il manque " + " ou ".join(c.nom for c in essais))
    return 0


# ------------------------------------------------------------------------------------------------ programme

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compile la copie figée de ggml (moteur/ggml) pour le moteur de Lumen.")
    ap.add_argument("--variante", action="append", choices=sorted(OPTIONS_VARIANTE),
                    help="variante à compiler (répétable) ; défaut : cpu, et metal sur Mac")
    ap.add_argument("--taches", type=int, default=4, help="tâches de compilation en parallèle (défaut : 4)")
    ap.add_argument("--nice", type=int, default=19, help="priorité abaissée des compilateurs (défaut : 19)")
    ap.add_argument("--systeme", help="système-arch visé (darwin-arm64, linux-x64, linux-arm64, windows-x64, "
                                      "windows-arm64) ; une autre cible que la machine demande une --chaine croisée")
    ap.add_argument("--chaine", choices=CHAINES, default="auto", help="chaîne de compilation (défaut : auto)")
    ap.add_argument("--runtime-dynamique", action="store_true",
                    help="Linux : ne pas lier libstdc++ et libgcc en statique")
    ap.add_argument("--a-blanc", action="store_true", help="affiche la chaîne et les commandes, sans rien lancer")
    ap.add_argument("--outils", action="store_true", help="ce qui est déjà sur la machine pour compiler, par cible")
    ap.add_argument("--propre", action="store_true", help="efface l'arbre de travail de chaque variante d'abord")
    ap.add_argument("--macos-min", default=MACOS_MIN, help=f"version minimale de macOS visée (défaut : {MACOS_MIN})")
    ap.add_argument("--verifier", action="store_true", help="revérifie les SHA-256 du dossier build-* de ce système")
    ap.add_argument("--empreinte", action="store_true", help="affiche l'empreinte de la copie de ggml")
    ap.add_argument("--accepter-modifs", action="store_true", help="compile même si la copie de ggml a changé")
    a = ap.parse_args(argv)

    hote = systeme_courant()
    systeme, arch = hote
    if a.systeme:
        systeme, _, arch = a.systeme.partition("-")
    if systeme not in VARIANTES or arch not in ("arm64", "x64"):
        raise Arret(f"cible {systeme}-{arch} non prise en charge (darwin-arm64, linux-x64, linux-arm64, windows-x64, "
                    f"windows-arm64)")
    sortie = GGML / nom_dossier(systeme, arch)

    if a.outils:
        return inventaire(hote)
    if a.empreinte:
        e, n, octets = empreinte_copie()
        print(f"empreinte_arbre = {e}   ({n} fichiers, {octets} octets)")
        return 0
    if a.verifier:
        bon = verifier_empreintes(sortie)
        if sortie.exists() and systeme in ("linux", "windows"):
            print("dépendances :")
            afficher_dependances(sortie)
        return 0 if bon else 3

    info = verifier_copie(a.accepter_modifs)
    variantes = a.variante or list(PAR_DEFAUT[systeme])
    for v in variantes:
        if v not in VARIANTES[systeme]:
            raise Arret(f"variante {v} impossible sur {systeme} (possibles : {', '.join(VARIANTES[systeme])})")
    chaine = choisir_chaine(a.chaine, systeme, arch, hote, a.a_blanc)
    travail = GGML / "travail" / f"{systeme}-{arch}"
    print(f"ggml {info.get('etiquette', '?')} ({info['commit'][:12]}) → {sortie.relative_to(MOTEUR)}")
    print(f"variantes : {', '.join(variantes)} ; {a.taches} tâches, nice {a.nice}")
    print(f"chaîne : {'native (compilateur de la machine)' if chaine is None else chaine.decrire()}"
          + (f" — INCOMPLÈTE ICI : {chaine.manque}" if chaine is not None and chaine.manque else ""))

    if a.a_blanc:
        fichier = (travail / f"chaine-{chaine.nom}" / "chaine.cmake") if chaine else None
        if chaine is not None:
            print(f"\n[fichier de chaîne : {fichier.relative_to(MOTEUR).as_posix()}]")
            print("".join("  " + l + "\n" for l in texte_chaine(chaine).splitlines()), end="")
            if chaine.nom == "zig":
                print("  (relais cc, c++, ar, ranlib à côté : « zig cc -target "
                      f"{chaine.triple} », -march=armv… traduit en -mcpu=generic+…)")
        for v in variantes:
            arbre = travail / v
            print(f"\n[{v}]")
            print("  cmake -S ggml -B " + arbre.relative_to(MOTEUR).as_posix() + " " +
                  " ".join(options_cmake(v, systeme, arch, "ninja", a.macos_min, chaine, fichier,
                                         not a.runtime_dynamique)))
            print(f"  cmake --build {arbre.relative_to(MOTEUR).as_posix()} --config Release --parallel {a.taches}")
        return 0

    cmake, version_cmake = trouver_cmake(hote[0])
    ninja = trouver_ninja(cmake)
    fichier_chaine = None
    if chaine is None:
        compilateur = trouver_compilateur(systeme)
    else:
        fichier_chaine = preparer_chaine(chaine, travail / f"chaine-{chaine.nom}")
        compilateur = chaine.decrire()
    print(f"CMake {'.'.join(map(str, version_cmake))} ({cmake}) ; générateur {'Ninja' if ninja else 'par défaut'}")
    print(f"compilateur : {compilateur}")

    env = dict(os.environ)
    # Sans cela, CMake lirait le commit du dépôt de Lumen (moteur/ggml n'est pas un dépôt git à lui) et ggml_commit()
    # rendrait un commit faux : il rendra « unknown », et le vrai commit est dans VERSION.txt et compilation.json.
    env["GIT_CEILING_DIRECTORIES"] = str(GGML.parent)

    journal_json = sortie / "compilation.json"
    ancien = json.loads(journal_json.read_text(encoding="utf-8")) if journal_json.exists() else {}
    bilan = {"ggml": {k: info.get(k) for k in ("depot", "etiquette", "commit", "date", "archive_sha256",
                                               "empreinte_arbre")},
             "systeme": f"{systeme}-{arch}", "cmake": ".".join(map(str, version_cmake)), "compilateur": compilateur,
             "chaine": "native" if chaine is None else {"nom": chaine.nom, "cible": chaine.triple,
                                                        "hote": f"{hote[0]}-{hote[1]}"},
             "variantes": dict(ancien.get("variantes", {}))}
    echecs = []
    for v in variantes:
        raison = prerequis_variante(v, systeme)
        if raison:
            print(f"\n[{v}] ignorée : {raison}. Rien n'a été installé.")
            echecs.append(f"{v} ({raison})")
            continue
        arbre = travail / v
        if a.propre and arbre.exists():
            shutil.rmtree(arbre)
        arbre.mkdir(parents=True, exist_ok=True)
        journal = arbre / "journal.txt"
        journal.write_text(f"# {datetime.now(timezone.utc).isoformat()} variante {v}\n", encoding="utf-8")
        print(f"\n[{v}] journal : {journal.relative_to(MOTEUR)}")
        opts = options_cmake(v, systeme, arch, ninja, a.macos_min, chaine, fichier_chaine, not a.runtime_dynamique)
        debut = time.monotonic()
        _lancer([cmake, "-S", str(GGML), "-B", str(arbre)] + opts, nice=a.nice, env=env, journal=journal)
        _lancer([cmake, "--build", str(arbre), "--config", "Release", "--parallel", str(a.taches)],
                nice=a.nice, env=env, journal=journal)
        duree = time.monotonic() - debut
        produits = artefacts(arbre, v)
        if not produits:
            raise Arret(f"[{v}] compilation terminée mais aucune bibliothèque trouvée dans {arbre}", 3)
        noms = copier_artefacts(produits, sortie)
        bilan["variantes"][v] = {"options": opts, "fichiers": noms, "duree_s": round(duree, 1),
                                 "date": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        print(f"[{v}] {duree:.0f} s : {', '.join(noms)}")

    if bilan["variantes"]:
        bilan.update(ecrire_empreintes(sortie))
        journal_json.write_text(json.dumps(bilan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n{len(bilan['fichiers'])} bibliothèques dans {sortie.relative_to(MOTEUR)} (SHA256SUMS, "
              f"compilation.json)")
        if systeme in ("linux", "windows"):
            print("dépendances :")
            if afficher_dependances(sortie):
                print("  (alertes ci-dessus : ces bibliothèques ne se chargeraient pas partout ; à corriger avant de "
                      "les livrer)", file=sys.stderr)
    if echecs:
        print(f"variantes non compilées : {'; '.join(echecs)}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
