# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Contrôle de l'installation du moteur de Lumen, sans rien modifier ni démarrer (lot P1, docs/multiplateforme.md § 11).
Lancé avec le Python de moteur/.venv, depuis n'importe quel dossier, par install.sh (moteur_linux), install.ps1
(Install-MoteurWindows) et scripts/doctor.mjs :

  python outils/controle_installation.py --exigences requirements-linux.txt   paquets aux versions figées ?
  python outils/controle_installation.py --ggml                               bibliothèques de calcul ggml
  … --json   tout en JSON (scripts/doctor.mjs) ; sans --json : une phrase en français par contrôle demandé

--exigences : chaque ligne « nom==version » du fichier (chemin relatif : à moteur/) comparée à la version installée.
--ggml      : le dossier moteur/ggml/build-<système>-<arch>/ (ou LUMEN_GGML_LIB) ; chaque fichier de son SHA256SUMS
              vérifié ; la bibliothèque chargée sur le PROCESSEUR seulement (jamais une carte graphique), et la variante
              processeur retenue : celle au meilleur score sur ce processeur, comme le fera le moteur
              (lumen_moteur/calcul/ggml/_lib.py, Ggml.backend).

Codes de sortie : 0 tout va bien ; 1 paquets absents ou pas aux bonnes versions ; 2 ggml pas encore livré pour ce
système ; 3 ggml abîmé (empreinte fausse) ou pas chargeable. Avec plusieurs contrôles, le code le plus grave.
N'importe ni MLX ni le reste du moteur : importlib.metadata, hashlib, et lumen_moteur.calcul.ggml._lib (ctypes).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import re
import sys
from pathlib import Path

MOTEUR = Path(__file__).resolve().parent.parent
if str(MOTEUR) not in sys.path:
    sys.path.insert(0, str(MOTEUR))

# Ce que chaque variante processeur de ggml demande au processeur (noms de GGML_CPU_ALL_VARIANTS, src/CMakeLists.txt)
VARIANTES = {
    "x64": "x86-64 de base", "sse42": "SSE4.2", "sandybridge": "AVX", "ivybridge": "AVX et F16C",
    "piledriver": "AVX et FMA", "haswell": "AVX2", "skylakex": "AVX-512", "cannonlake": "AVX-512 VBMI",
    "cascadelake": "AVX-512 VNNI", "icelake": "AVX-512 VBMI et VNNI", "cooperlake": "AVX-512 BF16",
    "zen4": "AVX-512 BF16", "alderlake": "AVX2 et AVX-VNNI", "sapphirerapids": "AMX",
    "armv8.0_1": "NEON", "armv8.2_1": "NEON et dotprod", "armv8.2_2": "dotprod et FP16", "armv8.2_3": "SVE",
    "armv8.6_1": "SVE et i8mm", "armv8.6_2": "SVE2 et i8mm", "armv9.2_1": "SME", "armv9.2_2": "SVE2 et SME",
    "apple_m1": "puce Apple M1", "apple_m2_m3": "puce Apple M2 ou M3", "apple_m4": "puce Apple M4 ou plus récente",
}


def _sha256(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for morceau in iter(lambda: f.read(1 << 20), b""):
            h.update(morceau)
    return h.hexdigest()


def _version(nom: str) -> str | None:
    try:
        return md.version(nom)
    except md.PackageNotFoundError:
        return None


# ------------------------------------------------------------------------------------------------ paquets

def controle_exigences(fichier: Path) -> dict:
    """Écarts entre les versions figées de `fichier` et celles installées ; phrase en clair."""
    ecarts = []
    if not fichier.is_file():
        ecarts.append(f"{fichier.name} introuvable")
    else:
        for ligne in fichier.read_text(encoding="utf-8").splitlines():
            ligne = ligne.split("#")[0].strip()
            if not ligne:
                continue
            nom, _, voulue = (x.strip() for x in ligne.partition("=="))
            a = _version(nom)
            if a != voulue:
                ecarts.append(f"{nom} {a or 'absent'} au lieu de {voulue}")
    calcul = f"MLX {_version('mlx')}" if _version("mlx") else f"NumPy {_version('numpy') or 'absent'}"
    resume = f"Python {platform.python_version()}, {calcul}"
    phrase = resume if not ecarts else f"paquets à remettre à niveau : {', '.join(ecarts[:3])}{'…' if len(ecarts) > 3 else ''}"
    return {"fichier": fichier.name, "ecarts": ecarts, "resume": resume, "phrase": phrase, "code": 1 if ecarts else 0}


# ------------------------------------------------------------------------------------------------ ggml

def _arch_unique(dossier: Path) -> str:
    """Pour un module processeur unique (Windows ARM64 : ggml n'y fait pas de variantes), l'architecture visée, lue
    dans compilation.json (-DGGML_CPU_ARM_ARCH=…)."""
    try:
        bilan = json.loads((dossier / "compilation.json").read_text(encoding="utf-8"))
        for opt in bilan.get("variantes", {}).get("cpu", {}).get("options", []):
            m = re.match(r"-DGGML_CPU_ARM_ARCH=(.+)", opt)
            if m:
                return m.group(1)
    except (OSError, ValueError):
        pass
    return ""


def controle_ggml() -> dict:
    from lumen_moteur.calcul.ggml import _lib

    s, a = _lib.systeme()
    dossier = _lib.dossiers_candidats()[0]
    res = {"systeme": f"{s}-{a}", "dossier": str(dossier), "etat": "", "variante": None, "description": "",
           "fausses": [], "phrase": "", "code": 0}
    if not (dossier / "SHA256SUMS").is_file() and not (dossier.is_dir() and _lib._fichier_bib(dossier, "ggml-base")):
        res.update(etat="absent", code=2,
                   phrase=f"Bibliothèques de calcul (ggml) pas encore livrées pour {s}-{a} dans cette version de "
                          f"Lumen : le moteur reconnaît vos modèles, il ne peut pas encore les faire tourner ici.")
        return res

    # 1. Empreintes : chaque fichier de SHA256SUMS (format de « shasum -a 256 », écrit par outils/compiler_ggml.py)
    sommes = dossier / "SHA256SUMS"
    if not sommes.is_file():
        res["fausses"].append("SHA256SUMS absent")
    else:
        for ligne in sommes.read_text(encoding="utf-8").splitlines():
            sha, _, nom = ligne.strip().partition("  ")
            if not nom:
                continue
            p = dossier / nom
            if not p.is_file():
                res["fausses"].append(f"{nom} absent")
            elif _sha256(p) != sha.lower():
                res["fausses"].append(nom)
    if res["fausses"]:
        res.update(etat="abime", code=3,
                   phrase=f"Bibliothèques de calcul abîmées ({', '.join(res['fausses'][:3])}) : relancez "
                          f"l'installation pour remettre Lumen d'aplomb.")
        return res

    # 2. Chargement sur le processeur, et la variante que ggml retient pour ce processeur
    try:
        g = _lib.charger(dossier)
        g.backend("cpu")
        module = g.module("cpu").name
    except Exception as e:  # GgmlIndisponible, OSError (bibliothèque pour un autre processeur ou système)
        res.update(etat="non_chargeable", code=3,
                   phrase=f"Bibliothèques de calcul présentes mais pas chargeables ici : {str(e)[:200]}")
        return res
    m = re.match(r"(?:lib)?ggml-cpu-(.+?)\.(?:so|dll|dylib)$", module)
    if m:
        variante = m.group(1)
        description = VARIANTES.get(variante, variante)
        detail = f"variante « {variante} » ({description})"
    else:
        variante, arch = None, _arch_unique(dossier)
        description = f"module unique, {arch}" if arch else "module unique"
        detail = description
    version = ""
    try:
        version = (g.ggml_version() or b"").decode()
    except Exception:
        pass
    res.update(etat="ok", variante=variante, description=description, module=module,
               phrase=f"Calcul sur le processeur : {detail} ; bibliothèques ggml{' ' + version if version else ''} "
                      f"vérifiées (SHA-256)")
    return res


# ------------------------------------------------------------------------------------------------ programme

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Contrôle l'installation du moteur de Lumen, sans rien modifier.")
    ap.add_argument("--exigences", help="fichier requirements-*.txt (chemin relatif : à moteur/)")
    ap.add_argument("--ggml", action="store_true", help="vérifie et charge les bibliothèques de calcul ggml")
    ap.add_argument("--json", action="store_true", help="résultat en JSON")
    a = ap.parse_args(argv)
    if not a.exigences and not a.ggml:
        ap.error("demandez au moins --exigences ou --ggml")

    sortie = {"python": platform.python_version(), "machine": platform.machine()}
    if a.exigences:
        f = Path(a.exigences)
        sortie["exigences"] = controle_exigences(f if f.is_absolute() or f.exists() else MOTEUR / f)
    if a.ggml:
        sortie["ggml"] = controle_ggml()
    code = max(sortie[k]["code"] for k in ("exigences", "ggml") if k in sortie)
    if a.json:
        print(json.dumps(sortie, ensure_ascii=False))
    else:
        for k in ("exigences", "ggml"):
            if k in sortie:
                print(sortie[k]["phrase"])
    return code


if __name__ == "__main__":
    sys.exit(main())
