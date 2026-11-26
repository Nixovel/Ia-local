# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Quels modèles le moteur de Lumen sait-il lire ? Rien qu'avec l'en-tête du GGUF (≈ 0,1 s, sans MLX ni puce graphique).

  diagnostic(g) -> str | None
      None si le modèle ouvert `g` (gguf.ouvrir) est pris en charge, sinon la raison, en français, à montrer telle
      quelle (architecture, dimensions, format d'un tenseur, tenseur manquant…). Le moteur s'en sert au chargement
      (modele.Modele) pour refuser proprement un fichier au lieu de planter au milieu du calcul.
  couches(meta) -> int
      Couches de la passe avant : block_count moins les couches de prédiction multi-jetons (MTP, « nextn »), qui
      sont dans le fichier (CYBER-FROST : blk.48) mais ne servent pas à produire le texte.
  nom_modele(chemin) -> str
      Nom annoncé par le moteur dans /v1/models : « lumen- » + nom du fichier sans « .gguf » ni « -0000k-of-0000N ».
  lister(dossiers) -> list[dict]
      Tous les GGUF des dossiers (sous-dossiers compris, morceaux 2..N regroupés avec le morceau 1), avec leur
      diagnostic. Utilisé par Lumen (agent/moteurs.ts) : `python -m lumen_moteur --lister DOSSIER…` imprime
      {"modeles": [{nom, chemin, fichiers, taille, modifie, architecture, titre, contexte, pris_en_charge, raison}]}.
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path

from .gguf import Gguf, morceaux, ouvrir
from .quants import DECODEURS
from .tokeniseur import PRE_DECOUPAGE

ARCHITECTURES = ("qwen4exp",)
# Dimensions écrites en dur dans nos blocs (gdn.py, qsa.py, hyper.py) : un modèle qui en a d'autres est refusé.
DIMENSIONS = {
    "embedding_length": 2560, "hyper_connection.count": 4, "hyper_connection.low_rank": 320,
    "attention.head_count": 24, "attention.head_count_kv": 2, "attention.key_length": 256,
    "attention.value_length": 256, "ssm.state_size": 128, "ssm.group_count": 16, "ssm.time_step_rank": 48,
    "ssm.inner_size": 6144, "ssm.conv_kernel": 4, "attention.indexer.head_count": 4,
    "attention.indexer.key_length": 128,
}
COMMUNS = ("hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject", "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up",
           "hc_ffn_inject", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp",
           "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp")
GDN = ("attn_qkv", "attn_gate", "ssm_a", "ssm_alpha", "ssm_beta", "ssm_conv1d", "ssm_dt.bias", "ssm_norm", "ssm_out")
QSA = ("attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "indexer.q_proj", "indexer.k_proj",
       "indexer.q_norm", "indexer.k_norm")
PLE = ("ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d")
GLOBAUX = ("token_embd.weight", "output.weight", "output_hc_norm.weight", "output_hc_down.weight",
           "output_hc_up.weight")


class ModeleNonPrisEnCharge(ValueError):
    """Le fichier n'est pas lisible par ce moteur ; le message dit pourquoi, en français."""


def couches(meta) -> int:
    arch = meta.get("general.architecture", "")
    return int(meta[f"{arch}.block_count"]) - int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)


def nom_modele(chemin: str | os.PathLike) -> str:
    base = Path(chemin).name.removesuffix(".gguf")
    return "lumen-" + re.sub(r"-\d{5}-of-\d{5}$", "", base).lower()


def _nom_tenseur(g: Gguf, l: int, cle: str) -> str | None:
    for nom in (f"blk.{l}.{cle}.weight", f"blk.{l}.{cle}"):
        if nom in g.tenseurs:
            return nom
    return None


def diagnostic(g: Gguf) -> str | None:
    m = g.meta
    arch = m.get("general.architecture", "?")
    if arch not in ARCHITECTURES:
        if str(arch).endswith("-mtp"):
            return f"fichier annexe (couche de prédiction multi-jetons « {arch} »), pas un modèle complet"
        return (f"architecture « {arch} » non prise en charge : le moteur de Lumen lit pour l'instant les modèles "
                f"{', '.join(ARCHITECTURES)} (Qwen3.8-Flash-Next et ses dérivés)")
    for cle, attendu in DIMENSIONS.items():
        v = m.get(f"{arch}.{cle}")
        if v is not None and int(v) != attendu:
            return f"dimension {cle} = {v} non prise en charge (le moteur attend {attendu})"
    if m.get("tokenizer.ggml.model") != "gpt2":
        return f"tokeniseur « {m.get('tokenizer.ggml.model')} » non pris en charge (seul le BPE « gpt2 » l'est)"
    if m.get("tokenizer.ggml.pre", "") not in PRE_DECOUPAGE:
        return f"règle de découpage du tokeniseur « {m.get('tokenizer.ggml.pre', '')} » inconnue du moteur"
    try:
        n = couches(m)
        intervalle = int(m[f"{arch}.full_attention_interval"])
    except (KeyError, ValueError) as e:
        return f"en-tête incomplet ({e})"
    ratios = [int(r) for r in (m.get(f"{arch}.attention.compress_ratios") or [])]
    if any(r not in (0, 4) for r in ratios[:n]):
        return f"taille de bloc de l'indexeur {sorted(set(ratios[:n]))} non prise en charge (0 ou 4 attendu)"
    ple = set(int(l) for l in (m.get(f"{arch}.ple.layers") or []))
    manquants, formats = [], set()
    for l in range(n):
        cles = COMMUNS + (QSA if (l + 1) % intervalle == 0 else GDN) + (PLE if l in ple else ())
        for cle in cles:
            nom = _nom_tenseur(g, l, cle)
            if nom is None:
                manquants.append(f"blk.{l}.{cle}")
            else:
                formats.add((g.tenseurs[nom].nom_type, nom))
    for nom in GLOBAUX + (("per_layer_token_embd.weight",) if ple else ()):
        if nom not in g.tenseurs:
            manquants.append(nom)
        else:
            formats.add((g.tenseurs[nom].nom_type, nom))
    if manquants:
        return f"tenseurs manquants : {', '.join(manquants[:4])}{' …' if len(manquants) > 4 else ''}"
    inconnus = sorted({f for f, _ in formats if f not in DECODEURS})
    if inconnus:
        exemple = next(nom for f, nom in sorted(formats) if f == inconnus[0])
        return f"format de poids {', '.join(inconnus)} non pris en charge (par exemple {exemple})"
    return None


def _date(p: Path) -> str:
    return datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def decrire(chemin: str | os.PathLike) -> dict:
    """Fiche d'un fichier GGUF (morceau 1 s'il y en a plusieurs), diagnostic compris ; ne lève pas d'exception."""
    chemin = Path(chemin).expanduser().absolute()
    fichiers = morceaux(chemin)
    fiche = {"nom": nom_modele(chemin), "chemin": str(chemin), "fichiers": [str(f) for f in fichiers],
             "taille": sum(f.stat().st_size for f in fichiers if f.exists()), "modifie": _date(chemin),
             "architecture": None, "titre": None, "contexte": None, "pris_en_charge": False, "raison": None}
    try:
        g = ouvrir(chemin, leger=True)
    except FileNotFoundError as e:
        fiche["raison"] = str(e)
        return fiche
    except (ValueError, OSError) as e:
        fiche["raison"] = f"fichier illisible ({e})"
        return fiche
    arch = g.meta.get("general.architecture")
    fiche["architecture"] = arch
    fiche["titre"] = g.meta.get("general.name")
    fiche["contexte"] = g.meta.get(f"{arch}.context_length")
    try:
        raison = diagnostic(g)
    except Exception as e:                                       # en-tête inattendu : on le dit, sans planter
        raison = f"en-tête inattendu ({type(e).__name__} : {e})"
    fiche["pris_en_charge"], fiche["raison"] = raison is None, raison
    return fiche


def lister(dossiers, profondeur: int = 4) -> list[dict]:
    """Les modèles GGUF trouvés dans `dossiers` (les absents sont ignorés), triés par nom."""
    vus, fiches = set(), []
    for dossier in dossiers:
        racine = Path(dossier).expanduser()
        if not racine.is_dir():
            continue
        for base, sous, noms in os.walk(racine):
            if Path(base).relative_to(racine).parts.__len__() >= profondeur:
                sous[:] = []
            sous[:] = [d for d in sous if not d.startswith(".")]
            for n in sorted(noms):
                if not n.endswith(".gguf") or n.startswith("."):
                    continue
                m = re.match(r"^.*-(\d{5})-of-\d{5}\.gguf$", n)
                if m and int(m.group(1)) != 1:
                    continue                                     # morceaux 2..N : comptés avec le morceau 1
                p = (Path(base) / n).absolute()
                if p.resolve() in vus:
                    continue
                vus.add(p.resolve())
                fiches.append(decrire(p))
    return sorted(fiches, key=lambda f: f["nom"])
