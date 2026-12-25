# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Quels modèles le moteur de Lumen sait-il lire ? Rien qu'avec l'en-tête du GGUF (≈ 0,1 s, sans MLX ni puce graphique).

  diagnostic(g) -> str | None
      None si le modèle ouvert `g` (gguf.ouvrir) est pris en charge, sinon la raison, en français, à montrer telle
      quelle (architecture, dimensions, tokeniseur, format d'un tenseur, tenseur manquant…). Le moteur s'en sert au
      chargement (modele.Modele) pour refuser proprement un fichier au lieu de planter au milieu du calcul. Le
      tokeniseur est jugé par le registre de tokeniseur.py (tokeniseur.pris_en_charge) ; une architecture que le
      moteur ne calcule pas encore est refusée d'abord, c'est donc elle que dit la raison, avec le système et le
      backend pour lesquels elle vaut (« sous Linux (calcul ggml-cpu) »).
  regle(environ=None) -> Regle
      Les architectures acceptées selon le backend de calcul (calcul.choisir) : règle du Mac pour mlx (ARCHITECTURES :
      justes ET au moins 0,9 fois Ollama sur la puce, Ollama servant de relais), règle du PC pour les autres (ggml-cpu
      sous Windows et Linux, ou LUMEN_CALCUL imposé : ARCHITECTURES_GGML, toutes celles qui sont justes contre Ollama
      sur ggml-cpu, car le moteur y est le seul moyen de faire tourner un modèle) ; les embeddings partout ; qwen4exp
      (MLX et noyaux Metal) sur un Mac à puce Apple seulement.
  couches(meta) -> int
      Couches de la passe avant : block_count moins les couches de prédiction multi-jetons (MTP, « nextn »), qui
      sont dans le fichier (CYBER-FROST : blk.48) mais ne servent pas à produire le texte.
  identifiant_modele(chemin, fiche=None, dossier=None) -> str
      Le nom sous lequel Lumen connaît le modèle : celui de sa fiche lumen.json (preparation.py : nom d'origine dans
      Ollama, source demandée au téléchargement) ; sinon le nom du dossier pour un fichier sans nom propre
      (« modele.gguf » d'un modèle repris d'Ollama) ; sinon le nom du fichier sans « .gguf » ni « -0000k-of-0000N ».
  nom_lumen(identifiant) -> str
      « lumen- » + identifiant en minuscules, chaque caractère hors de [a-z0-9._-] remplacé par « - ».
  nom_modele(chemin) -> str
      Nom annoncé par le moteur dans /v1/models : nom_lumen(identifiant_modele(chemin, sa fiche)). Pour un fichier
      nommé sans fiche (Flash-Next, CYBER-FROST), « lumen- » + nom du fichier en minuscules, comme avant.
  lister(dossiers, bibliotheque=True) -> list[dict]
      Tous les modèles GGUF des dossiers et de la bibliothèque ~/.lumen/modeles (sous-dossiers compris, morceaux
      2..N regroupés avec le morceau 1), avec leur diagnostic. Les fichiers de vision (« mmproj*.gguf », et tout GGUF
      d'architecture « clip ») ne sont pas des modèles : ils sont rattachés au modèle de leur dossier (champ vision).
      Utilisé par Lumen (agent/moteurs.ts) : `python -m lumen_moteur --lister DOSSIER…` imprime
      {"modeles": [{nom, chemin, fichiers, taille, modifie, architecture, titre, contexte, pris_en_charge, raison,
                    embeddings, identifiant, vision, fiche}]}
        embeddings   vrai pour un modèle d'embeddings (EMBEDDINGS : nomic-embed-text) : Lumen ne le propose pas en
                     discussion ; le moteur le sert par /v1/embeddings et /api/embed (embeddings.py)
        identifiant  voir identifiant_modele ; nom = nom_lumen(identifiant)
        vision       chemin du fichier de vision (mmproj) du modèle, ou null
        mtp          chemin de sa tête de prédiction multi-jetons à part (« mtp-*.gguf » du dossier, d'architecture
                     « <architecture>-mtp » : Flash-Next), ou null ; chargée par le moteur (décodage spéculatif)
        fiche        chemin de sa fiche lumen.json, ou null
      Un modèle repris d'Ollama sans lien physique possible (preparation.py : « reference ») n'a que sa fiche dans
      la bibliothèque : il est listé avec le chemin du blob d'Ollama.
"""
from __future__ import annotations

import json
import os
import platform
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .gguf import Gguf, morceaux, ouvrir
from .quants import DECODEURS
from .tokeniseur import pris_en_charge as tokeniseur_pris_en_charge

ARCHITECTURES_F = ("llama", "qwen2", "qwen35", "gemma4", "inkling2_loop", "mistral3", "qwen3", "gemma3", "phi3",
                   "qwen35moe")
# Architectures écrites contre l'interface de calcul F (architectures/*.py) que Lumen propose : TOUS leurs modèles
# mesurés justes contre la référence sur la puce ET au moins 0,9 fois sa vitesse sans MTP, en génération et en lecture
# du prompt, la référence remesurée juste après notre moteur dans les mêmes conditions. Dernière série : lot O2,
# créneau puce du 28/11/2026 (méthode du lot O1 : verifier_r0.vitesse, prompt « long » ≈ 2 300 jetons puis 64 mots,
# meilleure de trois passes ; Ollama ou le llama-server livré avec Ollama remesuré juste après ; génération / lecture,
# en multiple de la référence ; justesse : verifier_r0 --puce, cache f16) :
#   llama          BaronLLM 8B 1,00 / 1,03 (96/96) ;
#   qwen2          Qwen2.5-Coder 7B 1,01 / 1,35 (96/96), WhiteRabbitNeo 7B 1,03 / 1,26, mon-ia 1,03 / 1,25 ;
#   qwen35         Qwen3.8 9B 1,03 / 1,09 (96/96), Qwen3.8 27B 0,97 / 1,16 (96/96) ;
#   gemma4         Gemma 4 12B 1,04 / 1,22 (96/96), Gemma 4 26B-A4B 0,97 / 1,06 (96/96) ;
#   inkling2_loop  Inkling-2-Mini 0,95 / 0,95 (95/96, jetons de contrôle justes) ;
#   mistral3       contre le llama-server livré avec Ollama sur la puce, mêmes prompts : Ministral 3 3B Q4_K_M 1,03 /
#                  1,32 (91/96) ;
#   qwen3          (lot O2) Qwen3 0,6B Q8_0 : 1,02 / 1,15 (95/96) ;
#   gemma3         (lot O2) Gemma 3 270M Q8_0 1,34 / 1,05, Gemma 3 1B Q4_K_M 1,12 / 1,15 (92/96) ;
#   phi3           (lot O2) Phi-4-mini Q4_K_M 1,01 / 1,25 (93/96), Phi-3.5-mini Q4_K_M 0,96 / 1,34.
#   qwen35moe      (lot G1) Qwen3.5-397B-A17B heretic IQ2_M (129,5 Go, experts lus sur le SSD, experts_ssd.py) :
#                  contre le llama-server livré avec Ollama sur le processeur (mmap : 1,0 mot/s), 94/96, écart moyen 0,035 ; l'unique vrai écart (0,349, « code » mot 3) tombe dans la variation de llama.cpp lui-même sur ce mot (0,28 à 0,48 avec et sans --no-repack ; 0,060 en moyenne contre lui-même) ; prompt lu jeton par jeton (tout en float32) : 93/96 ; 5,3 mots/s sur la puce (5,3 fois la référence), arène de 14 Gio, sans échange (mesures/verif-r0-qwen3.5-397b-*, g1-*).
#   Gemma 3 270M et Phi-3.5-mini : justes (96/96, écarts moyens 0,0007 et 0,0020) contre le llama-server relevé SUR LA
#   PUCE (mesures/llamacpp-*-puce-20261128-*.json). Leurs « vrais écarts » d'avant (0,54 et 1,34 chez la référence)
#   venaient de la référence relevée sur le processeur, où llama.cpp passe les activations en 8 bits : ni TF32 (coupé :
#   mêmes mots) ni le chemin float16 de la lecture (GEMV exacts, prompt lu jeton par jeton, cache f32 : mêmes mots).
# Pas encore :
#   qwen3moe       Qwen3-30B-A3B : juste sur ggml-cpu (96/96), puce pas encore mesurée (il faut 22 Go libres) ; la
#                  fusion Qwen3-MOE-6x0.6B pas juste (routeur fragile, voir ARCHITECTURES_GGML), 0,75 / 1,35.
#   gpt-oss        juste sur ggml-cpu, mais ses experts MXFP4 n'ont pas de noyau MLX : décodés en float32 sur la puce,
#                  ils ne tiennent pas en mémoire (20 milliards de poids) ; llama-server sur la puce : 42 jetons/s ;
#   deepseek2      DeepSeek-V2-Lite-Chat Q4_K_M juste sur la puce (95/96), mais 0,84 / 0,84 ; (Q2_K : 83/96,
#                  0,73 / 0,62).
# Chacune est jugée par la lecture d'en-tête de son module (_LECTEURS_F : sans lire les poids, sans MLX).
ARCHITECTURES = ("qwen4exp", "nomic-bert") + ARCHITECTURES_F
# Architectures d'embeddings (drapeau Architecture.embeddings du registre, sans importer leurs modules : --lister
# n'importe ni MLX ni le code des architectures) ; nomic-bert : 20 vecteurs d'Ollama à un cosinus ≥ 0,999998 (lot E1)
EMBEDDINGS = ("nomic-bert",)
# Sur PC (backend de calcul autre que mlx : ggml-cpu sous Windows et Linux, ou LUMEN_CALCUL imposé), le moteur est le
# SEUL moyen de faire tourner un modèle : pas d'Ollama en relais, un modèle refusé n'y serait utilisable nulle part. Une
# architecture écrite contre F y est donc proposée dès qu'elle est JUSTE contre Ollama (R0) sur ggml-cpu, sans condition
# de vitesse (mesures/verif-r0-*-ggml-cpu-*.json, 27/11/2026, dernière vérification de chaque modèle) : llama
# (BaronLLM 8B 94/96, mon-ia 94/96), qwen2 (qwen2.5-coder 7B 95/96, WhiteRabbitNeo 94/96), qwen35 (9B 94/96), gemma4
# (12B 96/96, 26B MoE 95/96), inkling2_loop (91/96, écarts sur des quasi-égalités). nomic-bert (EMBEDDINGS) l'est partout.
# Lot A4 (27/11/2026), modèles que l'utilisateur n'a pas dans Ollama, jugés contre llama.cpp (le llama-server livré
# avec Ollama, lancé sur le GGUF : outils/reference_llamacpp.py, mesures/llamacpp-*.json) : qwen3 (Qwen3 0,6B Q8_0
# 96/96) et gemma3 (Gemma 3 270M Q8_0 95/96, Gemma 3 1B Q4_K_M 92/96, écarts sur des quasi-égalités), puis qwen3moe
# (Qwen3-30B-A3B Q4_K_M officiel 96/96, écart moyen 0,035 ; mmap sans copie, poids relus sur le SSD avec 13 Go libres :
# les mots ne changent pas, seulement le temps). La fusion communautaire Qwen3-MOE-6x0.6B, elle, fait 90/96 avec 3 vrais
# écarts : son routeur a des logits de ~200, 1er et 2e expert parfois à 0,003 près, et change d'expert au moindre
# arrondi ; même calcul que llama.cpp à 1e-4 sur « court » quand ses poids ne sont pas réarrangés (--no-repack).
# Lot A7 (27/11/2026), même méthode (llama-server d'Ollama sur le GGUF, cache f16, mesures/llamacpp-*.json et
# verif-r0-*-ggml-cpu-*.json) : mistral3 (Ministral 3 3B Q4_K_M 91/96, écarts sur des quasi-égalités) et gpt-oss
# (gpt-oss-20b MXFP4 92/96, écart moyen 0,008). Pas encore : phi3 (Phi-4-mini Q4_K_M 94/96 juste, mais Phi-3.5-mini
# Q4_K_M 93/96 avec un écart de 0,35 chez la référence, au-dessus de 0,3 ; juste, 91/96 et 0,015, contre le même
# llama-server sans réarrangement des poids, --no-repack). « gptoss » (conversion d'Ollama) n'est pas mesurée.
# deepseek2 (lot A7, même méthode) : DeepSeek-V2-Lite-Chat Q4_K_M 95/96, écarts sur des quasi-égalités, écart moyen
# 0,031 ; llama.cpp y diffère de lui-même, avec et sans --no-repack, de 0,03 à 0,06 en moyenne (jusqu'à 0,33). Le Q2_K
# du même modèle fait 86/96, mais llama.cpp y diffère de lui-même de 0,1 à 0,18 en moyenne et jusqu'à 0,53 dès le
# premier jeton : trop quantifié pour juger, d'où la mesure sur le Q4_K_M.
ARCHITECTURES_GGML = ("llama", "qwen2", "qwen35", "gemma4", "inkling2_loop", "qwen3", "gemma3", "mistral3", "gpt-oss",
                      "phi3", "qwen3moe", "deepseek2", "deepseek41")
# phi3 ajoutée sur PC le 27/11/2026 (décision du coordinateur) : Phi-4-mini juste (94/96) ; l'unique écart de Phi-3.5-mini
# (0,35) tombe dans la variation de llama.cpp lui-même (jusqu'à 0,53 selon le réarrangement des poids), et sans
# réarrangement nos sorties sont celles de llama.cpp (91/96, 0,015). Sur Mac, elle attend : deux vrais écarts sur la puce.
# Architectures qui calculent sans F, avec MLX et nos noyaux Metal (architectures/qwen4exp.py) : sur un Mac à puce Apple
# seulement, quel que soit LUMEN_CALCUL.
CALCUL_INTERNE = ("qwen4exp",)
_SYSTEMES = {"Darwin": "Mac", "Linux": "Linux", "Windows": "Windows"}
BIBLIOTHEQUE = Path("~/.lumen/modeles")       # modèles téléchargés et repris d'Ollama (comme preparation.BIBLIOTHEQUE)
# Dimensions écrites en dur dans nos blocs (gdn.py, qsa.py, hyper.py) : un modèle qui en a d'autres est refusé. Les
# autres (largeur, couches, experts, têtes q, têtes GDN, rang des hyper-connexions, table n-gram) sont lues dans l'en-tête
# depuis décembre 2026 : Qwen3.8-Flash-Next (2560, 48 couches, 512 experts dont 10, 24 têtes, GDN 16 × 48 têtes) et
# Qwen4-35B-A3B (2048, 40 couches, 256 experts dont 8, 16 têtes, GDN 16 × 32 têtes) passent par le même code.
DIMENSIONS = {
    "hyper_connection.count": 4, "attention.head_count_kv": 2, "attention.key_length": 256,
    "attention.value_length": 256, "ssm.state_size": 128, "ssm.conv_kernel": 4, "attention.indexer.head_count": 4,
    "attention.indexer.key_length": 128,
}
# Les dimensions de Qwen3.8-Flash-Next (miniatures des tests : tests/fabrique.py)
FLASH_NEXT = {
    **DIMENSIONS, "embedding_length": 2560, "hyper_connection.low_rank": 320, "attention.head_count": 24,
    "ssm.group_count": 16, "ssm.time_step_rank": 48, "ssm.inner_size": 6144,
}
# Tenseurs qui peuvent être fusionnés (convertisseur récent de llama.cpp) : l'un ou l'autre nom (poids._defusionner)
FUSIONS = {"hc_attn_down": "hc_attn_down_inject", "hc_attn_inject": "hc_attn_down_inject",
           "hc_ffn_down": "hc_ffn_down_inject", "hc_ffn_inject": "hc_ffn_down_inject",
           "attn_qkv": "attn_qkv_gate", "attn_gate": "attn_qkv_gate",
           "ssm_alpha": "ssm_beta_alpha", "ssm_beta": "ssm_beta_alpha"}
COMMUNS = ("hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject", "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up",
           "hc_ffn_inject", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp",
           "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp")
GDN = ("attn_qkv", "attn_gate", "ssm_a", "ssm_alpha", "ssm_beta", "ssm_conv1d", "ssm_dt.bias", "ssm_norm", "ssm_out")
QSA = ("attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "indexer.q_proj", "indexer.k_proj",
       "indexer.q_norm", "indexer.k_norm")
PLE = ("ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d")
GLOBAUX = ("token_embd.weight", "output.weight", "output_hc_norm.weight", "output_hc_down.weight",
           "output_hc_up.weight")
_MORCEAU = re.compile(r"^.*-(\d{5})-of-\d{5}\.gguf$")


class ModeleNonPrisEnCharge(ValueError):
    """Le fichier n'est pas lisible par ce moteur ; le message dit pourquoi, en français."""


@dataclass(frozen=True)
class Regle:
    """Ce que le moteur accepte sur cette machine (voir regle)."""
    systeme: str                       # « Mac », « Linux », « Windows » (ou le nom que donne platform.system)
    calcul: str                        # backend de calcul que prendra le moteur (calcul.choisir) : mlx, ggml-cpu…
    architectures: tuple[str, ...]     # architectures acceptées

    @property
    def ici(self) -> str:
        """« sur Mac (calcul mlx) », « sous Linux (calcul ggml-cpu) »… : pour dire dans un refus où il vaut."""
        lieu = "sur Mac" if self.systeme == "Mac" else f"sous {self.systeme}"
        return f"{lieu} (calcul {self.calcul})" if self.calcul else lieu


def regle(environ=None) -> Regle:
    """Les architectures acceptées selon le backend de calcul (calcul.choisir : LUMEN_CALCUL, sinon mlx sur un Mac à puce
    Apple et ggml-cpu ailleurs), sans rien importer de lourd :
      mlx, mlx-cpu   la règle du Mac : ARCHITECTURES (ARCHITECTURES_F : justes ET au moins 0,9 fois Ollama sur la puce) ;
      autre          la règle du PC : ARCHITECTURES_GGML (justes contre Ollama sur ggml-cpu) ;
    plus les embeddings (EMBEDDINGS) partout, et CALCUL_INTERNE (qwen4exp) sur un Mac à puce Apple seulement."""
    from . import calcul                                     # choix du backend seul : ni MLX ni ggml importés
    env = os.environ if environ is None else environ
    try:
        nom = calcul.choisir(env)
    except calcul.CalculIndisponible:                        # valeur inconnue : le moteur la refusera au chargement
        nom = str(env.get(calcul.VARIABLE, "")).strip().lower()
    puce_apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    # qwen4exp : MLX sur un Mac à puce Apple ; par l'interface F (lot P4, architectures/qwen4exp_f.py) avec tout autre
    # calcul que mlx (règle du PC ; mlx-cpu hors d'un Mac n'a pas les noyaux Metal de l'enveloppe)
    internes = CALCUL_INTERNE if puce_apple or not nom.startswith("mlx") else ()
    if nom.startswith("mlx"):
        acceptees = internes + tuple(a for a in ARCHITECTURES if a not in CALCUL_INTERNE)
    else:
        acceptees = internes + EMBEDDINGS + ARCHITECTURES_GGML
    systeme = platform.system()
    return Regle(_SYSTEMES.get(systeme, systeme or "système inconnu"), nom, acceptees)


def _liste_lisible(r: Regle) -> str:
    """« qwen4exp (Qwen3.8-Flash-Next et ses dérivés), llama et les embeddings nomic-bert (nomic-embed-text) »."""
    modeles = [("qwen4exp (Qwen3.8-Flash-Next et ses dérivés)" if a == "qwen4exp" else a)
               for a in r.architectures if a not in EMBEDDINGS]
    embeddings = [("nomic-bert (nomic-embed-text)" if a == "nomic-bert" else a) for a in r.architectures
                  if a in EMBEDDINGS]
    texte = ", ".join(modeles)
    if embeddings:
        texte += (" et les embeddings " if texte else "les embeddings ") + ", ".join(embeddings)
    return texte or "aucun modèle"


def _refus_architecture(arch: str, r: Regle) -> str:
    """Pourquoi l'architecture `arch` est refusée, et pour quel système (Regle.ici)."""
    if arch in CALCUL_INTERNE:
        return (f"architecture « {arch} » non prise en charge {r.ici} : ce modèle calcule avec MLX et les noyaux Metal "
                f"de Lumen, sur un Mac à puce Apple seulement")
    if arch in ARCHITECTURES_GGML and r.calcul.startswith("mlx"):
        return (f"architecture « {arch} » non prise en charge {r.ici} : juste contre Ollama, elle n'atteint pas encore "
                f"0,9 fois sa vitesse avec MLX ; elle est prise en charge sous Windows et Linux (calcul ggml-cpu)")
    return (f"architecture « {arch} » non prise en charge {r.ici} : le moteur de Lumen y lit pour l'instant les "
            f"modèles {_liste_lisible(r)}")


def _preparation():
    """preparation.py (fiches lumen.json, noms, fichiers de vision), importé à la demande : il importe ce module."""
    from . import preparation
    return preparation


def couches(meta) -> int:
    arch = meta.get("general.architecture", "")
    return int(meta[f"{arch}.block_count"]) - int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)


def nom_lumen(identifiant: str) -> str:
    return "lumen-" + re.sub(r"[^a-z0-9._-]", "-", identifiant.lower())


def identifiant_modele(chemin: str | os.PathLike, fiche: dict | None = None,
                       dossier: str | os.PathLike | None = None) -> str:
    """Voir l'en-tête. dossier : celui de la fiche quand le fichier est ailleurs (blob d'Ollama en référence)."""
    identifiant = (fiche or {}).get("identifiant")
    if isinstance(identifiant, str) and identifiant:
        return identifiant
    return _preparation().nom_de_base(chemin, dossier)


def nom_modele(chemin: str | os.PathLike) -> str:
    return nom_lumen(identifiant_modele(chemin, _preparation().lire_fiche(chemin)))


def _nom_tenseur(g: Gguf, l: int, cle: str) -> str | None:
    for nom in (f"blk.{l}.{cle}.weight", f"blk.{l}.{cle}"):
        if nom in g.tenseurs:
            return nom
    return None


def diagnostic(g: Gguf) -> str | None:
    m = g.meta
    arch = m.get("general.architecture", "?")
    r = regle()
    if arch not in r.architectures:
        if str(arch).endswith("-mtp"):
            return f"fichier annexe (couche de prédiction multi-jetons « {arch} »), pas un modèle complet"
        return _refus_architecture(str(arch), r)
    if arch in EMBEDDINGS:
        return _diagnostic_embeddings(g)
    if arch in ARCHITECTURES_F or arch in _LECTEURS_F:
        return _diagnostic_f(g, arch)
    for cle, attendu in DIMENSIONS.items():
        v = m.get(f"{arch}.{cle}")
        if v is not None and int(v) != attendu:
            return f"dimension {cle} = {v} non prise en charge (le moteur attend {attendu})"
    raison = tokeniseur_pris_en_charge(m)
    if raison:
        return raison
    try:
        n = couches(m)
        intervalle = int(m[f"{arch}.full_attention_interval"])
    except (KeyError, ValueError) as e:
        return f"en-tête incomplet ({e})"
    ratios = [int(r) for r in (m.get(f"{arch}.attention.compress_ratios") or [])]
    if any(r not in (0, 4) for r in ratios[:n]):
        return f"taille de bloc de l'indexeur {sorted(set(ratios[:n]))} non prise en charge (0 ou 4 attendu)"
    ple = set(int(l) for l in (m.get(f"{arch}.ple.layers") or []))
    recurrentes = m.get(f"{arch}.attention.recurrent_layers")
    manquants, formats = [], set()
    for l in range(n):
        qsa = (not bool(recurrentes[l])) if recurrentes is not None and l < len(recurrentes) else (l + 1) % intervalle == 0
        cles = COMMUNS + (QSA if qsa else GDN) + (PLE if l in ple else ())
        for cle in cles:
            nom = _nom_tenseur(g, l, cle) or (_nom_tenseur(g, l, FUSIONS[cle]) if cle in FUSIONS else None)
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


def _gemma4(g: Gguf) -> None:
    from .architectures.gemma4 import formes_attendues, lire_config
    formes_attendues(lire_config(g.meta), g.tenseurs)


def _lecteur_f(module: str, fonction: str):
    def lire(g: Gguf):
        import importlib
        return getattr(importlib.import_module(f".architectures.{module}", __package__), fonction)(g)
    return lire


# Lecture d'en-tête de chaque architecture écrite contre F : rend la raison d'un refus (str), ou None, ou lève
# ModeleNonPrisEnCharge. Importée à la demande (ces modules importent ce module-ci).
_LECTEURS_F = {"llama": _lecteur_f("llama", "lire_hyper"), "qwen2": _lecteur_f("llama", "lire_hyper"),
               "mistral": _lecteur_f("llama", "lire_hyper"), "qwen35": _lecteur_f("qwen35", "diagnostic"),
               "qwen35moe": _lecteur_f("qwen35moe", "diagnostic"),
               "gemma4": _gemma4, "inkling2_loop": _lecteur_f("inkling2", "lire_hyper"),
               "qwen3": _lecteur_f("qwen3", "lire_hyper"), "qwen3moe": _lecteur_f("qwen3", "lire_hyper"),
               "gemma3": _lecteur_f("gemma3", "lire_hyper"),
               "phi3": _lecteur_f("phi3", "lire_config"), "mistral3": _lecteur_f("mistral3", "lire_config"),
               "gpt-oss": _lecteur_f("gptoss", "Config"), "gptoss": _lecteur_f("gptoss", "Config"),
               "deepseek2": _lecteur_f("deepseek2", "Config"), "deepseek41": _lecteur_f("deepseek41", "diagnostic")}


def _diagnostic_f(g: Gguf, arch: str) -> str | None:
    """Architecture écrite contre F : tokeniseur, puis l'en-tête tel que le lit son module (architectures/*.py)."""
    raison = tokeniseur_pris_en_charge(g.meta)
    if raison:
        return raison
    try:
        raison = _LECTEURS_F[arch](g)
    except ModeleNonPrisEnCharge as e:
        return str(e)
    return raison if isinstance(raison, str) else None


def _diagnostic_embeddings(g: Gguf) -> str | None:
    """nomic-bert : tokeniseur, puis l'en-tête tel que le lit l'architecture (architectures/nomic_bert.lire_hyper,
    importée ici seulement : elle importe ce module)."""
    raison = tokeniseur_pris_en_charge(g.meta)
    if raison:
        return raison
    from .architectures.nomic_bert import lire_hyper
    try:
        lire_hyper(g)
    except ModeleNonPrisEnCharge as e:
        return str(e)
    return None


# ---------- fiches de la liste

def _date(p: Path) -> str | None:
    try:
        t = p.stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _diagnostic_rapide(chemin: Path, entree: dict) -> str | None:
    """Fiche sans poids (outils/fiche_rapide.py) : le modèle est dans son paquet .basalt, compté dans sa taille."""
    from . import rapide
    paquet = rapide.paquet(chemin)
    if paquet is not None:
        entree["fichiers"].append(str(paquet))
        entree["taille"] += paquet.stat().st_size
    raison = rapide.raison_absence(chemin)
    return None if raison is None else f"ce modèle ne tourne qu'avec le moteur rapide : {raison}"


def _entete(chemin: Path) -> dict:
    """Ce que dit l'en-tête du fichier `chemin` (morceau 1), diagnostic compris ; ne lève pas d'exception. Les champs
    identifiant, nom, vision et fiche sont remplis par _completer."""
    fichiers = morceaux(chemin)
    entree = {"nom": None, "chemin": str(chemin), "fichiers": [str(f) for f in fichiers],
              "taille": sum(f.stat().st_size for f in fichiers if f.exists()), "modifie": _date(chemin),
              "architecture": None, "titre": None, "contexte": None, "pris_en_charge": False, "raison": None,
              "embeddings": False, "identifiant": None, "vision": None, "mtp": None, "fiche": None}
    try:
        g = ouvrir(chemin, leger=True)
    except FileNotFoundError as e:
        entree["raison"] = str(e)
        return entree
    except (ValueError, OSError) as e:
        entree["raison"] = f"fichier illisible ({e})"
        return entree
    try:
        arch = g.meta.get("general.architecture")
        entree["architecture"] = arch
        entree["embeddings"] = arch in EMBEDDINGS
        entree["titre"] = g.meta.get("general.name")
        entree["contexte"] = g.meta.get(f"{arch}.context_length")
        try:
            raison = _diagnostic_rapide(chemin, entree) if g.meta.get("lumen.rapide_seul") else diagnostic(g)
        except Exception as e:                                   # en-tête inattendu : on le dit, sans planter
            raison = f"en-tête inattendu ({type(e).__name__} : {e})"
        entree["pris_en_charge"], entree["raison"] = raison is None, raison
        if arch == "deepseek41":                                 # sa table Engram, dans un fichier à part, en fait partie
            from .architectures.deepseek41 import fichier_engram
            table = fichier_engram(g)
            if table is not None:
                entree["fichiers"].append(str(table))
                entree["taille"] += table.stat().st_size
    finally:
        g.fermer()
    return entree


def _vision(chemin: Path, fiche: dict | None, dossier: Path, visions: list[Path], seul: bool) -> str | None:
    """Le fichier de vision du modèle `chemin` : celui de sa fiche (« vision », pris dans sa « reference » si le lien
    physique vers Ollama était impossible), s'il existe ; sinon, parmi les fichiers de vision du dossier, celui qui
    porte le nom du modèle, ou n'importe lequel si le modèle est seul dans son dossier ; F16, puis BF16, puis Q8_0
    (comme preparation.py)."""
    prep = _preparation()
    nom = (fiche or {}).get("vision")
    if isinstance(nom, str) and nom:
        ailleurs = ((fiche or {}).get("reference") or {}).get(nom)
        for p in ([Path(ailleurs)] if isinstance(ailleurs, str) else []) + [dossier / nom]:
            if p.is_file():
                return str(p.absolute())
    if not visions:
        return None
    base = prep.base_modele(chemin.name).lower()
    siennes = [p for p in visions if base in p.name.lower()]
    if not siennes and not seul:
        return None                                              # à quel modèle est-il ? on ne devine pas
    return str(min(siennes or visions, key=lambda p: (prep.rang_vision(p.name), p.name)))


def _mtp(entree: dict, mtps: list[Path]) -> str | None:
    """La tête MTP du modèle (fichier « mtp-*.gguf » de son dossier, preparation.est_mtp) : celle dont l'architecture
    est celle du modèle suivie de « -mtp » (Flash-Next : « qwen4exp-mtp »), la plus petite s'il y en a plusieurs
    (Strata publie Q2_0, Q4_0 et Q8_0 : le gain du MTP ne paie pas 2 à 4 Go de mémoire de plus)."""
    arch = entree.get("architecture")
    if not arch or not mtps:
        return None
    siennes = []
    for p in mtps:
        try:
            g = ouvrir(p, leger=True)
        except (ValueError, OSError):
            continue
        try:
            if g.meta.get("general.architecture") == f"{arch}-mtp":
                siennes.append(p)
        finally:
            g.fermer()
    return str(min(siennes, key=lambda p: (p.stat().st_size, p.name))) if siennes else None


def _mtps_par_nom(dossier: Path) -> list[Path]:
    prep = _preparation()
    return sorted(p.absolute() for p in dossier.glob("*.gguf") if prep.est_mtp(p.name) and not p.name.startswith("."))


def _completer(entree: dict, chemin: Path, fiche: dict | None, chemin_fiche: Path | None, dossier: Path,
               visions: list[Path], seul: bool, mtps: list[Path] = ()) -> dict:
    identifiant = identifiant_modele(chemin, fiche, dossier)
    entree.update(nom=nom_lumen(identifiant), identifiant=identifiant,
                  vision=_vision(chemin, fiche, dossier, visions, seul), mtp=_mtp(entree, list(mtps)),
                  fiche=str(chemin_fiche) if fiche is not None and chemin_fiche is not None else None)
    return entree


def _suivant(nom: str) -> bool:
    """Morceau 2..N d'un modèle en plusieurs fichiers (compté avec le morceau 1)."""
    m = _MORCEAU.match(nom)
    return bool(m) and int(m.group(1)) != 1


def _visions_par_nom(dossier: Path) -> list[Path]:
    prep = _preparation()
    return sorted(p.absolute() for p in dossier.glob("*.gguf")
                  if prep.est_vision(p.name) and not p.name.startswith(".") and not _suivant(p.name))


def decrire(chemin: str | os.PathLike) -> dict:
    """Fiche d'un fichier GGUF (morceau 1 s'il y en a plusieurs), comme une entrée de lister (fichiers de vision du
    dossier : les « mmproj*.gguf ») ; ne lève pas d'exception."""
    prep = _preparation()
    chemin = Path(chemin).expanduser().absolute()
    fiche = prep.lire_fiche(chemin)
    seul = len(prep.modeles_du_dossier(chemin.parent)) <= 1
    return _completer(_entete(chemin), chemin, fiche, prep.chemin_fiche(chemin) if fiche else None, chemin.parent,
                      _visions_par_nom(chemin.parent), seul, _mtps_par_nom(chemin.parent))


def _en_reference(dossier: Path, noms: list[str]) -> tuple[Path, dict] | None:
    """(blob d'Ollama, fiche) d'un modèle repris sans lien physique : lumen.json du dossier, avec « reference », dont
    le fichier n'est pas dans le dossier (preparation._importer_groupe)."""
    if "lumen.json" not in noms:
        return None
    try:
        fiche = json.loads((dossier / "lumen.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    reference = fiche.get("reference") if isinstance(fiche, dict) else None
    if not isinstance(reference, dict) or fiche.get("fichier") in noms:
        return None
    blob = reference.get("modele.gguf")
    return (Path(blob).expanduser().absolute(), fiche) if isinstance(blob, str) and blob else None


def _lister_dossier(dossier: Path, noms: list[str], vus: set) -> list[dict]:
    """Les modèles d'un dossier (sans ses sous-dossiers), fichiers de vision rattachés."""
    prep = _preparation()
    ggufs = [n for n in sorted(noms) if n.endswith(".gguf") and not n.startswith(".") and not _suivant(n)]
    visions = [(dossier / n).absolute() for n in ggufs if prep.est_vision(n)]
    mtps = [(dossier / n).absolute() for n in ggufs if prep.est_mtp(n)]       # têtes MTP : annexes, comme la vision
    trouves: list[tuple[Path, dict]] = []
    for n in ggufs:
        if prep.est_vision(n) or prep.est_mtp(n) or prep.est_engram(n):
            continue
        p = (dossier / n).absolute()
        if p.resolve() in vus:
            continue
        vus.add(p.resolve())
        entree = _entete(p)
        if entree["architecture"] == "clip":                  # projecteur d'images sans « mmproj » dans son nom
            visions.append(p)
            continue
        if str(entree["architecture"] or "").endswith("-mtp"):   # tête MTP sans « mtp- » dans son nom : une annexe,
            mtps.append(p)                                       # qui ne compte pas dans « seul » (vision rattachée)
            continue
        trouves.append((p, entree))
    # Un fichier annexe (tête MTP « …-mtp », rangée à côté du modèle) n'est pas un second modèle : sans cela, le mmproj
    # n'était plus rattaché à Flash-Next dès que mtp-q2_0.gguf était dans son dossier
    seul = sum(1 for _, e in trouves if not str(e.get("architecture") or "").endswith("-mtp")) <= 1
    fiches = []
    for p, entree in trouves:
        fiche = prep.lire_fiche(p)
        fiches.append(_completer(entree, p, fiche, prep.chemin_fiche(p) if fiche else None, dossier, visions, seul,
                                 mtps))
    ref = _en_reference(dossier, noms)
    if ref is not None and ref[0].resolve() not in vus:
        blob, fiche = ref
        vus.add(blob.resolve())
        fiches.append(_completer(_entete(blob), blob, fiche, dossier / "lumen.json", dossier, visions, seul=True,
                                 mtps=mtps))
    return fiches


def lister(dossiers, profondeur: int = 4, bibliotheque: bool = True) -> list[dict]:
    """Les modèles GGUF trouvés dans `dossiers` puis, si `bibliotheque`, dans ~/.lumen/modeles (les dossiers absents
    sont ignorés, un fichier vu deux fois n'est compté qu'une fois), triés par nom."""
    racines = list(dossiers) + ([BIBLIOTHEQUE] if bibliotheque else [])
    vus, fiches = set(), []
    for dossier in racines:
        racine = Path(dossier).expanduser()
        if not racine.is_dir():
            continue
        for base, sous, noms in os.walk(racine):
            if len(Path(base).relative_to(racine).parts) >= profondeur:
                sous[:] = []
            sous[:] = [d for d in sous if not d.startswith(".")]
            fiches.extend(_lister_dossier(Path(base), noms, vus))
    return sorted(fiches, key=lambda f: f["nom"])
