# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
qwen4exp (Qwen3.8-Flash-Next, CYBER-FROST) derrière le protocole Architecture : une ENVELOPPE de modele.Modele
(docs/multiplateforme.md, lot C1 ; le portage sur F pour les PC est le lot A6).

Rien n'est réécrit : Modele, ses blocs (gdn, qsa, hyper, ple, moe), le cache d'experts et les noyaux Metal calculent
exactement comme avant, et la route chaude (Modele.avancer) est la même. L'enveloppe traduit seulement les noms :

  charger(gguf, F, plan)   Modele(…, gguf=gguf, memoire=plan.memoire, budget_experts_gio=plan.budget_experts_gio)
                           (en-tête, diagnostic, arène des experts), puis charger_partie_dense(journal) : c'est
                           Modele.charger(journal, prechauffer), RENOMMÉ ici, car Architecture.charger veut dire
                           « ouvrir ET charger le modèle » ; Modele.charger ne charge que la partie dense et préchauffe
                           le cache d'experts.
  etat_neuf, avancer       ceux de Modele : mêmes appels, mêmes logits (un mx.array encore en calcul : la puce travaille
                           pendant que Python avance). Images (lot V1 bis, vision de Flash-Next) : une fois le
                           projecteur branché (vision.qwen35.Projecteur.brancher met vision à True ; __main__ le calcule
                           sur F-mlx, l'interface F chargée pour lui seul), avancer(ids, etat, images) vérifie les
                           ImageEncodee placées (qwen35.verifier_images) et les passe à Modele.avancer (modele.py :
                           plongements à la place des <|image_pad|>, positions M-RoPE, blocs/qsa.py).
  copier_etat              modele.Etat.copie (copie calculée tout de suite par mx.eval), par défaut d'Architecture.
  changer_memoire          Modele.changer_memoire (arène des experts redimensionnée sans recharger).
  memoire, experts, budget_experts_gio, instantanes, meta
                           ceux de Modele, lus par le serveur (/props), le générateur et __main__.

F est ignoré (calcul_interne = True) : Modele calcule lui-même avec MLX et nos noyaux Metal, sur la puce d'un Mac.
MLX n'est importé qu'au chargement : ce module s'importe sans MLX (registre, --lister, tests) ; sans MLX, charger
refuse le modèle par calcul.CalculIndisponible, avec la raison en français.

Hors du calcul mlx (lot P4 : PC sous Windows et Linux, LUMEN_CALCUL=ggml-cpu ou ggml-cuda), calcul_interne vaut False
et Qwen4Exp() rend une instance de qwen4exp_f.Qwen4ExpF, le même modèle écrit contre l'interface F (experts répartis
entre la carte, la RAM et le SSD).
"""
from __future__ import annotations

import importlib.util
import os
import traceback
from pathlib import Path
from typing import Sequence

from ..calcul import CalculIndisponible
from . import Architecture, Etat, Plan, inscrire


def calcul_mlx() -> bool:
    """Le moteur calcule-t-il avec MLX (calcul.choisir : LUMEN_CALCUL, sinon mlx sur un Mac à puce Apple) ? Sinon,
    qwen4exp passe par l'interface F (qwen4exp_f.py)."""
    from .. import calcul
    try:
        return calcul.choisir().startswith("mlx")
    except CalculIndisponible:
        return False


class _SelonCalcul:
    """calcul_interne lu à chaque fois (classe ou instance) : vrai avec MLX seulement."""

    def __get__(self, obj, cls) -> bool:
        return calcul_mlx()

SANS_MLX = ("qwen4exp (Qwen3.8-Flash-Next, CYBER-FROST) se calcule pour l'instant avec MLX, sur un Mac à puce Apple, "
            "et MLX {raison} (portage sur PC : lot A6 de moteur/docs/multiplateforme.md)")


def _vient_de_mlx(e: ImportError) -> bool:
    """L'import a échoué dans MLX lui-même (absent, ou qui refuse de s'importer), pas dans le code du moteur."""
    if (e.name or "").split(".")[0] == "mlx":
        return True
    pile = traceback.extract_tb(e.__traceback__)
    return bool(pile) and "mlx" in Path(pile[-1].filename).parts


def _classe_modele():
    """modele.Modele, importé à la demande (c'est lui qui importe MLX)."""
    if importlib.util.find_spec("mlx") is None:
        raise CalculIndisponible(SANS_MLX.format(raison="est absent de cette machine"))
    try:
        from ..modele import Modele
    except ImportError as e:
        if not _vient_de_mlx(e):
            raise
        raise CalculIndisponible(SANS_MLX.format(raison=f"ne s'importe pas ici ({e})")) from e
    return Modele


@inscrire("qwen4exp")
class Qwen4Exp(Architecture):
    """Enveloppe de modele.Modele (voir l'en-tête du module)."""

    calcul_interne = _SelonCalcul()

    def __new__(cls, *args, **kwargs):
        if cls is Qwen4Exp and not calcul_mlx():
            from .qwen4exp_f import Qwen4ExpF
            return Qwen4ExpF(*args, **kwargs)              # pas une Qwen4Exp : __init__ n'est pas rappelé
        return super().__new__(cls)

    def __init__(self, journal=print):
        self.journal = journal                    # messages du chargement (durée, mémoire, préchauffage)
        self.modele = None
        self.mtp = None                           # tête MTP (qwen4exp_mtp.py), si chargée
        self.mtp_raison = ""

    # ---------- chargement

    def charger(self, gguf, F=None, plan: Plan | None = None) -> None:
        """Ouvre le modèle (Modele : en-tête, diagnostic du catalogue, arène des experts) puis charge sa partie dense
        et préchauffe le cache d'experts. F est ignoré (calcul_interne). Un fichier illisible est refusé par
        catalogue.ModeleNonPrisEnCharge (Modele), une machine sans MLX par calcul.CalculIndisponible.
        Tête MTP (décembre 2026) : si Plan.mtp et qu'un fichier « mtp-*.gguf » est rattaché au modèle (catalogue :
        champ « mtp »), elle est chargée (qwen4exp_mtp.py) et sa taille est prise sur l'arène des experts ; sinon le
        modèle est servi sans MTP, la raison dans mtp_raison."""
        plan = plan if plan is not None else Plan()
        Modele = _classe_modele()
        self.F = F
        chemin_mtp, self.mtp_raison = self._fichier_mtp(gguf, plan)
        couche_mtp = self._couche_nextn(gguf) if plan.mtp and not chemin_mtp and not self.mtp_raison.startswith(
            "vérification") else None
        if couche_mtp is not None:
            reserve = sum(t.nb_octets for n, t in gguf.tenseurs.items() if n.startswith(f"blk.{couche_mtp}.")) / 2**30
            self.mtp_raison = ""
        else:
            reserve = os.path.getsize(chemin_mtp) / 2**30 if chemin_mtp else 0.0
        reserve = {"reserve_gio": reserve} if reserve else {}
        self._adopter(Modele(str(gguf.fichiers[0]), memoire=plan.memoire,
                             budget_experts_gio=plan.budget_experts_gio, gguf=gguf, **reserve))
        self.charger_partie_dense(self.journal)
        if chemin_mtp:
            self.brancher_mtp(chemin_mtp)
        elif couche_mtp is not None:
            self.brancher_mtp(None, couche_mtp)

    @staticmethod
    def _couche_nextn(gguf) -> int | None:
        """La couche MTP du GGUF lui-même (« nextn », format de llama.cpp : Qwen4-35B-A3B), si elle est lisible et que
        la vérification exacte est possible ; sinon None."""
        from ..catalogue import couches
        m = gguf.meta
        try:
            n = int(m.get(f"{m.get('general.architecture')}.nextn_predict_layers", 0) or 0)
            l = couches(m)
        except (KeyError, TypeError, ValueError):                 # en-tête incomplet (miniatures, tests) : pas de tête
            return None
        if n < 1 or f"blk.{l}.nextn.eh_proj.weight" not in gguf.tenseurs:
            return None
        from .. import lignes_exactes
        return None if lignes_exactes.disponible() else l

    @staticmethod
    def _fichier_mtp(gguf, plan: Plan) -> tuple[str | None, str]:
        """(fichier de la tête MTP à charger, ou None ; raison sinon)."""
        if not plan.mtp:
            return None, "coupée (--mtp non)"
        try:
            from ..catalogue import decrire
            fichier = decrire(gguf.fichiers[0]).get("mtp")
        except Exception as e:                                     # catalogue illisible : servi sans MTP
            return None, f"fichier de la tête introuvable ({e})"
        if not fichier:
            return None, "pas de fichier « mtp-*.gguf » dans le dossier du modèle"
        from .. import lignes_exactes
        raison = lignes_exactes.disponible()
        if raison:
            return None, raison
        return str(fichier), ""

    def brancher_mtp(self, chemin_mtp: str | None, couche: int | None = None) -> None:
        """Charge la tête MTP (qwen4exp_mtp.TeteMTPQwen4Exp : fichier à part, ou couche « nextn » du GGUF) et la
        branche sur le modèle (crochet de chaque passe) ; refusée (fichier illisible, autres dimensions) : le modèle
        reste servi sans MTP, la raison dans mtp_raison."""
        from ..catalogue import ModeleNonPrisEnCharge
        from .qwen4exp_mtp import TeteMTPQwen4Exp
        try:
            if chemin_mtp:
                tete = TeteMTPQwen4Exp(self.modele, chemin_mtp, self.journal)
            else:
                tete = TeteMTPQwen4Exp.couche_nextn(self.modele, couche, self.journal)
        except (ModeleNonPrisEnCharge, OSError, ValueError, KeyError) as e:
            self.mtp, self.mtp_raison = None, str(e)
            self.journal(f"MTP désactivé : {e}")
            return
        self.modele.mtp, self.modele.crochet_mtp = tete, tete.lire
        self.mtp, self.mtp_raison = tete, ""

    @classmethod
    def envelopper(cls, modele, journal=print) -> "Qwen4Exp":
        """L'enveloppe d'un modele.Modele déjà ouvert, dont l'appelant règle lui-même le chargement (outils/profil.py :
        sans préchauffage pour calibrer)."""
        arch = cls(journal)
        arch._adopter(modele)
        return arch

    def _adopter(self, modele) -> None:
        self.modele = modele
        self.chemin = modele.chemin
        self.contexte_max = modele.contexte_max
        self.vocabulaire = int(modele.gguf.tenseurs["token_embd.weight"].dims[1])

    def charger_partie_dense(self, journal=print, prechauffer: bool = True) -> None:
        """Modele.charger, renommé : décode toute la partie dense en mémoire (les experts restent sur le SSD) et, si
        un profil d'usage des experts existe, remplit le cache d'avance avec les plus demandés."""
        self.modele.charger(journal, prechauffer)

    # ---------- passe avant

    def etat_neuf(self) -> Etat:
        return self.modele.etat_neuf()

    def avancer(self, ids: Sequence[int], etat: Etat, images=None, *, tous_les_logits: bool = False):
        if images:
            return self.modele.avancer(ids, etat, tous_les_logits, images=self._verifier_images(images))
        return self.modele.avancer(ids, etat, tous_les_logits)

    def regler_interruption(self, interrompre) -> bool:
        """Lecture de fond interrompue entre deux couches (generateur.py : socles préparés au démarrage)."""
        if not hasattr(self.modele, "interrompre"):                    # un Modele enveloppé par les tests
            return False
        self.modele.interrompre = interrompre
        return True

    points_en_une_passe = True                   # avancer_points : un segment lu d'un trait (modele.Modele.avancer_points)

    def avancer_points(self, ids: Sequence[int], etat: Etat, points: Sequence[int]):
        lire = getattr(self.modele, "avancer_points", None)                # un Modele enveloppé par les tests : coupée
        if not callable(lire):
            return super().avancer_points(ids, etat, points)
        return lire([int(i) for i in ids], etat, [int(c) for c in points])

    def _verifier_images(self, images) -> list[tuple]:
        """Les ImageEncodee du prompt, vérifiées (qwen35.verifier_images) ; refus clair sans projecteur branché, ou si
        la M-RoPE de l'en-tête n'est pas celle que blocs/qsa.py calcule ([11, 11, 10, 0], 64 dimensions)."""
        if not self.vision:
            raise ValueError("qwen4exp : aucun projecteur de vision branché (vision.qwen35.Projecteur.brancher)")
        from .qwen35 import verifier_images
        meta = self.meta
        sections = tuple(int(s) for s in (meta.get("qwen4exp.rope.dimension_sections") or ()))
        sections += (0,) * (4 - len(sections))
        if sections != (11, 11, 10, 0) or int(meta.get("qwen4exp.rope.dimension_count", 64)) != 64:
            raise ValueError(f"qwen4exp : rope.dimension_sections = {list(sections)} : les images ne se lisent ici "
                             f"qu'avec [11, 11, 10, 0] sur 64 dimensions (blocs/qsa.py)")
        return verifier_images(images, int(meta["qwen4exp.embedding_length"]), "qwen4exp")

    # ---------- décodage spéculatif (tête MTP : qwen4exp_mtp.py ; vérification exacte : modele.Modele.verifier)

    def verifier(self, ids: Sequence[int], etat: Etat):
        from ..lignes_exactes import NT_EXACT
        if len(ids) > NT_EXACT:
            return super().verifier(ids, etat)
        return self.modele.verifier([int(i) for i in ids], etat)

    # Brouillon par copie du contexte (generateur.py, copie.py) : la vérification exacte (Modele.verifier) sert aussi
    # aux suites recopiées du prompt ; jusqu'à lignes_exactes.NT_EXACT jetons en une passe
    brouillon_copie = True

    def retenir(self, etat: Etat, n: int) -> None:
        if getattr(self, "_avant_verification", None) is not None:          # repli générique d'Architecture
            return super().retenir(etat, n)
        self.modele.retenir(etat, n)

    @property
    def octets_par_jeton_extra(self) -> int:
        """Octets par jeton du cache de la tête MTP (une couche QSA de plus) : contexte.mesurer les ajoute."""
        if self.mtp is None:
            return 0
        return 2 * (256 + 256) * 2 + 128 * 4 + 128 * 4 // 4

    # ---------- mémoire

    def changer_memoire(self, memoire: str) -> dict:
        return self.modele.changer_memoire(memoire)

    def regler_bonus(self, bonus_gio: float) -> dict | None:
        """Réglage « auto » (generateur.py, pression.py) : Modele.regler_bonus."""
        regler = getattr(self.modele, "regler_bonus", None)                 # un Modele enveloppé par les tests : rien
        return regler(bonus_gio, journal=self.journal) if callable(regler) else None

    @property
    def bonus_gio(self) -> float:
        return float(getattr(self.modele, "bonus_gio", 0.0))

    @property
    def memoire(self) -> str:
        return self.modele.memoire

    @property
    def instantanes(self) -> int:
        return self.modele.instantanes

    @property
    def budget_experts_gio(self) -> float:
        return self.modele.budget_experts_gio

    @property
    def experts(self):
        return self.modele.experts

    # ---------- contexte long et socles sur le disque (contexte.py, generateur.py ; décembre 2026)

    contexte_extensible = True                    # caches qui grandissent à la demande : --contexte auto (__main__)
    # Sur un PC (ggml, caches pré-alloués, pas extensible) : 64 K au lieu de 32 K pour moins oublier dans une longue
    # conversation. ≈ 26,9 Ko par jeton sur 10 couches d'attention : 1,6 Gio de caches (qwen4exp_f.py réserve ~3 Gio sur
    # la carte au lieu de ~1,3, le reste va aux experts). 128 K ne laisserait que ~2,3 Gio d'experts sur 16 Go.
    contexte_defaut_auto = 65536

    def regler_contexte(self, **reglage) -> None:
        self.modele.regler_contexte(**reglage)

    def preparer_contexte(self, jetons: int, jetons_prompt: int, octets_gardes: int,
                          budget_instantanes: int | None = None, a_lire: int | None = None,
                          agrandir: bool = True, jetons_repris_max: int = 0) -> dict | None:
        preparer = getattr(self.modele, "preparer_contexte", None)          # un Modele enveloppé par les tests : rien
        if not callable(preparer):
            return None
        return preparer(jetons, jetons_prompt, octets_gardes, budget_instantanes, journal=self.journal,
                        a_lire=a_lire, agrandir=agrandir, jetons_repris_max=jetons_repris_max)

    def budget_nominal(self, memoire: str | None = None) -> float:
        return self.modele.budget_nominal(memoire)

    def signature_etat(self) -> str:
        return self.modele.signature_etat()

    def exporter_etat(self, etat: Etat, numpy: bool = True) -> tuple[dict, dict]:
        return self.modele.exporter_etat(etat, numpy=numpy)

    def importer_etat(self, tableaux: dict, meta: dict) -> Etat:
        return self.modele.importer_etat(tableaux, meta)

    @property
    def meta(self) -> dict:
        return self.modele.meta

    def fermer(self) -> None:
        if self.modele is not None:
            self.modele.experts.fermer()
            self.modele.gguf.fermer()
