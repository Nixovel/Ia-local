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

    # ---------- chargement

    def charger(self, gguf, F=None, plan: Plan | None = None) -> None:
        """Ouvre le modèle (Modele : en-tête, diagnostic du catalogue, arène des experts) puis charge sa partie dense
        et préchauffe le cache d'experts. F est ignoré (calcul_interne). Un fichier illisible est refusé par
        catalogue.ModeleNonPrisEnCharge (Modele), une machine sans MLX par calcul.CalculIndisponible."""
        plan = plan if plan is not None else Plan()
        Modele = _classe_modele()
        self.F = F
        self._adopter(Modele(str(gguf.fichiers[0]), memoire=plan.memoire,
                             budget_experts_gio=plan.budget_experts_gio, gguf=gguf))
        self.charger_partie_dense(self.journal)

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

    # ---------- mémoire

    def changer_memoire(self, memoire: str) -> dict:
        return self.modele.changer_memoire(memoire)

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

    def regler_contexte(self, **reglage) -> None:
        self.modele.regler_contexte(**reglage)

    def preparer_contexte(self, jetons: int, jetons_prompt: int, octets_gardes: int,
                          budget_instantanes: int | None = None) -> dict | None:
        preparer = getattr(self.modele, "preparer_contexte", None)          # un Modele enveloppé par les tests : rien
        if not callable(preparer):
            return None
        return preparer(jetons, jetons_prompt, octets_gardes, budget_instantanes, journal=self.journal)

    def budget_nominal(self, memoire: str | None = None) -> float:
        return self.modele.budget_nominal(memoire)

    def signature_etat(self) -> str:
        return self.modele.signature_etat()

    def exporter_etat(self, etat: Etat) -> tuple[dict, dict]:
        return self.modele.exporter_etat(etat)

    def importer_etat(self, tableaux: dict, meta: dict) -> Etat:
        return self.modele.importer_etat(tableaux, meta)

    @property
    def meta(self) -> dict:
        return self.modele.meta

    def fermer(self) -> None:
        if self.modele is not None:
            self.modele.experts.fermer()
            self.modele.gguf.fermer()
