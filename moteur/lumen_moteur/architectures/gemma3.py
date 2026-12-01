# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
gemma3 (Gemma 3 270M, 1B, 4B, 12B, 27B, et leurs versions QAT ; TEXTE seulement), écrite contre l'interface de calcul
F (calcul/interface.py) seulement : lot A4 de docs/multiplateforme.md (§ 8, § 11). La vision des 4B à 27B (tenseurs
v.* et mm.* que certains GGUF, ceux d'Ollama notamment, portent dans le même fichier) est ignorée : rien n'en est
chargé, les tenseurs sont comptés dans Gemma3.ignores.

  lire_hyper(gguf)   la Config lue dans l'en-tête et vérifiée contre les tenseurs, SANS lire les poids ; refuse par
                     catalogue.ModeleNonPrisEnCharge, en français (lecture d'en-tête du catalogue)
  Gemma3             l'Architecture, inscrite pour « gemma3 »
  positions_places(capacite, n)   position que tient chaque place d'un cache à fenêtre après n jetons

En-tête (clés gemma3.*, telles que les écrit le convertisseur de llama.cpp)
  block_count L, embedding_length E, feed_forward_length, attention.head_count H, attention.head_count_kv Hkv,
  attention.key_length D (256 ; H·D ≠ E), attention.value_length, attention.layer_norm_rms_epsilon,
  attention.sliding_window W (512 pour 270M et 1B, 1 024 au-delà), rope.freq_base (1e6, couches globales),
  rope.scaling.type « linear » et rope.scaling.factor (8, couches globales des 4B à 27B), context_length.
  Comme llama.cpp (lu pour comprendre seulement) : le motif n'est pas dans le fichier, il vaut 6 (couches 0 à 4 à
  fenêtre, 5 globale, 6 à 10 à fenêtre…) dès que W > 0, sinon tout est global ; les couches à fenêtre tournent avec la
  base 10 000 (rope.freq_base_swa si le fichier la donne) sans mise à l'échelle ; l'échelle des scores est 1/√D, sauf
  pour le 27B (62 couches), où elle vaut 1/√(E / H) (query_pre_attn_scalar de Gemma 3 27B : 168).
  Facultatives : final_logit_softcapping et attn_logit_softcapping (jamais écrites pour Gemma 3 ; appliquées si
  présentes, comme le ferait le modèle d'origine).

Passe avant (x : flux résiduel (T, E)) :
  x = plongement(ids) · √E ; la sortie est liée aux plongements (output.weight accepté s'il existe)
  couche l :
    h = rms(x, attn_norm)
    q = rope(rms_tête(h·Wq, attn_q_norm)) ; k = rope(rms_tête(h·Wk, attn_k_norm)) ; v = h·Wv (ni normé, ni tourné)
    o = attention(q, K, V, échelle ci-dessus, causale ; fenêtre W sur les couches à fenêtre : clé visible si
        pos_q − pos_k < W) ; GQA
    x = x + rms(o·Wo, post_attention_norm)
    h = rms(x, ffn_norm)
    x = x + rms(ffn_down(gelu_tanh(ffn_gate·h) ⊙ ffn_up·h), post_ffw_norm)
  logits = rms(x, output_norm) · Embᵀ (puis c · tanh(logits / c) si final_logit_softcapping = c)
  Normes : RMSNorm de gain stocké TEL QUEL (plus_un=False). Gemma 3 multiplie par (1 + w) dans transformers, mais le
  convertisseur GGUF a déjà ajouté le 1 : les gains des fichiers valent ~1, comme ceux de gemma4.py. RoPE « neox ».

Cache KV (F.cache_kv, type Plan.type_kv) : par couche, K et V, qui GRANDISSENT à la demande par paliers de PAS_CACHE,
comme dans llama.py (un instantané de conversation ne copie que ce qui est écrit) :
  couches globales  jusqu'à C = min(Plan.contexte, context_length), positions écrites à leur numéro ;
  couches à fenêtre jusqu'à Cf = min(C, W + morceau − 1) places, puis cache circulaire : la position p va à la place
                    p mod Cf ; une requête ne voit que W clés et une passe en écrit au plus Cf − W + 1 (le morceau),
                    donc rien d'utile n'est écrasé ; pos_k (position de chaque place) se déduit de la longueur.
Un jeton de génération passe par F.rejouable (_etape) quand le backend rejoue vraiment (F-ggml) : tous les caches lus
en entier (les places pas encore écrites sont cachées par la causalité), places et positions des caches à fenêtre
données en tenseurs ; le graphe ne se retrace que quand une capacité change (F-mlx puce : mx.compile, lot O2).
Ailleurs (numpy, mlx-cpu) : la passe ordinaire. tronquable : toujours, sauf un cache à fenêtre devenu circulaire, où il faut n − c ≤ Cf − W.

Extensions de backend (F.noyau), avec leur repli générique : « lin_groupe », « rope_qkv » (contrat de llama.py,
appelé sur q et k déjà normés), « porte_haut » (GeGLU tanh).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np

from ..calcul.interface import InterfaceCalcul
from ..catalogue import ModeleNonPrisEnCharge
from ..quants import DECODEURS
from . import Architecture, ArchitectureInconnue, EtatCouches, Plan, inscrire

ARCH = "gemma3"
PAS_CACHE = 256        # palier de capacité des caches K et V, en jetons
MORCEAU = 512          # jetons lus par passe (borne aussi les caches à fenêtre : Cf = W + MORCEAU − 1)
MORCEAU_PUCE = 1024    # F-mlx puce : chaque passe y déquantifie les matrices en float16 (voir llama.py, gemma4.py)
RELAIS_PUCE = 6        # génération sur F-mlx : F.calculer_async toutes les 6 couches (comme gemma4.py)
MOTIF = 6              # llama.cpp (set_swa_pattern(6)) : 5 couches à fenêtre, puis 1 globale
BASE_FENETRE = 10000.0       # rope_freq_base_train_swa de llama.cpp pour gemma3
COUCHES_27B = 62             # llama.cpp reconnaît le 27B à ses 62 couches (échelle 1/√(E / H))
NUMPY_MAX_OCTETS = 2_000_000_000   # au-delà, la référence numpy refuse le modèle (réservée aux miniatures)
TYPES_KV = ("f16", "f32", "q8_0")
FAMILLES_IGNOREES = (("v.", "vision"), ("mm.", "vision"))

PAR_COUCHE = ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output",
              "post_attention_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm")
NORMES = ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")


@dataclass(frozen=True)
class Config:
    """Ce que gemma3 lit de l'en-tête (voir l'en-tête du module)."""

    couches: int
    plongement: int            # E
    ff: int
    tetes: int                 # H
    tetes_kv: int              # Hkv
    dim_k: int                 # D (key_length)
    dim_v: int
    vocabulaire: int
    contexte: int              # context_length
    eps: float
    a_fenetre: tuple[bool, ...]   # par couche : True = fenêtre glissante
    fenetre: int               # W (0 : aucune couche à fenêtre)
    rope_dims: int
    rope_base: float           # couches globales
    rope_echelle: float        # couches globales : 1 / rope.scaling.factor en interpolation linéaire
    rope_base_fen: float       # couches à fenêtre (échelle 1)
    echelle_attention: float
    lies: bool
    softcap_final: float | None = None
    softcap_attention: float | None = None
    ignores: tuple[tuple[str, int], ...] = ()     # famille (vision) → nombre de tenseurs laissés de côté


def _refus(meta: dict, message: str) -> ModeleNonPrisEnCharge:
    nom = meta.get("general.name") or ARCH
    return ModeleNonPrisEnCharge(f"{nom} : {message}")


def lire_hyper(gguf) -> Config:
    """La Config d'un GGUF gemma3 (gguf.ouvrir ; la lecture légère suffit : clés et dimensions des tenseurs
    seulement). Refuse par ModeleNonPrisEnCharge, en français : clé ou tenseur absent, forme fausse, tenseur inattendu
    (hors vision), format que quants.py ne décode pas, mise à l'échelle YaRN, têtes kv variables."""
    m = gguf.meta
    if m.get("general.architecture") != ARCH:
        raise ArchitectureInconnue(f"architecture « {m.get('general.architecture')} » : architectures/gemma3.py lit "
                                   f"{ARCH}")
    t = gguf.tenseurs

    def cle(nom: str, defaut=None, *, obligatoire: bool = False):
        v = m.get(f"{ARCH}.{nom}", defaut)
        if v is None and obligatoire:
            raise _refus(m, f"clé {ARCH}.{nom} absente de l'en-tête (fichier GGUF incomplet)")
        return v

    def entier(nom: str, defaut=None, *, obligatoire: bool = False, zero: bool = False) -> int | None:
        v = cle(nom, defaut, obligatoire=obligatoire)
        if v is None:
            return None
        if isinstance(v, (list, tuple)):
            if not v or len(set(v)) != 1:
                raise _refus(m, f"{ARCH}.{nom} varie d'une couche à l'autre ({sorted(set(v))}) : pas encore pris en "
                                f"charge (Gemma 3n ?)")
            v = v[0]
        if (isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v
                or int(v) < (0 if zero else 1)):
            raise _refus(m, f"{ARCH}.{nom} = {v!r} : entier {'positif ou nul' if zero else 'positif'} attendu")
        return int(v)

    L = entier("block_count", obligatoire=True)
    E = entier("embedding_length", obligatoire=True)
    H = entier("attention.head_count", obligatoire=True)
    Hkv = entier("attention.head_count_kv", H)
    contexte = entier("context_length", obligatoire=True)
    eps = cle("attention.layer_norm_rms_epsilon", obligatoire=True)
    if H % Hkv:
        raise _refus(m, f"{H} têtes de requêtes pour {Hkv} têtes kv : il faut un multiple (GQA)")
    if cle("attention.key_length") is None and E % H:
        raise _refus(m, f"{ARCH}.attention.key_length absente et {E} n'est pas divisible par {H} têtes")
    D = entier("attention.key_length", E // H)
    Dv = entier("attention.value_length", D)

    # Fenêtre glissante : motif fixe de llama.cpp (6) dès que W > 0
    W = entier("attention.sliding_window", 0, zero=True)
    a_fenetre = tuple(bool(W) and l % MOTIF < MOTIF - 1 for l in range(L))
    motif = cle("attention.sliding_window_pattern")
    if motif is not None:
        if isinstance(motif, (list, tuple)):
            lu = tuple(bool(b) for b in motif[:L])
        else:
            n = int(motif)
            lu = tuple(n > 1 and l % n < n - 1 for l in range(L))
        if lu != a_fenetre:
            raise _refus(m, f"{ARCH}.attention.sliding_window_pattern ne suit pas le motif de Gemma 3 (5 couches à "
                            f"fenêtre pour 1 globale) : variante pas encore prise en charge")

    # RoPE : neox ; couches globales : base rope.freq_base, interpolation linéaire possible ; YaRN refusée
    rope_dims = entier("rope.dimension_count", D)
    if rope_dims % 2 or rope_dims > D:
        raise _refus(m, f"{ARCH}.rope.dimension_count = {rope_dims} : pair et au plus {D} attendu")
    type_echelle = str(cle("rope.scaling.type", "none") or "none").lower()
    if type_echelle not in ("none", "linear"):
        raise _refus(m, f"mise à l'échelle RoPE « {type_echelle} » pas encore prise en charge (YaRN n'est pas dans "
                        f"l'interface F)")
    facteur = cle("rope.scaling.factor") if type_echelle == "linear" else None
    echelle = 1.0
    if facteur is not None:
        if float(facteur) <= 0:
            raise _refus(m, f"facteur de mise à l'échelle RoPE {facteur!r} : positif attendu")
        echelle = 1.0 / float(facteur)

    # Tenseurs : présence, formes (ordre NumPy = dims retournées), formats ; vision ignorée ; rien d'autre
    attendus: set[str] = set()

    def forme(nom: str) -> tuple[int, ...] | None:
        x = t.get(nom)
        return None if x is None else tuple(int(d) for d in reversed(x.dims))

    def exiger(nom: str, attendue: tuple[int, ...] | None = None) -> tuple[int, ...]:
        f = forme(nom)
        if f is None:
            raise _refus(m, f"tenseur {nom} absent du fichier")
        if attendue is not None and f != attendue:
            raise _refus(m, f"tenseur {nom} de forme {f}, attendu {attendue} d'après l'en-tête")
        if t[nom].nom_type not in DECODEURS:
            raise _refus(m, f"tenseur {nom} au format {t[nom].nom_type}, pas encore décodé (quants.py)")
        attendus.add(nom)
        return f

    V, E_emb = exiger("token_embd.weight")
    if E_emb != E:
        raise _refus(m, f"token_embd.weight de largeur {E_emb}, {ARCH}.embedding_length = {E}")
    lies = "output.weight" not in t
    if not lies:
        exiger("output.weight", (V, E))
    exiger("output_norm.weight", (E,))
    Fh = exiger("blk.0.ffn_gate.weight")[0]
    ff_cle = entier("feed_forward_length")
    if ff_cle is not None and ff_cle != Fh:
        raise _refus(m, f"{ARCH}.feed_forward_length = {ff_cle} mais blk.0.ffn_gate.weight a {Fh} lignes")
    formes = {"attn_norm": (E,), "attn_q": (H * D, E), "attn_k": (Hkv * D, E), "attn_v": (Hkv * Dv, E),
              "attn_q_norm": (D,), "attn_k_norm": (D,), "attn_output": (E, H * Dv), "post_attention_norm": (E,),
              "ffn_norm": (E,), "ffn_gate": (Fh, E), "ffn_up": (Fh, E), "ffn_down": (E, Fh), "post_ffw_norm": (E,)}
    for l in range(L):
        for p in PAR_COUCHE:
            exiger(f"blk.{l}.{p}.weight", formes[p])
    ignores: dict[str, int] = {}
    inattendus = []
    for nom in t:
        if nom in attendus:
            continue
        famille = next((f for prefixe, f in FAMILLES_IGNOREES if nom.startswith(prefixe)), None)
        if famille is None:
            inattendus.append(nom)
        else:
            ignores[famille] = ignores.get(famille, 0) + 1
    if inattendus:
        inattendus.sort()
        reste = f" (et {len(inattendus) - 4} autres)" if len(inattendus) > 4 else ""
        raise _refus(m, f"tenseurs inattendus, qui changeraient le calcul : {', '.join(inattendus[:4])}{reste}")

    softcap = float(cle("final_logit_softcapping", 0.0) or 0.0)
    softcap_att = float(cle("attn_logit_softcapping", 0.0) or 0.0)
    echelle_att = (E / H) ** -0.5 if L == COUCHES_27B else D ** -0.5
    return Config(couches=L, plongement=E, ff=Fh, tetes=H, tetes_kv=Hkv, dim_k=D, dim_v=Dv, vocabulaire=V,
                  contexte=contexte, eps=float(eps), a_fenetre=a_fenetre, fenetre=W, rope_dims=rope_dims,
                  rope_base=float(cle("rope.freq_base", 10000.0)), rope_echelle=echelle,
                  rope_base_fen=float(cle("rope.freq_base_swa", BASE_FENETRE)), echelle_attention=echelle_att,
                  lies=lies, softcap_final=softcap or None, softcap_attention=softcap_att or None,
                  ignores=tuple(sorted(ignores.items())))


def positions_places(capacite: int, n: int) -> np.ndarray:
    """Position que tient chaque place d'un cache de `capacite` places après l'écriture des positions 0 … n − 1 à la
    place p mod capacite (i32). n ≤ capacite : la place s tient s (les places s ≥ n, pas encore écrites, gardent leur
    numéro : la causalité les cache) ; au-delà, la dernière position écrite à chaque place."""
    s = np.arange(capacite, dtype=np.int64)
    if n <= capacite:
        return s.astype(np.int32)
    return (s + capacite * ((n - 1 - s) // capacite)).astype(np.int32)


def _arrondi(n: int, pas: int) -> int:
    return -(-n // pas) * pas


@inscrire(ARCH)
class Gemma3(Architecture):
    """Gemma 3, texte (voir l'en-tête du module)."""

    morceau: int = MORCEAU
    rejouer: bool = True           # un jeton de génération par F.rejouable (graphe tracé une fois par capacité de cache)
    relais: int = 0                # génération hors rejeu : F.calculer_async toutes les `relais` couches (0 : jamais)

    def __init__(self):
        self.config: Config | None = None
        self.plan = Plan()
        self.couches: list[dict[str, Any]] = []
        self.ignores: dict[str, int] = {}
        self.capacite_max = 0
        self.capacite_fenetre = 0

    # ---------- chargement

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        if F is None:
            raise ModeleNonPrisEnCharge("architectures/gemma3.py calcule avec l'interface F : backend de calcul requis")
        plan = replace(plan) if plan is not None else Plan()      # copie : changer_memoire la modifie
        if plan.type_kv not in TYPES_KV:
            raise ValueError(f"Plan.type_kv = {plan.type_kv!r} : {', '.join(TYPES_KV)}")
        cfg = lire_hyper(gguf)
        octets = sum(int(getattr(t, "nb_octets", 0)) for nom, t in gguf.tenseurs.items()
                     if not nom.startswith(("v.", "mm.")))
        if getattr(F, "exact", False) and octets > NUMPY_MAX_OCTETS:
            raise ModeleNonPrisEnCharge(f"{octets / 1e9:.1f} Go de poids : la référence numpy (poids décodés en float32, "
                                        f"calcul en float64) est réservée aux miniatures ; prendre ggml-cpu ou mlx")
        if plan.type_kv == "q8_0" and (cfg.tetes_kv * cfg.dim_k % 32 or cfg.tetes_kv * cfg.dim_v % 32):
            raise ModeleNonPrisEnCharge(f"cache KV q8_0 : largeur {cfg.tetes_kv * cfg.dim_k} non multiple de 32 ; "
                                        f"prendre type_kv f16")
        self.F, self.plan, self.config = F, plan, cfg
        self.ignores = dict(cfg.ignores)
        fichiers = getattr(gguf, "fichiers", None)
        self.chemin = str(fichiers[0]) if fichiers else ""
        self.contexte_max, self.vocabulaire = cfg.contexte, cfg.vocabulaire
        self.mtp, self.vision = None, False
        if getattr(F, "nom", "") == "mlx":
            if self.morceau == MORCEAU:
                self.morceau = MORCEAU_PUCE
            self.relais = RELAIS_PUCE
        self.capacite_max = max(1, min(int(plan.contexte), cfg.contexte))
        self.capacite_fenetre = (min(self.capacite_max, cfg.fenetre + max(1, int(self.morceau)) - 1)
                                 if cfg.fenetre else self.capacite_max)

        def p(nom: str, dense: bool = False, ou: str | None = None):
            try:
                return F.poids(gguf, nom, dense=dense, ou=ou)
            except (ValueError, TypeError) as e:
                raise _refus(gguf.meta, f"tenseur {nom} illisible par le backend {getattr(F, 'nom', '?')} : {e}") from e

        self.emb = p("token_embd.weight")
        self.sortie = self.emb if cfg.lies else p("output.weight")
        self.norme = p("output_norm.weight", True)
        self.echelle_plongements = math.sqrt(cfg.plongement)
        self.couches = []
        for l in range(cfg.couches):
            ou = None if plan.couches_sur_carte is None else ("carte" if l < plan.couches_sur_carte else "cpu")
            b = f"blk.{l}."
            c: dict[str, Any] = {nom: p(b + nom + ".weight", nom in NORMES, ou) for nom in PAR_COUCHE}
            fen = cfg.a_fenetre[l]
            c["a_fenetre"] = fen
            c["rope"] = (dict(base=cfg.rope_base_fen, echelle=1.0) if fen else
                         dict(base=cfg.rope_base, echelle=cfg.rope_echelle))
            self.couches.append(c)
        self._lin_groupe = F.noyau("lin_groupe", lambda x, poids, biais: [F.lin(x, w, b) for w, b in zip(poids, biais)])
        self._porte_haut = F.noyau("porte_haut",
                                   lambda x, porte, haut, act: F.geglu(F.lin(x, porte), F.lin(x, haut), "tanh"))
        self._rope_qkv = F.noyau("rope_qkv", self._rope_qkv_generique)
        # RMSNorm et projections en un lancement (F-mlx, en génération) ; repli : la norme, puis les extensions
        self._norme_lin_groupe = F.noyau("norme_lin_groupe", lambda x, wn, eps, poids, biais: self._lin_groupe(
            F.rms_norm(x, wn, eps=eps), poids, biais))
        self._norme_porte_haut = F.noyau("norme_porte_haut", lambda x, wn, eps, porte, haut, act: self._porte_haut(
            F.rms_norm(x, wn, eps=eps), porte, haut, act))
        self._etape_rejouee = F.rejouable(self._etape)
        self.rejouer = type(F).rejouable is not InterfaceCalcul.rejouable

    # ---------- états

    @property
    def instantanes(self) -> int:
        return 2 if self.plan.memoire == "econome" else 4

    def changer_memoire(self, memoire: str) -> dict:
        """« econome » : 2 instantanés de conversation au lieu de 4 (les caches KV sont la seule mémoire variable)."""
        if memoire not in ("rapide", "econome"):
            raise ValueError(f"mémoire « {memoire} » : rapide ou econome")
        self.plan.memoire = memoire
        return {"memoire": memoire, "pris_en_compte": True, "instantanes_max": self.instantanes}

    def etat_neuf(self) -> EtatCouches:
        """Caches vides (capacité 0) : ils sont créés au premier avancer, à la taille du prompt."""
        return EtatCouches(self.F, [{"K": None, "V": None} for _ in range(self.config.couches)])

    def _circulaire_possible(self) -> bool:
        return any(self.config.a_fenetre) and self.capacite_fenetre < self.capacite_max

    def tronquable(self, n: int, c: int) -> bool:
        """Caches globaux et caches à fenêtre encore linéaires (n ≤ Cf) : toujours. Cache à fenêtre circulaire : les
        places réécrites par les positions c … n − 1 doivent rester invisibles d'une requête placée après c, et celles
        des W − 1 positions avant c intactes : il faut n − c ≤ Cf − W."""
        if not 0 < c <= n:
            return False
        cf = self.capacite_fenetre
        return not self._circulaire_possible() or n <= cf or n - c <= cf - self.config.fenetre

    def tronquer(self, etat: EtatCouches, c: int) -> EtatCouches:
        if not self.tronquable(etat.longueur, c):
            raise ValueError(f"tronquer : {c} jetons sur {etat.longueur}")
        copie = etat.copie()
        copie.longueur, copie.ids = c, list(etat.ids[:c])
        return copie

    def _cap(self, kv: dict) -> int:
        return 0 if kv["K"] is None else int(self.F.forme(kv["K"])[0])

    def capacite(self, etat: EtatCouches, fenetre: bool = False) -> int:
        """Places des caches des couches globales (fenetre=False) ou à fenêtre de `etat` (0 s'il n'y en a pas)."""
        for c, kv in zip(self.couches, etat.couches):
            if c["a_fenetre"] == fenetre:
                return self._cap(kv)
        return 0

    def _reserver(self, etat: EtatCouches, besoin: int) -> None:
        """Garantit la place de `besoin` positions : les caches globaux grandissent jusqu'à capacite_max, ceux des
        couches à fenêtre jusqu'à capacite_fenetre (au moins de moitié, par paliers de PAS_CACHE), en ne recopiant que
        les etat.longueur positions utiles (un cache qui grandit est encore linéaire). Refuse au-delà de capacite_max."""
        if besoin > self.capacite_max:
            raise ValueError(f"contexte dépassé : {besoin} jetons pour {self.capacite_max} au plus (Plan.contexte = "
                             f"{self.plan.contexte}, {ARCH}.context_length = {self.config.contexte})")
        F, cfg, n = self.F, self.config, etat.longueur
        largeurs = {"K": cfg.tetes_kv * cfg.dim_k, "V": cfg.tetes_kv * cfg.dim_v}
        utiles = F.entree(np.arange(n, dtype=np.int32)) if n else None
        nouveaux = []
        for c, kv in zip(self.couches, etat.couches):
            cible = self.capacite_fenetre if c["a_fenetre"] else self.capacite_max
            cap, voulu = self._cap(kv), min(besoin, cible)
            if voulu <= cap:
                continue
            neuve = min(cible, _arrondi(max(voulu, cap + cap // 2), PAS_CACHE))
            for nom, largeur in largeurs.items():
                cache = F.cache_kv(neuve, largeur, self.plan.type_kv)
                if n:
                    # set_rows attend des valeurs f32 : un cache f16 ou q8_0 relu en f32 se réécrit à l'identique
                    cache = F.set_rows(cache, utiles, F.convertir(F.vue(kv[nom], 0, 0, n), "f32"))
                kv[nom] = cache
                nouveaux.append(cache)
        if nouveaux:
            F.calculer(*nouveaux)              # les anciens caches peuvent partir tout de suite

    def _pas(self) -> int:
        """Jetons par passe : self.morceau, au plus Cf − W + 1 quand un cache à fenêtre peut devenir circulaire, pour
        qu'une passe n'écrase aucune clé encore visible."""
        pas = max(1, int(self.morceau))
        if self._circulaire_possible():
            pas = min(pas, self.capacite_fenetre - self.config.fenetre + 1)
        if pas < 1:
            raise ValueError(f"gemma3 : cache à fenêtre trop petit pour une fenêtre de {self.config.fenetre} jetons")
        return pas

    # ---------- passe avant

    def avancer(self, ids: Sequence[int], etat: EtatCouches, images=None, *, tous_les_logits: bool = False):
        if images is not None:
            raise ValueError("gemma3 : les images ne sont pas lues par le moteur multiplateforme (vision non écrite) ; "
                             "texte seulement")
        ids = [int(i) for i in ids]
        if not ids:
            raise ValueError("avancer : au moins un jeton")
        if min(ids) < 0 or max(ids) >= self.vocabulaire:
            raise ValueError(f"avancer : identifiant de jeton hors de [0, {self.vocabulaire})")
        self._reserver(etat, etat.longueur + len(ids))
        if len(ids) == 1 and not tous_les_logits and self.rejouer:
            return self._un_jeton(ids[0], etat)
        pas = self._pas()
        sorties = []
        for a in range(0, len(ids), pas):
            bout = ids[a : a + pas]
            z = self._passe(bout, etat, tous_les_logits or a + len(bout) == len(ids), tous_les_logits)
            if z is not None:
                sorties.append(z)
        return sorties[0] if len(sorties) == 1 else np.concatenate(sorties, axis=0)

    def _rope_qkv_generique(self, q, k, v, pos, cache, *, H, Hkv, D, Dv, dims, mode, base, echelle, facteurs):
        """Repli de l'extension « rope_qkv » (contrat de llama.py) : (rope(q) (T, H, D), rope(k) (T, Hkv·D), v)."""
        F = self.F
        T = F.forme(q)[0]
        q = F.rope(F.reshape(q, (T, H, D)), pos, dims=dims, mode=mode, base=base, echelle=echelle, facteurs=facteurs)
        k = F.rope(F.reshape(k, (T, Hkv, D)), pos, dims=dims, mode=mode, base=base, echelle=echelle, facteurs=facteurs)
        return q, F.reshape(k, (T, Hkv * D)), v

    def _corps(self, x, pos, caches: list, acces: dict, pos_q=None, relais: int = 0):
        """Les couches sur x (T, E) aux positions `pos` (T,). caches = [K0, V0, K1, V1, …] (la liste reçoit les
        tenseurs écrits). acces[a_fenetre] = (places, vue, pos_k) : où écrire les T nouvelles clés, combien de places
        lire (vue), et leurs positions (None : 0 … vue − 1). relais > 0 : F.calculer_async(x) toutes les `relais`
        couches (jamais dans une fonction rejouée). Rend x."""
        F, cfg = self.F, self.config
        T = F.forme(x)[0]
        H, Hkv, D, Dv, eps = cfg.tetes, cfg.tetes_kv, cfg.dim_k, cfg.dim_v, cfg.eps
        for l, c in enumerate(self.couches):
            if relais and l and l % relais == 0:
                F.calculer_async(x)                     # la puce calcule ces couches pendant que Python écrit la suite
            fen = c["a_fenetre"]
            places, vue, pos_k = acces[fen]
            q, k, v = self._norme_lin_groupe(x, c["attn_norm"], eps, (c["attn_q"], c["attn_k"], c["attn_v"]),
                                             (None, None, None))
            q = F.reshape(F.rms_norm(F.reshape(q, (T, H, D)), c["attn_q_norm"], eps=eps), (T, H * D))
            k = F.reshape(F.rms_norm(F.reshape(k, (T, Hkv, D)), c["attn_k_norm"], eps=eps), (T, Hkv * D))
            q, k, v = self._rope_qkv(q, k, v, pos, caches[2 * l], H=H, Hkv=Hkv, D=D, Dv=Dv, dims=cfg.rope_dims,
                                     mode="neox", facteurs=None, **c["rope"])
            caches[2 * l] = K = F.set_rows(caches[2 * l], places, k)
            caches[2 * l + 1] = V = F.set_rows(caches[2 * l + 1], places, v)
            K = F.reshape(F.vue(K, 0, 0, vue), (vue, Hkv, D))                              # vues prises APRÈS l'écriture
            V = F.reshape(F.vue(V, 0, 0, vue), (vue, Hkv, Dv))
            o = F.attention(q, K, V, echelle=cfg.echelle_attention, causale=True,
                            fenetre=cfg.fenetre if fen else None, softcap=cfg.softcap_attention, pos_q=pos_q,
                            pos_k=pos_k)                                                    # (T, H, Dv)
            y = F.lin(F.reshape(o, (T, H * Dv)), c["attn_output"])
            x = F.add(x, F.rms_norm(y, c["post_attention_norm"], eps=eps))
            y = F.lin(self._norme_porte_haut(x, c["ffn_norm"], eps, c["ffn_gate"], c["ffn_up"], "gelu"), c["ffn_down"])
            x = F.add(x, F.rms_norm(y, c["post_ffw_norm"], eps=eps))
        return x

    def _logits(self, x):
        F, cfg = self.F, self.config
        z = F.lin(F.rms_norm(x, self.norme, eps=cfg.eps), self.sortie)
        if cfg.softcap_final:
            z = F.scale(F.tanh(F.scale(z, 1.0 / cfg.softcap_final)), cfg.softcap_final)
        return z

    def _plonger(self, ids):
        return self.F.scale(self.F.get_rows(self.emb, ids), self.echelle_plongements)

    def _etape(self, ids, pos, fenetre: list, caches: list):
        """Un jeton de génération, en pur graphe pour F.rejouable : ids (1,) et pos (1,) i32 ; fenetre = [places (1,),
        positions des places (Cf,)] des caches à fenêtre ([] s'il n'y en a pas) ; tous les caches lus en entier (vue
        de taille fixe : les places pas encore écrites sont cachées par la causalité). Ne dépend que des formes : le
        graphe se rejoue tant que les capacités ne changent pas. Rend (logits, caches)."""
        F = self.F
        caches = list(caches)
        acces = {}
        for c, l in zip(self.couches, range(0, len(caches), 2)):
            if c["a_fenetre"] not in acces:
                cap = F.forme(caches[l])[0]
                acces[c["a_fenetre"]] = (fenetre[0], cap, fenetre[1]) if c["a_fenetre"] else (pos, cap, None)
        x = self._corps(self._plonger(ids), pos, caches, acces, pos_q=pos)
        return self._logits(x), caches

    def _acces_fenetre(self, etat: EtatCouches, p0: int, n: int) -> tuple | None:
        """(places, capacité, positions des places) des caches à fenêtre pour écrire les positions p0 … n − 1 ; None
        sans couche à fenêtre."""
        cap = self.capacite(etat, fenetre=True)
        if not cap:
            return None
        pos = np.arange(p0, n, dtype=np.int32)
        return pos % cap if n > cap else pos, cap, positions_places(cap, n)

    def _un_jeton(self, i: int, etat: EtatCouches):
        F = self.F
        n = etat.longueur + 1
        caches = [c[nom] for c in etat.couches for nom in ("K", "V")]
        fen = self._acces_fenetre(etat, etat.longueur, n)
        fenetre = [] if fen is None else [F.entree(fen[0]), F.entree(fen[2])]
        z, caches = self._etape_rejouee(F.entree(np.array([i], dtype=np.int32)),
                                        F.entree(np.array([etat.longueur], dtype=np.int32)), fenetre, caches)
        for l, c in enumerate(etat.couches):
            c["K"], c["V"] = caches[2 * l], caches[2 * l + 1]
        z = F.vers_numpy(z)
        etat.longueur = n
        etat.ids.append(i)
        return z

    def _passe(self, ids: list[int], etat: EtatCouches, logits: bool, tous: bool):
        """Une passe sur `ids` (au plus _pas() jetons) : écrit leurs clés et valeurs dans les caches, met etat à jour,
        et rend les logits (du dernier jeton, ou de tous si `tous`) si `logits`, sinon None."""
        F = self.F
        T, p0 = len(ids), etat.longueur
        n = p0 + T
        pos = F.entree(np.arange(p0, n, dtype=np.int32))
        acces = {False: (pos, n, None)}
        fen = self._acces_fenetre(etat, p0, n)
        if fen is not None:
            places, cap, positions = fen
            acces[True] = (pos, n, None) if n <= cap else (F.entree(places), cap, F.entree(positions))
        x = self._plonger(F.entree(np.asarray(ids, dtype=np.int32)))                      # (T, E)
        caches = [kv[nom] for kv in etat.couches for nom in ("K", "V")]
        x = self._corps(x, pos, caches, acces, pos_q=pos, relais=self.relais if T == 1 else 0)
        for l, kv in enumerate(etat.couches):
            kv["K"], kv["V"] = caches[2 * l], caches[2 * l + 1]
        z = None
        if logits:
            if not tous:
                x = F.vue(x, 0, T - 1, T)
            z = self._logits(x)                                                          # (1 ou T, V)
            F.calculer(z, *caches)
            z = F.vers_numpy(z)
        else:
            F.calculer(*caches)
        etat.longueur = n
        etat.ids.extend(ids)
        return z

    def fermer(self) -> None:
        liberer = getattr(getattr(self, "_etape_rejouee", None), "liberer", None)
        if liberer is not None:
            liberer()                                   # graphes rejoués de F-ggml
        self._etape_rejouee = None
        self.couches, self.emb, self.sortie, self.norme = [], None, None, None


__all__ = ["ARCH", "Config", "Gemma3", "MORCEAU", "MOTIF", "PAS_CACHE", "lire_hyper", "positions_places"]
