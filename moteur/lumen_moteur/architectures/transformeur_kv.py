# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Socle commun des architectures du lot A7 (phi3.py, mistral3.py, gptoss.py, deepseek2.py), écrit contre l'interface
de calcul F (calcul/interface.py), sans MLX ni ggml : docs/multiplateforme.md § 4.2 et § 8.

  TransformeurKV      une Architecture dont l'état est fait de caches K (et V) LINÉAIRES, un par couche : la place p
                      tient la position p. Ils grandissent à la demande sans recharger le modèle (capacité arrondie à
                      PAS_CACHE, agrandie d'au moins moitié, jusqu'à min(Plan.contexte, context_length)) ; un long
                      prompt se lit par passes de `morceau` jetons ; un jeton de génération passe par F.rejouable
                      (_etape : l'attention lit tout le cache, de capacité fixe, avec pos_q = la position du jeton ; le
                      graphe ne se retrace que quand la capacité change), seulement sur un backend qui rejoue vraiment.
                      Une sous-classe écrit charger (puis _preparer), _entree, _couches et _sortie ; _par_position au
                      besoin (tenseurs calculés sur l'hôte d'après les positions : température de Ministral 3).
  TransformeurDense   la couche classique (RMSNorm, attention groupée, SwiGLU), avec q, k, v fusionnés ou non, porte
                      et haut fusionnés ou non, biais facultatifs, RoPE partielle, gain de la RoPE et température par
                      position : phi3.py et mistral3.py ne font que lire leur en-tête.
  lire_echelle_rope   mise à l'échelle de la RoPE d'après l'en-tête (YaRN, linéaire, LongRoPE), traduite pour F.rope :
                      facteurs de fréquence (θ_i / facteurs[i]) et gain des dimensions tournées, avec la sémantique de
                      llama.cpp (llama-context.cpp ; rope_yarn et ggml_rope_yarn_corr_dims de ggml).

YaRN sans YaRN dans F : ggml calcule, pour la paire i, θ = θ_interp·(1 − r_i) + θ_extrap·r_i avec θ_interp =
θ_extrap / facteur et la rampe r_i = 1 − clamp((i − bas) / max(0,001, haut − bas), 0, 1) (bornes de correction tirées
de beta_fast et beta_slow) : c'est θ_extrap / f_i avec 1 / f_i = (1 − r_i) / facteur + r_i, soit exactement les
facteurs de fréquence de F.rope. Le gain de YaRN (cos et sin multipliés par mscale) ne porte que sur les dimensions
tournées : sur une tête entièrement tournée, il revient à multiplier les scores par gain² (pris dans l'échelle de
l'attention) ; sur une RoPE partielle, q et k sont multipliés par un vecteur (gain sur les dimensions tournées, 1
ailleurs).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np

from ..calcul.interface import InterfaceCalcul
from ..catalogue import ModeleNonPrisEnCharge
from ..quants import DECODEURS, DECODEURS_A_INSCRIRE
from . import Architecture, EtatCouches, Plan, anticipation

PAS_CACHE = 256        # palier de capacité des caches K et V, en jetons
MORCEAU = 512          # jetons par passe dans une lecture de prompt
MORCEAU_PUCE = 1024    # sur F-mlx puce : moins de passes (chaque passe y déquantifie les matrices), comme llama.py
RELAIS_PUCE = 4        # génération sur F-mlx : F.calculer_async toutes les 4 couches (comme llama.py)
NUMPY_MAX_OCTETS = 2_000_000_000   # au-delà, la référence numpy refuse le modèle (réservée aux miniatures)
TYPES_KV = ("f16", "f32", "q8_0")


def refus(arch: str, meta: dict, message: str) -> ModeleNonPrisEnCharge:
    nom = meta.get("general.name") or arch
    return ModeleNonPrisEnCharge(f"{nom} ({arch}) : {message}")


def format_lisible(arch: str, meta: dict, nom: str, nom_type: str) -> None:
    """Refuse un tenseur dont quants.py ne décode pas (encore) le format, avec la raison."""
    if nom_type in DECODEURS:
        return
    if nom_type in DECODEURS_A_INSCRIRE:
        raise refus(arch, meta, f"tenseur {nom} au format {nom_type} : son décodeur est écrit et vérifié contre ggml "
                                f"(quants.DECODEURS_A_INSCRIRE) mais pas encore inscrit dans quants.DECODEURS (voir "
                                f"quants.py) ; ce modèle sera lisible dès qu'il le sera")
    raise refus(arch, meta, f"tenseur {nom} au format {nom_type}, pas encore décodé (quants.py)")


class Entete:
    """Lecture typée des clés « {arch}.* » et des formes des tenseurs d'un GGUF, avec des refus en français."""

    def __init__(self, gguf, arch: str):
        self.m, self.t, self.arch = gguf.meta, gguf.tenseurs, arch

    def refus(self, message: str) -> ModeleNonPrisEnCharge:
        return refus(self.arch, self.m, message)

    def cle(self, nom: str, defaut: Any = None, *, obligatoire: bool = False) -> Any:
        v = self.m.get(f"{self.arch}.{nom}", defaut)
        if v is None and obligatoire:
            raise self.refus(f"clé {self.arch}.{nom} absente de l'en-tête (fichier GGUF incomplet)")
        return v

    def entier(self, nom: str, defaut: int | None = None, *, obligatoire: bool = False, positif: bool = True):
        v = self.cle(nom, defaut, obligatoire=obligatoire)
        if v is None:
            return None
        if isinstance(v, (list, tuple)):
            if not v or len(set(v)) != 1:
                raise self.refus(f"{self.arch}.{nom} varie d'une couche à l'autre ({sorted(set(v))}) : pas encore "
                                 f"pris en charge")
            v = v[0]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or (positif and int(v) <= 0) \
                or int(v) < 0:
            raise self.refus(f"{self.arch}.{nom} = {v!r} : entier {'positif' if positif else 'positif ou nul'} attendu")
        return int(v)

    def reel(self, nom: str, defaut: float | None = None, *, obligatoire: bool = False) -> float | None:
        v = self.cle(nom, defaut, obligatoire=obligatoire)
        return None if v is None else float(v)

    def forme(self, nom: str) -> tuple[int, ...] | None:
        x = self.t.get(nom)
        return None if x is None else tuple(int(d) for d in reversed(x.dims))

    def a(self, nom: str) -> bool:
        return nom in self.t

    def exiger(self, nom: str, attendue: tuple[int, ...] | None = None) -> tuple[int, ...]:
        f = self.forme(nom)
        if f is None:
            raise self.refus(f"tenseur {nom} absent du fichier")
        if attendue is not None and f != tuple(attendue):
            raise self.refus(f"tenseur {nom} de forme {f}, attendu {tuple(attendue)} d'après l'en-tête")
        format_lisible(self.arch, self.m, nom, self.t[nom].nom_type)
        return f

    def facultatif(self, nom: str, attendue: tuple[int, ...] | None = None) -> bool:
        if nom not in self.t:
            return False
        self.exiger(nom, attendue)
        return True

    def aucun_inattendu(self, attendus: set[str], ignores: Sequence[str] = ()) -> None:
        """Refuse un tenseur que l'architecture ne lirait pas (il changerait le calcul) ; `ignores` : préfixes
        laissés de côté proprement (vision, MTP…)."""
        autres = sorted(n for n in self.t if n not in attendus and not any(n.startswith(p) for p in ignores))
        if autres:
            reste = f" (et {len(autres) - 4} autres)" if len(autres) > 4 else ""
            raise self.refus("tenseurs inattendus : " + ", ".join(autres[:4]) + reste)


# ---------------------------------------------------------------------------------------------------------------
# Mise à l'échelle de la RoPE

@dataclass(frozen=True)
class EchelleRope:
    """Mise à l'échelle de la RoPE lue dans l'en-tête, traduite pour F.rope (voir l'en-tête du module)."""
    type: str                       # « none », « linear », « yarn » ou « longrope » (rope.scaling.type)
    echelle: float = 1.0            # freq_scale de F.rope : interpolation linéaire seulement
    facteurs: np.ndarray | None = None   # (dims/2,) f32 : θ_i divisé par facteurs[i] (YaRN)
    gain: float = 1.0               # cos et sin multipliés par ce gain (mscale net de ggml), dimensions tournées seules
    attn_factor: float = 1.0        # cparams.yarn_attn_factor de llama.cpp (deepseek2 en tire son échelle)
    facteur: float = 1.0            # rope.scaling.factor
    log_mul: float = 0.0            # rope_yarn_log_mul de llama.cpp (clé GGUF ; ÷ 0,1 pour deepseek2)
    origine: int = 0                # rope.scaling.original_context_length (0 : absent)


def _mscale(s: float, m: float) -> float:
    return 1.0 if s <= 1.0 else 0.1 * m * math.log(s) + 1.0


def facteurs_yarn(dims: int, base: float, facteur: float, origine: int, beta_rapide: float = 32.0,
                  beta_lent: float = 1.0, ext: float = 1.0, tronquer: bool = True) -> np.ndarray:
    """Facteurs de fréquence (dims/2,) qui donnent à F.rope les angles de YaRN de ggml (rope_yarn) : 1 / f_i =
    (1 − r_i) / facteur + r_i, r_i la rampe de ggml entre les bornes de correction (floor et ceil si tronquer)."""
    def borne(n_rot: float) -> float:
        return dims * math.log(origine / (n_rot * 2 * math.pi)) / (2 * math.log(base))
    bas, haut = borne(beta_rapide), borne(beta_lent)
    if tronquer:
        bas, haut = math.floor(bas), math.ceil(haut)
    bas, haut = max(0.0, bas), min(dims - 1.0, haut)
    i = np.arange(dims // 2, dtype=np.float64)
    rampe = (1.0 - np.clip((i - bas) / max(0.001, haut - bas), 0.0, 1.0)) * ext
    inverse = (1.0 - rampe) / facteur + rampe
    return (1.0 / inverse).astype(np.float32)


def lire_echelle_rope(e: Entete, dims: int, base: float, *, deepseek: bool = False,
                      tronquer: bool = True) -> EchelleRope:
    """La mise à l'échelle de la RoPE de cet en-tête, avec les règles de llama.cpp (llama-context.cpp) :
      none, longrope   gain = rope.scaling.attn_factor (LongRoPE de Phi-3 : facteurs dans des tenseurs, lus par
                       phi3.py) ;
      linear           echelle = 1 / factor ;
      yarn             facteurs de facteurs_yarn ; yarn_attn_factor = 1 (ou la clé), puis, si
                       rope.scaling.yarn_log_multiplier ≠ 0 : × m(f, ms) / m(f, ms_tout) avec ms_tout = la clé
                       (deepseek2 : la clé ÷ 0,1, et ms = ms_tout) et ms = 1, sinon × m(f, 1) ; puis ÷ (1 + 0,1·ln f) (ggml le remet),
                       × rope.scaling.attn_factor ; gain = yarn_attn_factor · (1 + 0,1·ln f).
    m(s, k) = 1 + 0,1·k·ln s. Refuse un type inconnu. Vérifié contre llama-server (Ollama 0.40.18) sur les
    miniatures de tests/fabrique_a7.py : mistral3 (clé lue telle quelle) et deepseek2 (clé ÷ 0,1) à moins de 1e-3
    de log-probabilité."""
    type_ = str(e.cle("rope.scaling.type", "none") or "none").lower()
    attn_rope = float(e.cle("rope.scaling.attn_factor", 1.0) or 1.0)
    origine = int(e.cle("rope.scaling.original_context_length", 0) or 0)
    if type_ in ("none", "longrope"):
        return EchelleRope(type_, gain=attn_rope, attn_factor=attn_rope, origine=origine)
    facteur = float(e.cle("rope.scaling.factor", 0.0) or e.cle("rope.scale_linear", 0.0) or 0.0)
    if facteur <= 0:
        raise e.refus(f"mise à l'échelle RoPE « {type_} » sans rope.scaling.factor positif")
    if type_ == "linear":
        return EchelleRope("linear", echelle=1.0 / facteur, gain=attn_rope, attn_factor=attn_rope, facteur=facteur,
                           origine=origine)
    if type_ != "yarn":
        raise e.refus(f"mise à l'échelle RoPE « {type_} » pas encore prise en charge (none, linear, yarn, longrope)")
    if origine <= 0:
        origine = int(e.cle("context_length", 0) or 0)
    if origine <= 0:
        raise e.refus("YaRN sans rope.scaling.original_context_length ni context_length")
    ext = float(e.cle("rope.scaling.yarn_ext_factor", -1.0))
    ext = 1.0 if ext < 0 else ext
    attn = float(e.cle("rope.scaling.yarn_attn_factor", 1.0) or 1.0)
    log_mul = float(e.cle("rope.scaling.yarn_log_multiplier", 0.0) or 0.0) / (0.1 if deepseek else 1.0)
    if ext != 0.0:
        if log_mul != 0.0:
            ms, ms_tout = 1.0, log_mul
            if deepseek and ms_tout != 1.0:
                ms = ms_tout
            attn *= _mscale(facteur, ms) / _mscale(facteur, ms_tout)
        else:
            attn *= _mscale(facteur, 1.0)
        attn *= 1.0 / (1.0 + 0.1 * math.log(facteur))
    attn *= attn_rope
    gain = attn * (1.0 + 0.1 * math.log(facteur)) if ext != 0.0 else attn
    facteurs = facteurs_yarn(dims, base, facteur, origine, float(e.cle("rope.scaling.yarn_beta_fast", 32.0)),
                             float(e.cle("rope.scaling.yarn_beta_slow", 1.0)), ext, tronquer)
    return EchelleRope("yarn", facteurs=facteurs, gain=gain, attn_factor=attn, facteur=facteur, log_mul=log_mul,
                       origine=origine)


def swiglu_oai(F: InterfaceCalcul, porte, haut, alpha: float = 1.702, limite: float = 7.0):
    """Activation des experts de gpt-oss (ggml_swiglu_oai) : p = min(porte, L), h = clamp(haut, −L, L),
    p·σ(alpha·p)·(h + 1). Les bornes s'écrivent x − relu(x − L) et x + relu(−x − L) : exactes dans [−L, L] (relu y
    rend 0), au plus un écart d'arrondi au-delà. Formes égales → f32."""
    p = F.sub(porte, F.relu(F.add(porte, -limite)))
    h = F.add(F.sub(haut, F.relu(F.add(haut, -limite))), F.relu(F.sub(F.scale(haut, -1.0), limite)))
    return F.mul(F.mul(p, F.sigmoid(F.scale(p, alpha))), F.add(h, 1.0))


def _arrondi(n: int, pas: int) -> int:
    return -(-n // pas) * pas


class _Lignes:
    """Vue sur les lignes [debut, fin) d'un tenseur 2D du GGUF ouvert `gguf`, sous le même nom : un pseudo-GGUF pour
    F.poids (tenseurs, octets), sans copie. Les lignes d'une matrice GGUF sont contiguës et chacune fait un nombre
    entier de blocs : il suffit de décaler l'offset (F-mlx lit le fichier à cet offset) et de couper les octets."""

    def __init__(self, gguf, nom: str, debut: int, fin: int):
        t = gguf.tenseurs[nom]
        par_ligne = t.nb_octets // t.dims[1]
        self._octets = gguf.octets(nom)[debut * par_ligne : fin * par_ligne]
        self.tenseurs = {nom: replace(t, dims=(t.dims[0], fin - debut), offset=t.offset + debut * par_ligne,
                                      nb_octets=(fin - debut) * par_ligne)}
        self.meta = gguf.meta

    def octets(self, nom: str):
        return self._octets


def poids_lignes(F, gguf, nom: str, debut: int, fin: int, ou: str | None = None):
    """Le Poids des lignes [debut, fin) du tenseur 2D `nom` (porte et haut d'un ffn_up fusionné…), sans copie."""
    return F.poids(_Lignes(gguf, nom, debut, fin), nom, ou=ou)


# ---------------------------------------------------------------------------------------------------------------
# Socle : caches linéaires, passes, jeton rejoué

class TransformeurKV(Architecture):
    """Voir l'en-tête du module. Après charger : self.largeurs[l] = {"K": largeur, "V": largeur} (sans "V" : la
    couche n'a qu'un cache, comme l'attention latente de deepseek2)."""

    morceau: int = MORCEAU
    rejouer: bool = True
    relais: int = 0        # génération hors rejeu : F.calculer_async toutes les `relais` couches (0 : jamais)
    arch: str = "?"

    def __init__(self):
        self.plan = Plan()
        self.largeurs: list[dict[str, int]] = []
        self.capacite_max = 1
        self._etape_rejouee = None

    # ---------- chargement

    def _verifier_plan(self, gguf, F, plan: Plan | None) -> Plan:
        """À appeler au début de charger, avant tout F.poids : backend présent, Plan.type_kv connu, taille permise sur
        la référence numpy. Rend une copie du plan (changer_memoire la modifie)."""
        if F is None:
            raise ModeleNonPrisEnCharge(f"{self.arch} calcule avec l'interface F : backend de calcul requis")
        plan = replace(plan) if plan is not None else Plan()
        if plan.type_kv not in TYPES_KV:
            raise ValueError(f"Plan.type_kv = {plan.type_kv!r} : {', '.join(TYPES_KV)}")
        octets = sum(int(getattr(t, "nb_octets", 0)) for t in gguf.tenseurs.values())
        if getattr(F, "exact", False) and octets > NUMPY_MAX_OCTETS:
            raise ModeleNonPrisEnCharge(f"{octets / 1e9:.1f} Go de poids : la référence numpy (calcul en float64) est "
                                        f"réservée aux miniatures ; prendre ggml-cpu ou mlx")
        return plan

    def _preparer(self, gguf, F, plan: Plan, *, largeurs: list[dict[str, int]], contexte: int,
                  vocabulaire: int) -> None:
        """Fin de charger : largeurs des caches par couche, contexte de l'en-tête, vocabulaire ; prépare le rejeu."""
        if plan.type_kv == "q8_0":
            for l, d in enumerate(largeurs):
                for nom, w in d.items():
                    if w % 32:
                        raise ModeleNonPrisEnCharge(f"{self.arch} : cache KV q8_0, largeur {w} ({nom}, couche {l}) "
                                                    f"non multiple de 32 ; prendre type_kv f16")
        self.F, self.plan, self.largeurs = F, plan, largeurs
        fichiers = getattr(gguf, "fichiers", None)
        self.chemin = str(fichiers[0]) if fichiers else ""
        self.meta = gguf.meta
        self.contexte_max, self.vocabulaire = int(contexte), int(vocabulaire)
        self.capacite_max = max(1, min(int(plan.contexte), int(contexte)))
        self._etape_rejouee = F.rejouable(self._etape)
        # Graphe de capacité fixe seulement si F rejoue vraiment (F-ggml) : ailleurs la passe ordinaire, qui ne lit
        # que les n places écrites (même choix que llama.py).
        self.rejouer = (type(F).rejouable is not InterfaceCalcul.rejouable
                        and getattr(F, "rejeu_generation", True))
        if getattr(F, "nom", "") == "mlx" and self.morceau == MORCEAU:
            self.morceau = MORCEAU_PUCE

    # ---------- à écrire par la sous-classe

    def _entree(self, ids):
        """ids (T,) i32 → flux résiduel (T, E)."""
        raise NotImplementedError

    def _couches(self, x, pos, kv: list[dict], vue: int, pos_q, par_pos: dict):
        """Les couches sur x (T, E) aux positions pos (T,) i32 : chaque couche écrit ses clés dans kv[l] (dictionnaire
        {"K": cache, "V": cache}, remplacés par les tenseurs écrits : self._cache), et lit les `vue` premières places
        (pos_q : positions des requêtes, None : les T dernières de la vue). par_pos : tenseurs de _par_position."""
        raise NotImplementedError

    def _sortie(self, x):
        """Flux résiduel (T, E) → logits (T, V)."""
        raise NotImplementedError

    def _par_position(self, positions: np.ndarray) -> dict:
        """Tenseurs calculés sur l'hôte d'après les positions (T,) des jetons, passés à _couches (par défaut, aucun).
        Dans le rejeu, ils entrent comme arguments : jamais de constante qui dépend de la position."""
        return {}

    # ---------- outils des sous-classes

    def _cache(self, kv: dict, nom: str, pos, valeurs, vue: int, tetes: int, dim: int):
        """Écrit valeurs (T, tetes·dim) aux places pos du cache kv[nom], puis rend ses `vue` premières places en
        (vue, tetes, dim) (vue prise APRÈS l'écriture)."""
        F = self.F
        kv[nom] = F.set_rows(kv[nom], pos, valeurs)
        return F.reshape(F.vue(kv[nom], 0, 0, vue), (vue, tetes, dim))

    def _colonnes(self, y, debut: int, fin: int):
        """Colonnes [debut, fin) de y (T, n), contiguës (une vue suffit pour T = 1)."""
        F = self.F
        v = F.vue(y, 1, debut, fin)
        return v if F.forme(y)[0] == 1 else F.contigu(v)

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
        return EtatCouches(self.F, [{nom: None for nom in d} for d in self.largeurs])

    def tronquable(self, n: int, c: int) -> bool:
        """Toujours (0 < c ≤ n) : caches linéaires, la place p tient la position p."""
        return 0 < c <= n

    def tronquer(self, etat: EtatCouches, c: int) -> EtatCouches:
        if not self.tronquable(etat.longueur, c):
            raise ValueError(f"tronquer : {c} jetons sur {etat.longueur}")
        copie = etat.copie()
        copie.longueur, copie.ids = c, list(etat.ids[:c])
        return copie

    def capacite(self, etat: EtatCouches) -> int:
        K = etat.couches[0]["K"] if etat.couches else None
        return 0 if K is None else int(self.F.forme(K)[0])

    def _reserver(self, etat: EtatCouches, besoin: int) -> None:
        cap = self.capacite(etat)
        if besoin <= cap:
            return
        if besoin > self.capacite_max:
            raise ValueError(f"contexte dépassé : {besoin} jetons pour {self.capacite_max} au plus (Plan.contexte = "
                             f"{self.plan.contexte}, {self.arch}.context_length = {self.contexte_max})")
        F, n = self.F, etat.longueur
        neuve = min(self.capacite_max, _arrondi(max(besoin, cap + cap // 2), PAS_CACHE))
        utiles = F.entree(np.arange(n, dtype=np.int32)) if n else None
        nouveaux = []
        for c, largeurs in zip(etat.couches, self.largeurs):
            for nom, largeur in largeurs.items():
                cache = F.cache_kv(neuve, largeur, self.plan.type_kv)
                if n:
                    cache = F.set_rows(cache, utiles, F.convertir(F.vue(c[nom], 0, 0, n), "f32"))
                c[nom] = cache
                nouveaux.append(cache)
        F.calculer(*nouveaux)

    def _plier(self, couches: list[dict]) -> list:
        return [c[nom] for c, d in zip(couches, self.largeurs) for nom in d]

    def _deplier(self, plats: Sequence) -> list[dict]:
        kv, i = [], 0
        for d in self.largeurs:
            kv.append({nom: plats[i + j] for j, nom in enumerate(d)})
            i += len(d)
        return kv

    def _ranger(self, etat: EtatCouches, kv: list[dict]) -> None:
        for c, k in zip(etat.couches, kv):
            c.update(k)

    # ---------- passe avant

    def avancer(self, ids: Sequence[int], etat: EtatCouches, images=None, *, tous_les_logits: bool = False):
        if images is not None:
            raise ValueError(f"{self.arch} : ce modèle ne lit pas d'images dans le moteur multiplateforme (texte "
                             f"seulement)")
        ids = [int(i) for i in ids]
        if not ids:
            raise ValueError("avancer : au moins un jeton")
        if min(ids) < 0 or max(ids) >= self.vocabulaire:
            raise ValueError(f"avancer : identifiant de jeton hors de [0, {self.vocabulaire})")
        self._reserver(etat, etat.longueur + len(ids))
        if len(ids) == 1 and not tous_les_logits and self.rejouer:
            return self._un_jeton(ids[0], etat)
        sorties = []
        for a in range(0, len(ids), self.morceau):
            bout = ids[a : a + self.morceau]
            z = self._passe(bout, etat, tous_les_logits or a + len(bout) == len(ids), tous_les_logits)
            if z is not None:
                sorties.append(z)
        return sorties[0] if len(sorties) == 1 else np.concatenate(sorties, axis=0)

    def _etape(self, ids, pos, par_pos: dict, caches: list):
        """Un jeton de génération en pur graphe (F.rejouable) : caches de capacité C lus en entier, pos_q = pos (les
        places pas encore écrites sont cachées par la causalité). Rend (logits, caches)."""
        kv = self._deplier(list(caches))
        C = self.F.forme(caches[0])[0]
        x = self._couches(self._entree(ids), pos, kv, C, pos, par_pos)
        return self._sortie(x), self._plier(kv)

    def _un_jeton(self, i: int, etat: EtatCouches):
        F = self.F
        if getattr(F, "anticipation", False) and getattr(self._etape_rejouee, "actif", False):
            # F-mlx, étape rejouée : le jeton suivant (le plus probable) est lancé d'avance (anticipation.py)
            def lancer(ids, p, caches):
                par = self._par_position(np.array([p], dtype=np.int64))
                return self._etape_rejouee(ids, F.entree(np.array([p], dtype=np.int32)), par, caches)
            return anticipation.un_jeton(self, i, etat, lancer, lambda e: self._plier(e.couches),
                                         lambda e, caches: self._ranger(e, self._deplier(caches)), self.capacite(etat))
        par_pos = self._par_position(np.array([etat.longueur], dtype=np.int64))
        z, caches = self._etape_rejouee(F.entree(np.array([i], dtype=np.int32)),
                                        F.entree(np.array([etat.longueur], dtype=np.int32)), par_pos,
                                        self._plier(etat.couches))
        self._ranger(etat, self._deplier(caches))
        z = F.vers_numpy(z)
        etat.longueur += 1
        etat.ids.append(i)
        return z

    def _passe(self, ids: list[int], etat: EtatCouches, logits: bool, tous: bool):
        F = self.F
        T, p0 = len(ids), etat.longueur
        n = p0 + T
        positions = np.arange(p0, n, dtype=np.int64)
        pos = F.entree(positions.astype(np.int32))
        kv = self._deplier(self._plier(etat.couches))
        x = self._couches(self._entree(F.entree(np.asarray(ids, dtype=np.int32))), pos, kv, n, None,
                          self._par_position(positions))
        self._ranger(etat, kv)
        caches = self._plier(etat.couches)
        z = None
        if logits:
            if not tous:
                x = F.vue(x, 0, T - 1, T)
            z = self._sortie(x)
            F.calculer(z, *caches)
            z = F.vers_numpy(z)
        else:
            F.calculer(*caches)
        etat.longueur = n
        etat.ids.extend(ids)
        return z

    def fermer(self) -> None:
        liberer = getattr(self._etape_rejouee, "liberer", None)
        if liberer is not None:
            liberer()
        self._etape_rejouee = None


# ---------------------------------------------------------------------------------------------------------------
# La couche classique (phi3, mistral3)

@dataclass(frozen=True)
class ConfigDense:
    """Hyperparamètres d'un transformeur classique, lus par phi3.py ou mistral3.py."""
    arch: str
    couches: int
    plongement: int                 # E
    ff: int                         # largeur cachée du SwiGLU
    tetes: int                      # H
    tetes_kv: int                   # Hkv
    dim_k: int
    dim_v: int
    vocabulaire: int
    contexte: int
    eps: float
    rope_mode: str                  # « normal » ou « neox »
    rope_dims: int
    rope_base: float
    rope: EchelleRope
    echelle_attention: float        # 1/√dim_k, sauf {arch}.attention.scale
    lies: bool                      # pas de output.weight : la tête reprend token_embd.weight
    qkv_fusionnes: bool             # attn_qkv (q, puis k, puis v) au lieu de attn_q, attn_k, attn_v
    porte_haut_fusionnes: bool      # ffn_up de 2·ff lignes : la porte (SiLU) d'abord, puis le haut
    biais: tuple[str, ...] = ()     # projections à biais (« attn_qkv », « attn_q »…, « attn_output », « ffn_down »…)
    facteurs_rope: str | None = None    # tenseur de facteurs de fréquence (LongRoPE : rope_factors_long.weight…)
    temperature: tuple[float, int] | None = None   # (β, L) : q × (1 + β·ln(1 + ⌊pos / L⌋)) après la RoPE


class TransformeurDense(TransformeurKV):
    """Couche classique contre F (voir l'en-tête du module) ; la sous-classe lit l'en-tête (ConfigDense) puis appelle
    charger_dense."""

    def charger_dense(self, gguf, F, plan: Plan, cfg: ConfigDense) -> None:
        self.cfg = cfg
        self.arch = cfg.arch
        E, H, Hkv, Dk, Dv = cfg.plongement, cfg.tetes, cfg.tetes_kv, cfg.dim_k, cfg.dim_v
        self.emb = F.poids(gguf, "token_embd.weight")
        self.tete = self.emb if cfg.lies else F.poids(gguf, "output.weight")
        self.norme = F.poids(gguf, "output_norm.weight", dense=True)
        # Facteurs de fréquence : LongRoPE (tenseur du fichier) ou YaRN (calculés depuis l'en-tête)
        if cfg.facteurs_rope:
            self.facteurs = F.poids(gguf, cfg.facteurs_rope, dense=True)
        elif cfg.rope.facteurs is not None:
            self.facteurs = F.entree(cfg.rope.facteurs)
        else:
            self.facteurs = None
        # Gain de la RoPE (g sur les dimensions tournées de q ET de k) : dans l'échelle de l'attention si la tête est
        # entièrement tournée ; sinon un vecteur g² appliqué à q SEUL, (g ⊙ q)·(g ⊙ k) = (g² ⊙ q)·k, k va au cache
        # tel quel (une multiplication par couche au lieu de deux et de leurs remises en forme : génération sur F-mlx)
        gain = float(cfg.rope.gain)
        self.echelle_attention = cfg.echelle_attention
        self.gain_rope = None
        if gain != 1.0:
            if cfg.rope_dims == Dk:
                self.echelle_attention = cfg.echelle_attention * gain * gain
            else:
                g = np.ones(Dk, np.float32)
                g[: cfg.rope_dims] = gain * gain
                self.gain_rope = F.entree(g)
        self.couches = []
        for l in range(cfg.couches):
            b = f"blk.{l}."
            c: dict[str, Any] = {"norme_attn": F.poids(gguf, b + "attn_norm.weight", dense=True),
                                 "norme_ffn": F.poids(gguf, b + "ffn_norm.weight", dense=True)}
            noms = (["attn_qkv"] if cfg.qkv_fusionnes else ["attn_q", "attn_k", "attn_v"]) + ["attn_output"]
            noms += ["ffn_up", "ffn_down"] if cfg.porte_haut_fusionnes else ["ffn_gate", "ffn_up", "ffn_down"]
            # Sur F-mlx (puce et mlx-cpu), porte et haut fusionnés (ffn_up de 2·ff lignes) sont lus comme DEUX
            # matrices sur les mêmes octets du fichier (poids_lignes, sans copie), pour le noyau « porte_haut » (porte,
            # haut, SiLU et produit en un lancement en génération ; repli : deux F.lin) ; ailleurs, une seule matrice.
            separer = cfg.porte_haut_fusionnes and getattr(F, "nom", "").startswith("mlx") and "ffn_up" not in cfg.biais
            c["porte"] = c["haut"] = None
            for nom in noms:
                if separer and nom == "ffn_up":
                    c["porte"] = poids_lignes(F, gguf, b + "ffn_up.weight", 0, cfg.ff)
                    c["haut"] = poids_lignes(F, gguf, b + "ffn_up.weight", cfg.ff, 2 * cfg.ff)
                    c["ffn_up"], c["b_ffn_up"] = None, None
                    continue
                c[nom] = F.poids(gguf, b + nom + ".weight")
                c["b_" + nom] = F.poids(gguf, b + nom + ".bias", dense=True) if nom in cfg.biais else None
            self.couches.append(c)
        largeurs = [{"K": Hkv * Dk, "V": Hkv * Dv} for _ in range(cfg.couches)]
        self._preparer(gguf, F, plan, largeurs=largeurs, contexte=cfg.contexte, vocabulaire=cfg.vocabulaire)
        # Extensions de backend (F.noyau), comme llama.py : q, k et v lues ensemble, porte, haut et SiLU en un noyau,
        # RoPE de q et k (et k, v au type du cache) en un noyau (F-mlx, en génération) ; replis : les opérations F.
        self._lin_groupe = F.noyau("lin_groupe", lambda x, poids, biais: [F.lin(x, w, b) for w, b in zip(poids, biais)])
        self._porte_haut = F.noyau("porte_haut", lambda x, porte, haut, act: F.swiglu(F.lin(x, porte), F.lin(x, haut)))
        self._rope_qkv = F.noyau("rope_qkv", self._rope_qkv_generique)
        # RMSNorm et projections en un lancement (F-mlx, en génération) ; repli : la norme, puis les extensions
        self._norme_lin_groupe = F.noyau("norme_lin_groupe", lambda x, wn, eps, poids, biais: self._lin_groupe(
            F.rms_norm(x, wn, eps=eps), poids, biais))
        self._norme_porte_haut = F.noyau("norme_porte_haut", lambda x, wn, eps, porte, haut, act: self._porte_haut(
            F.rms_norm(x, wn, eps=eps), porte, haut, act))
        if getattr(F, "nom", "") == "mlx":
            self.relais = RELAIS_PUCE

    def _par_position(self, positions: np.ndarray) -> dict:
        if self.cfg.temperature is None:
            return {}
        beta, L = self.cfg.temperature
        s = 1.0 + beta * np.log(1.0 + np.floor(positions.astype(np.float64) / L))
        return {"temperature": self.F.entree(s.astype(np.float32))}

    def _entree(self, ids):
        return self.F.get_rows(self.emb, ids)

    def _sortie(self, x):
        return self.F.lin(self.F.rms_norm(x, self.norme, eps=self.cfg.eps), self.tete)

    def _rope_qkv_generique(self, q, k, v, pos, cache, *, H, Hkv, D, Dv, dims, mode, base, echelle, facteurs):
        """Repli de l'extension « rope_qkv » (contrat de llama.py) : (rope(q) (T, H, D), rope(k) (T, Hkv·D), v) ; le
        cache ne sert qu'au backend (son type, pour y préparer k et v)."""
        F = self.F
        T = F.forme(q)[0]
        q = F.rope(F.reshape(q, (T, H, D)), pos, dims=dims, mode=mode, base=base, echelle=echelle, facteurs=facteurs)
        k = F.rope(F.reshape(k, (T, Hkv, D)), pos, dims=dims, mode=mode, base=base, echelle=echelle, facteurs=facteurs)
        return q, F.reshape(k, (T, Hkv * D)), v

    def _residu(self, x, entree, w, biais, T: int):
        """x + lin(entree, w, biais) ; un jeton sans biais : x passe comme biais de la projection (un lancement de moins
        sur F-mlx, comme llama.py)."""
        F = self.F
        if T == 1 and biais is None:
            return F.lin(entree, w, F.reshape(x, (self.cfg.plongement,)))
        return F.add(x, F.lin(entree, w, biais))

    def _couches(self, x, pos, kv, vue, pos_q, par_pos):
        F, cfg = self.F, self.cfg
        T = F.forme(x)[0]
        H, Hkv, Dk, Dv, Fh = cfg.tetes, cfg.tetes_kv, cfg.dim_k, cfg.dim_v, cfg.ff
        temperature = par_pos.get("temperature")
        relais = self.relais if T == 1 and pos_q is None else 0          # jamais dans une fonction rejouée
        for l, c in enumerate(self.couches):
            if relais and l and l % relais == 0:
                F.calculer_async(x)                     # la puce calcule ces couches pendant que Python écrit la suite
            if cfg.qkv_fusionnes:
                y = self._norme_lin_groupe(x, c["norme_attn"], cfg.eps, (c["attn_qkv"],), (c["b_attn_qkv"],))[0]
                q = self._colonnes(y, 0, H * Dk)
                k = self._colonnes(y, H * Dk, (H + Hkv) * Dk)
                v = self._colonnes(y, (H + Hkv) * Dk, (H + Hkv) * Dk + Hkv * Dv)
            else:
                q, k, v = self._norme_lin_groupe(x, c["norme_attn"], cfg.eps, (c["attn_q"], c["attn_k"], c["attn_v"]),
                                                 (c["b_attn_q"], c["b_attn_k"], c["b_attn_v"]))
            q, k, v = self._rope_qkv(q, k, v, pos, kv[l]["K"], H=H, Hkv=Hkv, D=Dk, Dv=Dv, dims=cfg.rope_dims,
                                     mode=cfg.rope_mode, base=cfg.rope_base, echelle=cfg.rope.echelle,
                                     facteurs=self.facteurs)                       # q (T, H, D), k (T, Hkv·D)
            if self.gain_rope is not None:                                         # RoPE partielle avec gain : g²
                q = F.mul(q, self.gain_rope)                                       # sur q seul (voir charger_dense)
            if temperature is not None:
                q = F.mul(q, F.reshape(temperature, (T, 1, 1)))
            K = self._cache(kv[l], "K", pos, k, vue, Hkv, Dk)
            V = self._cache(kv[l], "V", pos, v, vue, Hkv, Dv)
            o = F.attention(q, K, V, echelle=self.echelle_attention, causale=True, pos_q=pos_q)
            x = self._residu(x, F.reshape(o, (T, H * Dv)), c["attn_output"], c["b_attn_output"], T)
            if c["porte"] is not None:
                f = self._norme_porte_haut(x, c["norme_ffn"], cfg.eps, c["porte"], c["haut"], "silu")
            elif cfg.porte_haut_fusionnes:
                ph = self._norme_lin_groupe(x, c["norme_ffn"], cfg.eps, (c["ffn_up"],), (c["b_ffn_up"],))[0]
                f = F.swiglu(self._colonnes(ph, 0, Fh), self._colonnes(ph, Fh, 2 * Fh))
            elif c["b_ffn_gate"] is None and c["b_ffn_up"] is None:
                f = self._norme_porte_haut(x, c["norme_ffn"], cfg.eps, c["ffn_gate"], c["ffn_up"], "silu")
            else:
                a = F.rms_norm(x, c["norme_ffn"], eps=cfg.eps)
                f = F.swiglu(F.lin(a, c["ffn_gate"], c["b_ffn_gate"]), F.lin(a, c["ffn_up"], c["b_ffn_up"]))
            x = self._residu(x, f, c["ffn_down"], c["b_ffn_down"], T)
        return x

    def fermer(self) -> None:
        super().fermer()
        self.couches, self.emb, self.tete, self.norme, self.facteurs = [], None, None, None, None


def lire_dense(e: Entete, *, rope_mode: str, qkv_fusionnes: bool | None = None,
               porte_haut_fusionnes: bool | None = None) -> dict:
    """Lecture commune d'un transformeur classique (phi3, mistral3) : dimensions, tenseurs (fusionnés ou non, d'après
    le fichier quand None), biais, plongements liés. Rend les champs de ConfigDense sauf rope, facteurs_rope et
    temperature (propres à chaque famille)."""
    arch = e.arch
    L = e.entier("block_count", obligatoire=True)
    E = e.entier("embedding_length", obligatoire=True)
    H = e.entier("attention.head_count", obligatoire=True)
    Hkv = e.entier("attention.head_count_kv", H)
    contexte = e.entier("context_length", obligatoire=True)
    eps = e.reel("attention.layer_norm_rms_epsilon", obligatoire=True)
    experts = e.cle("expert_count")
    if isinstance(experts, (int, float)) and experts > 0:
        raise e.refus("variante à experts (MoE) : pas encore prise en charge par cette architecture")
    if H % Hkv:
        raise e.refus(f"{H} têtes de requêtes pour {Hkv} têtes kv : il faut un multiple (GQA)")
    if e.cle("attention.key_length") is None and E % H:
        raise e.refus(f"{arch}.attention.key_length absente et {E} n'est pas divisible par {H} têtes")
    Dk = e.entier("attention.key_length", E // H)
    Dv = e.entier("attention.value_length", Dk)
    rope_dims = e.entier("rope.dimension_count", Dk)
    if rope_dims % 2 or rope_dims > Dk:
        raise e.refus(f"{arch}.rope.dimension_count = {rope_dims} : pair et au plus {Dk} attendu")
    V, E_emb = e.exiger("token_embd.weight")
    if E_emb != E:
        raise e.refus(f"token_embd.weight de largeur {E_emb}, {arch}.embedding_length = {E}")
    vocab_cle = e.entier("vocab_size")
    if vocab_cle is not None and vocab_cle != V:
        raise e.refus(f"{arch}.vocab_size = {vocab_cle} mais token_embd.weight a {V} lignes")
    lies = not e.a("output.weight")
    if not lies:
        e.exiger("output.weight", (V, E))
    e.exiger("output_norm.weight", (E,))
    if qkv_fusionnes is None:
        qkv_fusionnes = e.a("blk.0.attn_qkv.weight")
    if porte_haut_fusionnes is None:
        porte_haut_fusionnes = not e.a("blk.0.ffn_gate.weight")
    if porte_haut_fusionnes:
        lignes = e.exiger("blk.0.ffn_up.weight")[0]
        if lignes % 2:
            raise e.refus(f"blk.0.ffn_up.weight (porte et haut fusionnés) a {lignes} lignes : nombre pair attendu")
        Fh = lignes // 2
    else:
        Fh = e.exiger("blk.0.ffn_gate.weight")[0]
    ff_cle = e.entier("feed_forward_length")
    if ff_cle is not None and ff_cle != Fh:
        raise e.refus(f"{arch}.feed_forward_length = {ff_cle} mais les tenseurs du FFN donnent {Fh}")
    attendues = ({"attn_qkv": ((H + Hkv) * Dk + Hkv * Dv, E)} if qkv_fusionnes else
                 {"attn_q": (H * Dk, E), "attn_k": (Hkv * Dk, E), "attn_v": (Hkv * Dv, E)})
    attendues["attn_output"] = (E, H * Dv)
    attendues.update({"ffn_up": (2 * Fh, E)} if porte_haut_fusionnes else {"ffn_gate": (Fh, E), "ffn_up": (Fh, E)})
    attendues["ffn_down"] = (E, Fh)
    biais = tuple(p for p in attendues if e.a(f"blk.0.{p}.bias"))
    vus = {"token_embd.weight", "output.weight", "output_norm.weight"}
    for l in range(L):
        b = f"blk.{l}."
        for p, f in attendues.items():
            e.exiger(b + p + ".weight", f)
            vus.add(b + p + ".weight")
            if p in biais:
                e.exiger(b + p + ".bias", (f[0],))
                vus.add(b + p + ".bias")
            elif e.a(b + p + ".bias"):
                raise e.refus(f"biais {b}{p}.bias présent dans cette couche seulement : fichier incohérent")
        for p in ("attn_norm", "ffn_norm"):
            e.exiger(b + p + ".weight", (E,))
            vus.add(b + p + ".weight")
    if e.a(f"blk.{L}.attn_norm.weight"):
        raise e.refus(f"tenseurs au-delà de {arch}.block_count = {L} (couche MTP ou fichier incohérent)")
    ech = e.reel("attention.scale")
    return dict(arch=arch, couches=L, plongement=E, ff=Fh, tetes=H, tetes_kv=Hkv, dim_k=Dk, dim_v=Dv, vocabulaire=V,
                contexte=contexte, eps=float(eps), rope_mode=rope_mode, rope_dims=rope_dims,
                rope_base=float(e.cle("rope.freq_base", 10000.0)),
                echelle_attention=float(ech) if ech else Dk ** -0.5, lies=lies, qkv_fusionnes=bool(qkv_fusionnes),
                porte_haut_fusionnes=bool(porte_haut_fusionnes), biais=biais, _vus=vus)


__all__ = ["ConfigDense", "EchelleRope", "Entete", "MORCEAU", "PAS_CACHE", "TransformeurDense", "TransformeurKV",
           "facteurs_yarn", "format_lisible", "lire_dense", "lire_echelle_rope", "refus", "swiglu_oai"]
