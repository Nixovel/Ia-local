# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Tête MTP de qwen35 (prédiction multi-jetons : la couche « nextn », dernière de block_count) : lot M1 de
docs/multiplateforme.md. Écrite contre F seulement, comme qwen35.py, dont elle reprend les poids partagés (token_embd,
output, output_norm) et les fonctions de couche (_attention, _lin_groupe, _porte_haut, _reserver).

  TeteMTPQwen35             la tête (architectures.TeteMTP), chargée par Qwen35.charger si le modèle en a une et
                            si Plan.mtp ; branchée sur crochet_mtp
  diagnostic_mtp(gguf, d, l)  None si la couche MTP l est lisible, sinon la raison (le modèle est alors servi sans MTP)

Calcul (lu dans llama.cpp, src/models/qwen35.cpp, graph_mtp, pour comprendre seulement), pour la paire (état caché h_i
du jeton i, jeton t_{i+1}) :
  x = eh_proj · [rms_norm(token_embd[t_{i+1}], enorm) | rms_norm(h_i, hnorm)]      plongement D'ABORD (2E → E)
  x ← x + attention à porte(rms_norm(x, attn_norm))      même couche que celles du modèle (requête et porte, normes q et
                                                          k, RoPE multi-sections) avec un cache KV PROPRE à la tête
  x ← x + ffn_down · (silu(ffn_gate · h) ⊙ ffn_up · h),   h = rms_norm(x, post_attention_norm)
  m = rms_norm(x, shared_head_norm) ;  logits = output · m          (tête de sortie partagée avec le modèle)
h_i est l'état caché du modèle APRÈS output_norm (llama.cpp prend t_h_nextn après la norme de sortie). En enchaînant,
la tête relit sa propre sortie m (après shared_head_norm) comme état caché de l'étape suivante. Si le GGUF a ses propres
nextn.embed_tokens ou nextn.shared_head_head, ils remplacent token_embd et output.

Cache KV de la tête : ligne i = paire (h_i, t_{i+1}), position RoPE i (seules les positions relatives comptent ;
llama.cpp place la même paire en i + 1). Après la lecture de n jetons, les lignes 0 … n − 2 sont écrites et h_{n−1}
est gardé : etat.extra["mtp_h"] (1, E) et etat.extra["mtp_kv"] {"K", "V"} (copiés avec l'état : instantanés). Chaque
passe du modèle (crochet_mtp) écrit les lignes de ses paires ; seules K et V y sont calculées (eh_proj, attn_k,
attn_v) : la requête, la sortie de l'attention et le FFN ne servent qu'aux brouillons.
Brouillon (proposer) : après n jetons lus et le jeton choisi s, l'étape 1 lit (h_{n−1}, s) en ligne n − 1, l'étape j
lit (m_{j−1}, d_{j−1}) en ligne n − 2 + j ; chaque étape prend le mot le plus probable (F.noyau("argmax_tete") : sur la
puce, copie 2 bits de la tête pour 32 candidats, recalculés exactement). Ces lignes, au-delà du cache utile, sont
réécrites par la passe de vérification avec les vraies paires (h, jeton).
"""
from __future__ import annotations

import weakref
from typing import Sequence

import numpy as np

from ..quants import DECODEURS
from . import TeteMTP
from . import qwen35 as Q

CLE_H = "mtp_h"              # etat.extra : état caché (1, E) du dernier jeton lu, après output_norm
CLE_KV = "mtp_kv"            # etat.extra : {"K", "V"} cache KV de la couche MTP
CLE_ATTENTE = "mtp_attente"  # etat.extra : paires lues dont les lignes du cache de la tête ne sont pas encore écrites
# Lot O3a : les lignes du cache de la tête ne servent qu'aux brouillons. Elles sont écrites en une fois, juste avant
# un brouillon (proposer) ou quand ATTENTE_MAX paires attendent, au lieu de l'être à chaque passe : un jeton lu sans
# brouillon (MTP coupé par la requête, ou tour jeton par jeton du réglage automatique) ne relit plus eh_proj, attn_k
# et attn_v (≈ 55 Mo et une dizaine de lancements par jeton sur le 27B). Les brouillons ne changent jamais la sortie
# (le modèle les vérifie) ; les lignes écrites en lot sont celles de la lecture une à une (gemvn = gemv1 au bit près
# jusqu'à NT_MULTI paires, à l'arrondi près au-delà).
ATTENTE_MAX = 16
_OPTIONNELS = ("nextn.embed_tokens.weight", "nextn.shared_head_head.weight")
_DENSES = Q._DENSES | {"nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"}


def attendues(d: "Q.Dimensions") -> dict[str, tuple[int, ...]]:
    """Tenseurs d'une couche MTP (sans « blk.l. ») et leurs formes (ordre NumPy)."""
    E = d.plongement
    f = d.formes(gdn=False)
    f.update({"nextn.eh_proj.weight": (E, 2 * E), "nextn.enorm.weight": (E,), "nextn.hnorm.weight": (E,),
              "nextn.shared_head_norm.weight": (E,)})
    return f


def diagnostic_mtp(gguf, d: "Q.Dimensions", l: int) -> str | None:
    """None si la couche MTP blk.l est lisible par TeteMTPQwen35 (noms, formes, formats), sinon la raison."""
    T, b = gguf.tenseurs, f"blk.{l}."
    for cle, forme in attendues(d).items():
        t = T.get(b + cle)
        if t is None:
            return f"tenseur {b + cle} absent"
        if Q._forme(t) != forme:
            return f"{b + cle} de forme {Q._forme(t)}, {forme} attendue"
        if t.nom_type not in DECODEURS:
            return f"{b + cle} au format {t.nom_type}, non pris en charge"
    for cle, forme in (("nextn.embed_tokens.weight", None), ("nextn.shared_head_head.weight", None)):
        t = T.get(b + cle)
        if t is not None and (len(t.dims) != 2 or int(t.dims[0]) != d.plongement or t.nom_type not in DECODEURS):
            return f"{b + cle} de forme {Q._forme(t)} ou de format {t.nom_type} inattendu"
    return None


class TeteMTPQwen35(TeteMTP):
    """La tête MTP d'un Qwen35 chargé (voir l'en-tête du module)."""

    apres_norme: bool = True       # état caché du modèle pris APRÈS output_norm (llama.cpp) ; False : avant (essais)

    def __init__(self, arch: "Q.Qwen35", gguf, couche: int):
        # Référence faible : l'architecture garde la tête (mtp, crochet_mtp) ; sans cycle, elle est libérée dès qu'on
        # la lâche (les vues sur le fichier GGUF avec elle)
        self.arch, self.F, self.dim = weakref.proxy(arch), arch.F, arch.dim
        self.couche, self.nb_couches = couche, arch.dim.mtp
        b, F = f"blk.{couche}.", arch.F
        noms = list(attendues(self.dim)) + [c for c in _OPTIONNELS if b + c in gguf.tenseurs]
        self.p = {Q._court(cle): F.poids(gguf, b + cle, dense=cle in _DENSES) for cle in noms}
        self.emb = self.p.get("nextn.embed_tokens", arch.emb)
        self.tete = self.p.get("nextn.shared_head_head", arch.sortie)
        self._rope = dict(dims=self.dim.dims_rope, mode=Q.MODE_ROPE, base=self.dim.base_rope, sections=self.dim.sections)
        # Mot le plus probable de la tête de sortie : extension du backend (F-mlx : copie grossière de la tête et
        # candidats recalculés exactement, sans lire les 834 Mo de la tête du 9B à chaque étape) ; repli exact
        F = arch.F
        self._argmax = F.noyau("argmax_tete", lambda h, w: F.argmax(F.lin(h, w)))
        self._derniere: tuple | None = None       # (etat, états cachés normés (T, E) de la dernière passe, p0)

    # ---------- morceaux de calcul

    def _cache(self, etat) -> dict:
        c = etat.extra.get(CLE_KV)
        if c is None:
            c = etat.extra[CLE_KV] = {"K": None, "V": None}
        return c

    def _positions(self, debut: int, n: int):
        """(lignes du cache, positions RoPE (4, n)) des lignes debut … debut + n − 1 : t = h = w = ligne, e = 0."""
        r = np.arange(debut, debut + n, dtype=np.int32)
        rope = np.stack([r, r, r, np.zeros_like(r)])
        return self.F.entree(r), self.F.entree(rope), rope

    def _entree(self, jetons: Sequence[int], h):
        """x = eh_proj · [rms_norm(plongements, enorm) | rms_norm(h, hnorm)] → (P, E)."""
        F, p, eps = self.F, self.p, self.dim.eps
        e = F.get_rows(self.emb, F.entree(np.asarray(jetons, dtype=np.int32)))
        return F.lin(F.concat([F.rms_norm(e, p["nextn.enorm"], eps=eps), F.rms_norm(h, p["nextn.hnorm"], eps=eps)], 1),
                     p["nextn.eh_proj"])

    def _ecrire_kv(self, etat, jetons: Sequence[int], h, debut: int) -> None:
        """Lignes debut … debut + P − 1 du cache de la tête : K et V des paires (h (P, E), jetons) seulement."""
        F, d, a, p = self.F, self.dim, self.arch, self.p
        P = len(jetons)
        x = self._entree(jetons, h)
        hh = F.rms_norm(x, p["attn_norm"], eps=d.eps)
        k, v = a._lin_groupe(hh, (p["attn_k"], p["attn_v"]), (None, None))
        k = F.rms_norm(F.reshape(k, (P, d.tetes_kv, d.dim_tete)), p["attn_k_norm"], eps=d.eps)
        lignes, pos, _ = self._positions(debut, P)
        k = F.rope(k, pos, **self._rope)
        c = self._cache(etat)
        a._reserver(c, debut, debut + P)
        c["K"] = F.set_rows(c["K"], lignes, F.reshape(k, (P, d.tetes_kv * d.dim_tete)))
        c["V"] = F.set_rows(c["V"], lignes, v)

    # ---------- crochet de qwen35 : chaque passe du modèle

    def lire(self, x, ids: Sequence[int], etat) -> None:
        """crochet_mtp de Qwen35 : x (T, E) les états cachés de la passe AVANT output_norm, ids ses T jetons, etat
        déjà avancé (longueur comprise). Écrit les lignes des paires de la passe et garde h du dernier jeton."""
        F, d = self.F, self.dim
        T = len(ids)
        p0 = etat.longueur - T
        hn = F.rms_norm(x, self.arch.norme_sortie, eps=d.eps) if self.apres_norme else x    # (T, E)
        prec = etat.extra.get(CLE_H)
        if prec is not None and p0 > 0:                                # paires (h_{p0−1}, t_p0) … (h_{p0+T−2}, t_…)
            h = prec if T == 1 else F.concat([prec, F.vue(hn, 0, 0, T - 1)], 0)
            jetons, debut = list(ids), p0 - 1
        else:                                                          # début de séquence : pas de h_{−1}
            h, jetons, debut = F.vue(hn, 0, 0, T - 1), list(ids[1:]), p0
        entree = None
        if jetons:
            entree = [h, jetons, debut]
            attente = etat.extra.setdefault(CLE_ATTENTE, [])
            attente.append(entree)
            if T > 64 or sum(len(e[1]) for e in attente) >= ATTENTE_MAX:
                self.ecrire_attente(etat)
        etat.extra[CLE_H] = F.vue(hn, 0, T - 1, T)
        self._derniere = (etat, hn, p0, entree)
        if T > 64:                                     # lecture d'un prompt : rien ne s'accumule d'une passe à l'autre
            c = etat.extra[CLE_KV]
            F.calculer_async(*[t for t in (c["K"], c["V"], etat.extra[CLE_H]) if t is not None])

    def ecrire_attente(self, etat) -> None:
        """Écrit les lignes des paires en attente (lot O3a), dans l'ordre, par suites de lignes consécutives."""
        attente = etat.extra.pop(CLE_ATTENTE, None)
        if not attente:
            return
        F = self.F
        suites: list[list] = []
        for h, jetons, debut in attente:
            if not jetons:
                continue
            s = suites[-1] if suites else None
            if s is not None and s[2] + len(s[1]) == debut:
                s[0].append(h)
                s[1] = s[1] + list(jetons)
            else:
                suites.append([[h], list(jetons), debut])
        for hs, jetons, debut in suites:
            self._ecrire_kv(etat, jetons, hs[0] if len(hs) == 1 else F.concat(hs, 0), debut)

    def retenir(self, etat, n: int) -> None:
        """Après Qwen35.retenir : h du n-ième jeton de la dernière passe (les lignes au-delà seront réécrites). Les
        paires encore en attente de cette passe sont réduites à celles des n jetons gardés (lot O3a)."""
        vu, hn, p0, entree = self._derniere or (None, None, 0, None)
        if vu is etat:
            etat.extra[CLE_H] = self.F.vue(hn, 0, n - 1, n)
            attente = etat.extra.get(CLE_ATTENTE) or []
            if entree is not None and any(e is entree for e in attente):
                h, jetons, debut = entree
                k = max(0, min(len(jetons), p0 + n - debut - 1))       # paire j : jeton à la place debut + j + 1
                if k == 0:
                    attente[:] = [e for e in attente if e is not entree]
                elif k < len(jetons):
                    entree[0], entree[1] = self.F.vue(h, 0, 0, k), jetons[:k]

    # ---------- brouillon

    def proposer(self, etat, suivant: int, n: int = 1) -> list[int]:
        F, d, a, p = self.F, self.dim, self.arch, self.p
        h = etat.extra.get(CLE_H)
        L = etat.longueur
        if h is None or n < 1 or L < 1:
            return []
        self.ecrire_attente(etat)                     # lignes des paires lues depuis le dernier brouillon (lot O3a)
        c = self._cache(etat)
        E, eps = d.plongement, d.eps
        sortie, jeton = [], int(suivant)
        for j in range(n):
            ligne = L - 1 + j
            if ligne + 1 > a.capacite_max:
                break
            x = self._entree([jeton], h)
            hh = F.rms_norm(x, p["attn_norm"], eps=eps)
            x = a._attention(hh, p, c, ligne, self._positions(ligne, 1), F.reshape(x, (E,)))   # somme résiduelle
            hh = F.rms_norm(x, p["post_attention_norm"], eps=eps)
            f = a._porte_haut(hh, p["ffn_gate"], p["ffn_up"], "silu")
            x = F.lin(f, p["ffn_down"], F.reshape(x, (E,)))
            h = F.rms_norm(x, p["nextn.shared_head_norm"], eps=eps)
            jeton = int(np.asarray(F.vers_numpy(self._argmax(h, self.tete))).reshape(-1)[0])
            sortie.append(jeton)
        return sortie


__all__ = ["CLE_H", "CLE_KV", "TeteMTPQwen35", "attendues", "diagnostic_mtp"]
