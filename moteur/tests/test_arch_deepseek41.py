# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
DeepSeek V4.1 (architectures/deepseek41.py) sur la miniature de la fabrique : 8 couches, trois sources de clés
comprimées (deux d'un rapport 2, une d'un rapport 1), fenêtre de 8 jetons, 6 positions choisies par l'indexeur, deux tables
Engram, 12 experts dont 3 actifs. Poids F32 : en F16 et en BF16, ggml-cpu arrondit aussi les activations, et cet écart
de 1e-3 suffit, avec des poids au hasard, à départager autrement deux experts ou deux positions presque à égalité.

Le témoin (Temoin) est une transcription NumPy en double précision du calcul de DeepSeek (inference/model.py, licence
MIT), sans cache ni morceaux : toute la suite d'un coup, par des tableaux T × T. Le moteur doit en donner les logits :
  - un prompt lu d'un coup, en plusieurs appels, ou jeton par jeton ; par petits morceaux et petits groupes ;
  - jeton rejoué ou non ; conversations entremêlées ; instantanés ;
  - avec LUMEN_PARITE contenant « ggml-cuda » : la carte, ses experts sur trois étages (carte, RAM épinglée, SSD).
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fabrique  # noqa: E402

from lumen_moteur import architectures, calcul, catalogue  # noqa: E402
from lumen_moteur.architectures import LectureInterrompue, deepseek41  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402

# Deux suites où aucun choix (experts, positions) ne se joue à presque rien (Temoin.marge), tirées au sort ; la première
# garde ses choix même avec les arrondis de la carte
PROMPT = [247, 89, 132, 26, 27, 248, 283, 78, 241, 283, 135, 83, 55, 295, 169, 248, 213, 212, 151, 295, 92, 144, 245, 105,
          262, 28, 68, 259, 85]
AUTRE = [227, 86, 63, 282, 75, 81, 283, 143, 39, 275, 26, 123, 227, 170, 251, 280, 28, 236, 152, 287, 160, 217, 54, 248, 132,
         214, 231, 107, 95]
CARTE = unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")


class Temoin:
    """Le modèle de référence, en float64."""

    def __init__(self, g):
        self.c, self.p = deepseek41.Config(g), {}
        for nom, t in g.tenseurs.items():
            brut = np.frombuffer(g.octets(nom), np.uint8)
            if t.nom_type == "I64":
                v = brut.view(np.int64).copy()
            elif t.nom_type in ("F32", "F16"):
                v = brut.view(np.float32 if t.nom_type == "F32" else np.float16).astype(np.float64)
            else:
                v = np.array(decoder(t.nom_type, brut), np.float64)
            self.p[nom] = v.reshape(tuple(reversed(t.dims)))

    def departage(self, notes, k):
        """Note la plus petite avance, relative, du k-ième choix sur le suivant."""
        tri = -np.sort(-notes[np.isfinite(notes)])
        if len(tri) > k:
            self.marge = min(self.marge, (tri[k - 1] - tri[k]) / np.abs(tri).max())

    def w(self, l, nom):
        v = self.p.get(f"blk.{l}.{nom}.weight")
        return self.p[f"blk.{l}.{nom}"] if v is None else v

    def norme(self, x, poids=1.0):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.c.eps) * poids

    def frequences(self, comprime):
        c = self.c
        base = c.base_comprimee if comprime else c.base
        f = 1.0 / base ** (np.arange(0, c.dr, 2) / c.dr)
        if comprime:
            facteur, origine, rapide, lente = c.yarn

            def rang(tours):
                return c.dr * np.log(origine / (tours * 2 * np.pi)) / (2 * np.log(base))

            bas, haut = max(np.floor(rang(rapide)), 0), min(np.ceil(rang(lente)), c.dr - 1)
            doux = 1 - np.clip((np.arange(c.dr // 2) - bas) / max(haut - bas, 1e-3), 0, 1)
            f = f / facteur * (1 - doux) + f * doux
        return f

    def tourner(self, x, positions, comprime, sens=1):
        """x (T, …, D) : ses dernières dimensions, par paires voisines, tournées selon la position."""
        dr = self.c.dr
        z = x[..., -dr:].reshape(*x.shape[:-1], -1, 2)
        angle = np.outer(positions, self.frequences(comprime)) * sens
        angle = angle.reshape(len(positions), *([1] * (x.ndim - 2)), -1)
        z = (z[..., 0] + 1j * z[..., 1]) * np.exp(1j * angle)
        return np.concatenate([x[..., :-dr], np.stack([z.real, z.imag], -1).reshape(*x.shape[:-1], dr)], -1)

    def melanges(self, x, l, bloc):
        c = self.c
        m = self.norme(x.reshape(len(x), -1)) @ self.w(l, f"hc_{bloc}_fn").T
        e, b = self.w(l, f"hc_{bloc}_scale").ravel(), self.w(l, f"hc_{bloc}_base").ravel()
        pre = 1 / (1 + np.exp(-(m[:, :4] * e[0] + b[:4]))) + c.hc_eps
        post = 2 / (1 + np.exp(-(m[:, 4:8] * e[1] + b[4:8])))
        k = (m[:, 8:] * e[2] + b[8:]).reshape(-1, 4, 4)
        k = np.exp(k - k.max(-1, keepdims=True))
        k = k / k.sum(-1, keepdims=True) + c.hc_eps
        k = k / (k.sum(-2, keepdims=True) + c.hc_eps)
        for _ in range(c.tours - 1):
            k = k / (k.sum(-1, keepdims=True) + c.hc_eps)
            k = k / (k.sum(-2, keepdims=True) + c.hc_eps)
        return pre, post, k

    def engram(self, x, l, ids):
        c, i = self.c, self.c.engram.index(l)
        carte = self.p["engram_token_map.weight"]
        jetons = [int(carte[2])] * 3 + [int(carte[t]) for t in ids]
        mult, premiers, decal = (self.p[f"engram_{n}.weight"][i] for n in ("multipliers", "primes", "offsets"))
        tete = len(premiers) // 3
        lignes = []
        for t in range(len(ids)):
            h, ligne = jetons[t + 3] * int(mult[0]), []
            for r in range(1, 4):
                h ^= jetons[t + 3 - r] * int(mult[r])
                ligne += [h % int(premiers[(r - 1) * tete + k]) + int(decal[(r - 1) * tete + k]) for k in range(tete)]
            lignes.append(ligne)
        kv = self.w(l, "engram_embd")[np.array(lignes)].reshape(len(ids), -1) @ self.w(l, "engram_wkv").T
        cle, valeur = kv[:, :4 * c.D].reshape(-1, 4, c.D), kv[:, 4 * c.D:]
        dot = (x * self.w(l, "engram_q") * self.w(l, "engram_k") * cle).sum(-1) * c.D ** -0.5
        dot /= np.sqrt((x * x).mean(-1) + c.eps) * np.sqrt((cle * cle).mean(-1) + c.eps)
        porte = 1 / (1 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)))
        return x + porte[..., None] * valeur[:, None, :]

    def attention(self, l, x, partage):
        c, T, r = self.c, len(x), self.c.ratios[l]
        p = np.arange(T)
        qr = self.norme(x @ self.w(l, "attn_q_a").T, self.w(l, "attn_q_a_norm"))
        q = self.tourner((qr @ self.w(l, "attn_q_b").T).reshape(T, c.H, c.d), p, r > 0)
        kv = self.tourner(self.norme(x @ self.w(l, "attn_kv").T, self.w(l, "attn_kv_a_norm")), p, r > 0)
        ecart = p[:, None] - p[None, :]
        cles, vues = [kv], [(ecart >= 0) & (ecart < c.fenetre)]
        if r:
            portee = (p + 1) // r
            if l in c.sources:
                brut = x @ self.w(l, "attn_compressor_kv").T
                if r > 1:
                    n = T // r
                    note = (x @ self.w(l, "attn_compressor_gate").T)[:n * r].reshape(n, r, -1)
                    note = np.exp(note - note.max(1, keepdims=True))
                    brut = (brut[:n * r].reshape(n, r, -1) * note / note.sum(1, keepdims=True)).sum(1)
                latent = self.norme(brut, self.w(l, "attn_compressor_norm"))
                ou = np.arange(len(latent)) * r
                cle = self.norme(latent @ self.w(l, "indexer.attn_k").T, self.w(l, "indexer.k_norm"))
                partage["I"], partage["K"] = self.tourner(cle, ou, True), self.tourner(latent, ou, True)
            if l in c.indexees:
                qi = self.tourner((qr @ self.w(l, "indexer.attn_q_b").T).reshape(T, c.Hi, c.di), p, True)
                w = x @ self.w(l, "indexer.proj").T * (c.di * c.Hi) ** -0.5
                n = len(partage["I"])
                notes = (np.maximum(np.einsum("thd,nd->thn", qi, partage["I"]), 0) * w[..., None]).sum(1)
                notes[np.arange(n)[None, :] >= portee[:, None]] = -np.inf
                if l == c.candidate:
                    nb = -(-n // c.bloc)
                    blocs = np.full((T, nb * c.bloc), -np.inf)
                    blocs[:, :n] = notes
                    blocs = blocs.reshape(T, nb, c.bloc).max(-1)
                    blocs[np.arange(T), (portee - 1) // c.bloc] = np.inf
                    garde = np.zeros((T, nb), bool)
                    for t in range(T):
                        meilleurs = np.argsort(-blocs[t], kind="stable")[:c.blocs_candidats]
                        garde[t, meilleurs[blocs[t, meilleurs] > -np.inf]] = True
                    partage["candidats"] = np.repeat(garde, c.bloc, 1)[:, :n]
                elif l > c.candidate >= 0:
                    notes[~partage["candidats"]] = -np.inf
                vus = np.zeros((T, n), bool)
                for t in range(T):
                    self.departage(notes[t], c.choisis)
                    for j in np.argsort(-notes[t], kind="stable")[:c.choisis]:
                        vus[t, j] = j < portee[t]
                partage["vus"] = vus
            cles.append(partage["K"])
            vues.append(partage["vus"])
        cles, vues = np.concatenate(cles), np.concatenate(vues, 1)
        notes = np.einsum("thd,nd->thn", q, cles) * c.d ** -0.5
        puits = np.broadcast_to(self.w(l, "attn_sinks").ravel()[None, :, None], (T, c.H, 1))
        notes = np.concatenate([np.where(vues[:, None, :], notes, -np.inf), puits], -1)
        parts = np.exp(notes - notes.max(-1, keepdims=True))
        parts /= parts.sum(-1, keepdims=True)
        o = self.tourner(np.einsum("thn,nd->thd", parts[..., :-1], cles), p, r > 0, sens=-1)
        o = np.einsum("tgd,grd->tgr", o.reshape(T, c.groupes, -1), self.w(l, "attn_output_a"))
        return o.reshape(T, -1) @ self.w(l, "attn_output_b").T

    def expert(self, x, porte, haut, bas):
        g, u = np.minimum(x @ porte.T, self.c.borne), np.clip(x @ haut.T, -self.c.borne, self.c.borne)
        return (g / (1 + np.exp(-g)) * u) @ bas.T

    def experts(self, l, x):
        c = self.c
        notes = np.sqrt(np.logaddexp(0, x @ self.w(l, "ffn_gate_inp").T))
        y = self.expert(x, *(self.w(l, f"ffn_{n}_shexp") for n in ("gate", "up", "down")))
        poids = [self.w(l, f"ffn_{n}_exps") for n in ("gate", "up", "down")]
        biaisees = notes + self.p[f"blk.{l}.exp_probs_b.bias"].ravel()
        for t, choix in enumerate(np.argsort(-biaisees, 1)[:, :c.k]):
            self.departage(biaisees[t], c.k)
            w = notes[t, choix] / notes[t, choix].sum() * c.gain
            for e, part in zip(choix, w):
                y[t] += part * self.expert(x[t], *(m[e] for m in poids))
        return y

    def logits(self, ids):
        c, self.marge = self.c, np.inf
        x = np.repeat(self.p["token_embd.weight"][np.array(ids)][:, None, :], 4, 1)
        pre = np.tile(np.eye(1, 4), (len(ids), 1))
        partage: dict = {}
        etendre = lambda y, x, post, k: post[..., None] * y[:, None] + np.einsum("tjk,tjd->tkd", k, x)  # noqa: E731
        for l in range(c.couches):
            if l in c.engram:
                x = self.engram(x, l, ids)
            suivant, post, k = self.melanges(x, l, "attn")
            y = self.attention(l, self.norme((pre[..., None] * x).sum(1), self.w(l, "attn_norm")), partage)
            x = etendre(y, x, post, k)
            pre, (ffn_pre, post, k) = suivant, self.melanges(x, l, "ffn")
            y = self.experts(l, self.norme((pre[..., None] * x).sum(1), self.w(l, "ffn_norm")))
            x, pre = etendre(y, x, post, k), ffn_pre
        return self.norme((pre[..., None] * x).sum(1), self.p["output_norm.weight"]) @ self.p["output.weight"].T


@unittest.skipUnless(calcul.disponible("ggml-cpu"), "ggml-cpu indisponible")
class TestDeepSeek41(unittest.TestCase):
    TOLERANCE = 1e-3
    FORMATS = {"formats": "F32", "demi": "F32"}

    @classmethod
    def setUpClass(cls):
        cls._env = mock.patch.dict(os.environ, {"LUMEN_CALCUL": "ggml-cpu"})
        cls._env.start()
        cls._tmp = tempfile.TemporaryDirectory(prefix="lumen-deepseek41-", ignore_cleanup_errors=True)
        cls.chemin = fabrique.fabriquer("deepseek41", dossier=Path(cls._tmp.name), **cls.FORMATS)
        cls.g = ouvrir(str(cls.chemin))
        cls.temoin = Temoin(cls.g)
        cls.attendu = cls.temoin.logits(PROMPT)

    @classmethod
    def tearDownClass(cls):
        cls._env.stop()
        del cls.temoin
        fabrique.ranger(cls._tmp, cls.g)

    def ouvrir(self, nom="ggml-cpu", g=None, **reglages):
        arch = architectures.ouvrir(g or self.g, calcul.charger(nom), architectures.Plan(contexte=256))
        self.addCleanup(arch.fermer)
        for cle, v in reglages.items():
            setattr(arch, cle, v)
        return arch

    def lire(self, arch, decoupe, etat=None, prompt=PROMPT):
        """Tous les logits du prompt, lu en appels de ces longueurs (le dernier prend le reste)."""
        etat, sorties, a = etat or arch.etat_neuf(), [], 0
        while a < len(prompt):
            n = decoupe.pop(0) if decoupe else len(prompt) - a
            sorties.append(np.asarray(arch.avancer(prompt[a:a + n], etat, tous_les_logits=True)))
            a += n
        self.assertEqual(etat.longueur, len(prompt))
        return np.concatenate(sorties)

    def comparer(self, obtenu, attendu=None):
        attendu = self.attendu if attendu is None else attendu
        self.assertEqual(obtenu.shape, attendu.shape)
        np.testing.assert_allclose(obtenu, attendu, atol=self.TOLERANCE * np.abs(attendu).max())

    # ---------- processeur

    def test_catalogue(self):
        self.assertIsNone(catalogue.diagnostic(self.g))

    def test_prompt(self):
        self.comparer(self.lire(self.ouvrir(), []))

    def test_jeton_par_jeton(self):
        self.comparer(self.lire(self.ouvrir(), [1] * len(PROMPT)))

    def test_sans_rejouer(self):
        self.comparer(self.lire(self.ouvrir(rejouer=False), [1] * len(PROMPT)))

    def test_plusieurs_appels(self):
        arch = self.ouvrir()
        for decoupe in ([1, 10, 1, 1, 7], [4, 5, 1, 6], [13, 2], [3, 11, 4]):
            self.comparer(self.lire(arch, list(decoupe)))

    def test_petits_morceaux(self):
        for groupe, morceau in ((29, 4), (29, 7), (9, 4), (5, 128), (28, 14)):
            with mock.patch.object(deepseek41, "GROUPE", groupe), mock.patch.object(deepseek41, "MORCEAU", morceau):
                self.comparer(self.lire(self.ouvrir(), []))

    def test_dernier_logit(self):
        arch = self.ouvrir()
        for n in (2, 12, len(PROMPT)):
            sortie = np.asarray(arch.avancer(PROMPT[:n], arch.etat_neuf()))
            attendu = self.attendu[n - 1:n]
            self.comparer(sortie, attendu)

    def test_petit_palier(self):
        """Le graphe rejoué change de taille en route (positions vues : 16, 24, puis 1024)."""
        with mock.patch.object(deepseek41, "PALIERS", (16, 24, 1024)):
            self.comparer(self.lire(self.ouvrir(), [1] * len(PROMPT)))
            self.comparer(self.lire(self.ouvrir(), [6, 1, 1, 1, 9, 1, 1]))

    def test_conversations(self):
        """Deux conversations à tour de rôle, et un instantané repris deux fois."""
        arch = self.ouvrir()
        attendu2 = self.temoin.logits(AUTRE)
        e1, e2 = arch.etat_neuf(), arch.etat_neuf()
        a = [np.asarray(arch.avancer(PROMPT[:11], e1, tous_les_logits=True))]
        b = [np.asarray(arch.avancer(AUTRE[:6], e2, tous_les_logits=True))]
        a.append(np.asarray(arch.avancer(PROMPT[11:12], e1, tous_les_logits=True)))
        garde = arch.copier_etat(e1)
        b.append(np.asarray(arch.avancer(AUTRE[6:20], e2, tous_les_logits=True)))
        a.append(np.asarray(arch.avancer(PROMPT[12:], e1, tous_les_logits=True)))
        b.append(np.asarray(arch.avancer(AUTRE[20:], e2, tous_les_logits=True)))
        self.comparer(np.concatenate(a))
        self.comparer(np.concatenate(b), attendu2)
        for e in (arch.copier_etat(garde), garde):
            suite = [np.asarray(arch.avancer([i], e, tous_les_logits=True)) for i in PROMPT[12:17]]
            suite.append(np.asarray(arch.avancer(PROMPT[17:], e, tous_les_logits=True)))
            self.comparer(np.concatenate(suite), self.attendu[12:])

    def test_etat_sur_disque(self):
        """Un état exporté puis relu donne la suite au bit près ; une lecture interrompue rend la main."""
        arch = self.ouvrir()
        etat = arch.etat_neuf()
        arch.avancer(PROMPT[:12], etat)
        tableaux, meta = arch.exporter_etat(etat)
        relu = arch.importer_etat({k: v.copy() for k, v in tableaux.items()}, meta)
        relu.ids = list(PROMPT[:12])
        attendu = np.asarray(arch.avancer(PROMPT[12:], etat, tous_les_logits=True))
        np.testing.assert_array_equal(np.asarray(arch.avancer(PROMPT[12:], relu, tous_les_logits=True)), attendu)
        cle = next(k for k in tableaux if k.endswith(".K"))
        with self.assertRaises(ValueError):
            arch.importer_etat({**tableaux, cle: tableaux[cle][1:]}, meta)
        self.assertTrue(arch.regler_interruption(lambda: True))
        with self.assertRaises(LectureInterrompue):
            arch.avancer(PROMPT, arch.etat_neuf())
        arch.regler_interruption(None)

    def test_reglage_de_memoire_au_chargement(self):
        with self.assertRaises(NotImplementedError):                 # 501 du serveur : Lumen redémarre le moteur
            self.ouvrir().changer_memoire("econome")

    def test_refus(self):
        arch = self.ouvrir()
        etat = arch.etat_neuf()
        for ids in ([], [-1], [10 ** 6], [1] * (arch.capacite_max + 1)):
            with self.assertRaises(ValueError):
                arch.avancer(ids, etat)
        self.assertEqual(etat.longueur, 0)

    def test_engram_a_part(self):
        """La table Engram dans son propre fichier, comme le vrai modèle ; sans lui, le catalogue dit ce qui manque."""
        plan = fabrique.planifier("deepseek41", **self.FORMATS)
        dossier = Path(self._tmp.name) / "a_part"
        dossier.mkdir()
        plan.meta["deepseek41.engram.file"] = fabrique.Valeur(fabrique.CHAINE, "Engram.gguf")
        fabrique.ecrire(dossier / "modele.gguf", plan.meta, [t for t in plan.tenseurs if "engram_embd" not in t.nom])
        g = ouvrir(str(dossier / "modele.gguf"))
        self.addCleanup(g.fermer)
        self.assertIn("Engram.gguf", catalogue.diagnostic(g))
        fabrique.ecrire(dossier / "Engram.gguf", {"general.architecture": fabrique.Valeur(fabrique.CHAINE, "deepseek41-engram")},
                        [t for t in plan.tenseurs if "engram_embd" in t.nom])
        self.assertIsNone(catalogue.diagnostic(g))
        self.comparer(self.lire(self.ouvrir(g=g), [9, 1]))

    # ---------- carte

    def comparer_carte(self, obtenu):
        """ggml-cuda calcule une partie en demi-précision : un choix presque à égalité peut y basculer, et changer un peu
        les jetons voisins. Les trois quarts des jetons doivent rester à 5e-3 près, et tous se ressembler."""
        attendu = self.attendu
        self.assertEqual(obtenu.shape, attendu.shape)
        ecarts = np.abs(obtenu - attendu).max(1) / np.abs(attendu).max()
        self.assertGreaterEqual(float((ecarts < 5e-3).mean()), 0.75, ecarts)
        cosinus = (obtenu * attendu).sum(1) / np.linalg.norm(obtenu, axis=1) / np.linalg.norm(attendu, axis=1)
        self.assertGreater(float(cosinus.min()), 0.9)

    def etages(self, carte="0.06", ram="0.06", **reglages):
        """Sur la carte, avec trop peu de mémoire pour tous les experts : certains restent sur le SSD."""
        with mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_GIO": carte, "LUMEN_GGML_EXPERTS_RAM_GIO": ram}), \
                mock.patch.object(deepseek41, "FICHES_RELAIS", 5), mock.patch.object(deepseek41, "FICHES_TRANSIT", 3):
            return self.ouvrir("ggml-cuda", **reglages)

    @CARTE
    def test_carte(self):
        with mock.patch.object(deepseek41, "FICHES_RELAIS", 5):
            arch = self.etages()
            self.assertTrue(arch.etages)
            for decoupe in ([], [1] * len(PROMPT), [1, 10, 1, 1, 7], [4, 5, 1, 6], [13, 2]):
                self.comparer_carte(self.lire(arch, list(decoupe)))

    @CARTE
    def test_carte_sans_rejouer(self):
        with mock.patch.object(deepseek41, "FICHES_RELAIS", 5):
            self.comparer_carte(self.lire(self.etages(rejouer=False), [1] * len(PROMPT)))

    @CARTE
    def test_carte_petits_morceaux(self):
        with mock.patch.object(deepseek41, "FICHES_RELAIS", 5), mock.patch.object(deepseek41, "GROUPE", 9), \
                mock.patch.object(deepseek41, "MORCEAU", 4):
            self.comparer_carte(self.lire(self.etages(), []))


if __name__ == "__main__":
    unittest.main()
