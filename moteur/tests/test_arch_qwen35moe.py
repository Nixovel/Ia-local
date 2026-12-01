# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie l'architecture qwen35moe (lumen_moteur/architectures/qwen35moe.py, lot G1) sur des GGUF miniatures à poids
aléatoires (tests/fabrique.py : mélangeur de qwen35, experts IQ2_S dont le bas en IQ3_S sur la couche 0, expert
partagé), avec la référence NumPy. Aucun vrai modèle : du vrai Qwen3.5-397B, seul l'en-tête est lu.

  TestDiagnostic   en-tête du vrai 397B s'il est là (même en cours de téléchargement : morceau 1) ; refus clairs
                   d'une miniature abîmée ; registre (MODULES, classe)
  TestALaMain      logits contre une implémentation NumPy de qwen35moe écrite ici, en float64, sans F
  TestQwen35Moe    experts en RAM = experts lus par le cache SSD (au bit près), même avec un cache trop petit pour
                   une couche entière (groupes) ; un appel = par morceaux = jeton par jeton ; anticipation et
                   recouvrement sans effet sur les logits ; copie d'état indépendante ; générateur et instantanés ;
                   mêmes résultats sur ggml-cpu s'il est là
  TestPuce         (créneau puce : LUMEN_PARITE contient « mlx ») F-mlx contre la référence : génération jeton par
                   jeton (noyaux sur les places de l'arène), lecture du prompt (moe_places, float16), RAM = SSD

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_arch_qwen35moe -v
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fabrique  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul  # noqa: E402
from lumen_moteur.architectures import qwen35moe  # noqa: E402
from lumen_moteur.architectures.qwen35moe import Qwen35Moe  # noqa: E402
from lumen_moteur.gguf import Gguf, _lire_un, ouvrir  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402

REF = calcul.charger("numpy")
TAILLES = dict(couches=8, experts=16, experts_actifs=3, rangs=8, tetes=4)
DOSSIER_397B = Path("~/modeles-geants/qwen3.5-397b-heretic-iq2_m").expanduser()
CRENEAU = "mlx" in [n.strip() for n in os.environ.get("LUMEN_PARITE", "").split(",")]


def _ecart(obtenu, attendu) -> float:
    obtenu, attendu = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    return float(np.abs(obtenu - attendu).max() / max(np.abs(attendu).max(), 1e-30))


def _poids(g, nom: str) -> np.ndarray:
    t = g.tenseurs[nom]
    return decoder(t.nom_type, np.frombuffer(g.octets(nom), dtype=np.uint8)).reshape(
        tuple(reversed(t.dims))).astype(np.float64)


def _rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def qwen35moe_a_la_main(g, ids: list[int]) -> np.ndarray:
    """Logits (T, V) de tous les jetons, en float64 (sémantique de l'en-tête de qwen35moe.py)."""
    m, a = g.meta, "qwen35moe."
    E, H, Hkv, D = (int(m[a + k]) for k in ("embedding_length", "attention.head_count", "attention.head_count_kv",
                                            "attention.key_length"))
    Hk, Dk, Hv, I = (int(m[a + k]) for k in ("ssm.group_count", "ssm.state_size", "ssm.time_step_rank",
                                             "ssm.inner_size"))
    R, base, eps = int(m[a + "rope.dimension_count"]), float(m[a + "rope.freq_base"]), float(
        m[a + "attention.layer_norm_rms_epsilon"])
    L, k = int(m[a + "block_count"]), int(m[a + "expert_used_count"])
    Dv, T = I // Hv, len(ids)
    x = _poids(g, "token_embd.weight")[ids]
    for l in range(L):
        b = f"blk.{l}."
        w = lambda n: _poids(g, b + n)                                           # noqa: E731
        h = _rms(x, w("attn_norm.weight"), eps)
        if b + "attn_qkv.weight" in g.tenseurs:                                  # GDN
            qkv, z = h @ w("attn_qkv.weight").T, h @ w("attn_gate.weight").T
            noyau = w("ssm_conv1d.weight")
            u = np.stack([np.convolve(qkv[:, c], noyau[c, ::-1])[:T] for c in range(qkv.shape[1])], axis=1)
            u = u * _sig(u)
            q = u[:, : Hk * Dk].reshape(T, Hk, Dk)
            kk = u[:, Hk * Dk : 2 * Hk * Dk].reshape(T, Hk, Dk)
            v = u[:, 2 * Hk * Dk :].reshape(T, Hv, Dv)
            q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6)
            kk = kk / np.sqrt((kk * kk).sum(-1, keepdims=True) + 1e-6)
            beta = _sig(h @ w("ssm_beta.weight").T)
            gamma = np.exp(w("ssm_a") * np.logaddexp(0.0, h @ w("ssm_alpha.weight").T + w("ssm_dt.bias")))
            o = np.zeros((T, Hv, Dv))
            for j in range(Hv):
                kappa = j % Hk                                                   # appariement « tuilé » du GGUF
                S = np.zeros((Dk, Dv))
                for t in range(T):
                    kt, qt = kk[t, kappa], q[t, kappa] / np.sqrt(Dk)
                    S = gamma[t, j] * S
                    S = S + beta[t, j] * np.outer(kt, v[t, j] - S.T @ kt)
                    o[t, j] = S.T @ qt
            o = _rms(o, w("ssm_norm.weight"), eps) * (z.reshape(T, Hv, Dv) * _sig(z.reshape(T, Hv, Dv)))
            y = o.reshape(T, Hv * Dv) @ w("ssm_out.weight").T
        else:                                                                    # attention complète à porte
            qg = (h @ w("attn_q.weight").T).reshape(T, H, 2, D)
            q, porte = qg[:, :, 0, :], qg[:, :, 1, :].reshape(T, H * D)
            kk = (h @ w("attn_k.weight").T).reshape(T, Hkv, D)
            v = (h @ w("attn_v.weight").T).reshape(T, Hkv, D)
            q, kk = _rms(q, w("attn_q_norm.weight"), eps), _rms(kk, w("attn_k_norm.weight"), eps)
            rot = np.exp(1j * np.arange(T)[:, None, None] * base ** (-np.arange(R // 2) * 2.0 / R))
            for uu in (q, kk):
                c = (uu[..., : R // 2] + 1j * uu[..., R // 2 : R]) * rot
                uu[..., : R // 2], uu[..., R // 2 : R] = c.real, c.imag
            o = np.zeros((T, H, D))
            futur = np.triu(np.ones((T, T), dtype=bool), 1)
            for t_q in range(H):
                kv = t_q // (H // Hkv)
                s = np.where(futur, -np.inf, q[:, t_q] @ kk[:, kv].T / np.sqrt(D))
                p = np.exp(s - s.max(axis=1, keepdims=True))
                o[:, t_q] = (p / p.sum(axis=1, keepdims=True)) @ v[:, kv]
            y = (o.reshape(T, H * D) * _sig(porte)) @ w("attn_output.weight").T
        x = x + y
        h = _rms(x, w("post_attention_norm.weight"), eps)
        # Experts : softmax, k plus grands, renormalisés ; expert partagé sous porte sigmoïde
        z = h @ w("ffn_gate_inp.weight").T
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        G, U, Dn = w("ffn_gate_exps.weight"), w("ffn_up_exps.weight"), w("ffn_down_exps.weight")
        moe = np.zeros_like(x)
        for t in range(T):
            choix = np.argsort(-p[t], kind="stable")[:k]
            poids = p[t, choix] / p[t, choix].sum()
            for e, pe in zip(choix, poids):
                g_ = G[e] @ h[t]
                moe[t] += pe * (Dn[e] @ (g_ * _sig(g_) * (U[e] @ h[t])))
        gs = h @ w("ffn_gate_shexp.weight").T
        partage = (gs * _sig(gs) * (h @ w("ffn_up_shexp.weight").T)) @ w("ffn_down_shexp.weight").T
        x = x + moe + _sig(h @ w("ffn_gate_inp_shexp.weight"))[:, None] * partage
    return _rms(x, _poids(g, "output_norm.weight"), eps) @ _poids(g, "output.weight").T


class _Miniature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dossier = tempfile.TemporaryDirectory(prefix="lumen-qwen35moe-")
        cls.chemin = fabrique.fabriquer("qwen35moe", "Q8_0", cls._dossier.name, **TAILLES)
        cls.g = ouvrir(cls.chemin)

    @classmethod
    def tearDownClass(cls):
        cls.g.fermer()
        cls._dossier.cleanup()

    def arch(self, F=REF, ram: bool = False, budget: float = 0.0, **reglages) -> Qwen35Moe:
        m = Qwen35Moe()
        m.experts_en_ram = ram
        m.fils_lecture = 4
        for c, v in reglages.items():
            setattr(m, c, v)
        m.charger(self.g, F, A.Plan(contexte=256, type_kv="f32", budget_experts_gio=budget))
        self.addCleanup(m.fermer)
        return m

    def ids(self, n: int, graine: int = 3) -> list[int]:
        return np.random.default_rng(graine).integers(0, 200, n).tolist()


class TestDiagnostic(_Miniature):
    def test_registre(self):
        self.assertEqual(A.MODULES["qwen35moe"], "qwen35moe")
        self.assertIs(A.classe("qwen35moe"), Qwen35Moe)
        self.assertIn("qwen35moe", A.connues())

    def test_miniature(self):
        self.assertIsNone(qwen35moe.diagnostic(self.g))
        d, m = qwen35moe.dimensions(self.g.meta)
        self.assertEqual((d.couches, m.experts, m.actifs, m.ff_expert, m.ff_partage), (8, 16, 3, 256, 128))

    def test_abimee(self):
        g = ouvrir(self.chemin)
        self.addCleanup(g.fermer)
        del g.tenseurs["blk.2.ffn_up_exps.weight"]
        self.assertIn("blk.2.ffn_up_exps.weight absent", qwen35moe.diagnostic(g))
        meta = dict(g.meta)
        g.meta = dict(meta, **{"qwen35moe.expert_used_count": 99})
        self.assertIn("99 experts actifs pour 16", qwen35moe.diagnostic(g))
        g.meta = {k: v for k, v in meta.items() if k != "qwen35moe.ssm.inner_size"}
        self.assertIn("qwen35moe.ssm.inner_size", qwen35moe.diagnostic(g))

    def test_vrai_397b(self):
        """L'en-tête du vrai Qwen3.5-397B-A17B heretic (fichier complet, ou son morceau 1 en cours de
        téléchargement) : lisible, avec les dimensions attendues."""
        fichiers = sorted(DOSSIER_397B.glob("*IQ2_M.gguf")) or sorted(DOSSIER_397B.glob("*IQ2_M.gguf.part1of3"))
        if not fichiers or fichiers[0].stat().st_size < 64 << 20:
            self.skipTest("Qwen3.5-397B absent de cette machine")
        g = Gguf([fichiers[0]])
        _lire_un(fichiers[0], g, leger=True)
        self.assertIsNone(qwen35moe.diagnostic(g))
        d, m = qwen35moe.dimensions(g.meta)
        self.assertEqual((d.couches, d.plongement, d.tetes, d.tetes_kv, d.dim_tete, d.tetes_k, d.tetes_v, d.dim_v),
                         (60, 4096, 32, 2, 256, 16, 64, 128))
        self.assertEqual((m.experts, m.actifs, m.ff_expert, m.ff_partage), (512, 10, 1024, 1024))


class TestALaMain(_Miniature):
    def test_contre_numpy_a_la_main(self):
        """Logits de Qwen35Moe (F-numpy, experts par le cache SSD, lus en deux appels) = qwen35moe_a_la_main."""
        arch = self.arch()
        ids = self.ids(11, graine=5)
        attendu = qwen35moe_a_la_main(self.g, ids)
        etat = arch.etat_neuf()
        obtenu = np.concatenate([arch.avancer(ids[:4], etat, tous_les_logits=True),
                                 arch.avancer(ids[4:], etat, tous_les_logits=True)])
        self.assertLess(_ecart(obtenu, attendu), 1e-4)


class TestQwen35Moe(_Miniature):
    def test_ram_egal_ssd(self):
        """Experts en RAM = experts lus sur le SSD (cache de 8 places par classe : remplacements à chaque couche),
        prompt d'un coup et jeton par jeton. Seul l'ordre des sommes change (les places ne sont pas numérotées comme
        les experts) : ~1e-7 par couche, amplifié par le réseau aléatoire."""
        ids = self.ids(20)
        ram, ssd = self.arch(ram=True), self._ssd(8)
        self.assertEqual(ram.budget_experts_gio, None)
        a = ram.avancer(ids, ram.etat_neuf(), tous_les_logits=True)
        b = ssd.avancer(ids, ssd.etat_neuf(), tous_les_logits=True)
        self.assertLess(_ecart(b, a), 1e-5)
        ea, eb = ram.etat_neuf(), ssd.etat_neuf()
        pa = np.concatenate([ram.avancer([i], ea) for i in ids])
        pb = np.concatenate([ssd.avancer([i], eb) for i in ids])
        self.assertLess(_ecart(pb, pa), 1e-5)
        self.assertGreater(ssd.experts.lus, 2 * 8 * len(ssd.experts.classes))

    def _ssd(self, places: int, F=REF, **reglages) -> Qwen35Moe:
        """Experts sur le SSD, cache de `places` places par classe."""
        return self.arch(F=F, min_places=places, **reglages)

    def test_groupes(self):
        """Un cache de 4 places pour 16 experts : l'union des choix d'un prompt n'y tient pas, la couche est calculée
        par groupes ; mêmes logits que tout en RAM."""
        ids = self.ids(24, graine=9)
        ram, ssd = self.arch(ram=True), self._ssd(4)
        a = ram.avancer(ids, ram.etat_neuf(), tous_les_logits=True)
        b = ssd.avancer(ids, ssd.etat_neuf(), tous_les_logits=True)
        self.assertLess(_ecart(b, a), 1e-5)

    def test_decoupages(self):
        """Un appel = deux appels = jeton par jeton ; morceaux du mélangeur plus petits que le prompt."""
        ids = self.ids(19, graine=4)
        arch = self.arch()
        un = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
        etat = arch.etat_neuf()
        deux = np.concatenate([arch.avancer(ids[:7], etat, tous_les_logits=True),
                               arch.avancer(ids[7:], etat, tous_les_logits=True)])
        etat = arch.etat_neuf()
        pas = np.concatenate([arch.avancer([i], etat) for i in ids])
        petit = self.arch(morceau=5)
        morceaux = petit.avancer(ids, petit.etat_neuf(), tous_les_logits=True)
        for nom, v in (("deux appels", deux), ("jeton par jeton", pas), ("morceaux de 5", morceaux)):
            self.assertLess(_ecart(v, un), 1e-5, nom)

    def test_reglages_sans_effet(self):
        """Anticipation (lectures de fond de la couche suivante), recouvrement (experts présents calculés à part) et
        lectures découpées : mêmes logits (à l'ordre des sommes près)."""
        ids = self.ids(12, graine=2)
        sorties = []
        for reglages in ({"anticipation": 0, "recouvrement": False}, {"anticipation": 6, "recouvrement": True},
                         {"anticipation": 2, "recouvrement": False}, {"mode_lecture": "decoupe"}):
            arch = self._ssd(6, **reglages)
            etat = arch.etat_neuf()
            sorties.append(np.concatenate([arch.avancer([i], etat) for i in ids]))
            if reglages.get("anticipation"):
                self.assertGreater(arch.experts.anticipes_lus, 0)
        for s in sorties[1:]:
            self.assertLess(_ecart(s, sorties[0]), 1e-5)

    def test_copie_etat(self):
        arch = self.arch()
        ids = self.ids(9)
        etat = arch.etat_neuf()
        arch.avancer(ids, etat)
        copie = arch.copier_etat(etat)
        a = arch.avancer([5, 6], etat, tous_les_logits=True)
        b = arch.avancer([5, 6], copie, tous_les_logits=True)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(copie.longueur, len(ids) + 2)

    def test_generateur(self):
        from lumen_moteur.generateur import GenerateurLumen
        from lumen_moteur.serveur import Echantillonnage
        arch = self.arch()
        gen = GenerateurLumen(arch, "essai", 256, debut_reponse=None, journal=lambda *_: None)
        ids = self.ids(15)
        sortie = list(gen.generer(ids, 6, Echantillonnage(temperature=0.0), set()))
        self.assertEqual(len(sortie), 6)
        arch2 = self.arch(ram=True)
        e = arch2.etat_neuf()
        z = arch2.avancer(ids, e)
        attendu = []
        for _ in range(6):
            attendu.append(int(np.argmax(z[-1])))
            z = arch2.avancer([attendu[-1]], e)
        self.assertEqual(sortie, attendu)

    @unittest.skipUnless(importlib.util.find_spec("mlx") is not None, "MLX absent")
    def test_autre_fil(self):
        """Comme dans le serveur : chargé dans un fil, servi dans un autre, redimensionné dans un troisième (F-mlx sur le
        processeur ; rien de paresseux ne doit rester attaché au flux MLX du fil de chargement)."""
        import threading
        arch = self.arch(F=calcul.charger("mlx-cpu"), min_places=8)
        erreurs = []

        def lancer(f):
            def g():
                try:
                    f()
                except Exception as e:                 # remontée au test
                    erreurs.append(e)
            t = threading.Thread(target=g)
            t.start()
            t.join()

        def generer():
            e = arch.etat_neuf()
            z = arch.avancer(self.ids(12), e)
            for _ in range(3):
                z = arch.avancer([int(np.argmax(z[-1]))], e)
        lancer(generer)
        lancer(lambda: arch.experts.redimensionner(arch.experts.budget_octets))
        lancer(generer)
        self.assertEqual(erreurs, [])

    def test_ggml_cpu(self):
        """ggml-cpu : experts lus sur le SSD = experts en RAM (même backend ; ggml somme les choix dans l'ordre des
        rangs, pas des places : au bit près, sans le recouvrement qui coupe la somme en deux). Contre la référence, ggml passe les activations en 8 bits : sur poids
        aléatoires, des routages basculent ; on compare donc la miniature à TOUS experts actifs (aucun choix)."""
        try:
            F = calcul.charger("ggml-cpu")
        except calcul.CalculIndisponible as e:
            self.skipTest(str(e))
        ids = self.ids(14, graine=8)
        ram, ssd = self.arch(F=F, ram=True), self._ssd(8, F=F, recouvrement=False)   # une seule somme d'experts
        a = ram.avancer(ids, ram.etat_neuf(), tous_les_logits=True)
        np.testing.assert_array_equal(ssd.avancer(ids, ssd.etat_neuf(), tous_les_logits=True), a)
        ea, eb = ram.etat_neuf(), ssd.etat_neuf()
        for i in ids[:6]:
            np.testing.assert_array_equal(ram.avancer([i], ea), ssd.avancer([i], eb))
        plein = fabrique.fabriquer("qwen35moe", "Q8_0", self._dossier.name, **dict(TAILLES, experts_actifs=16))
        g = ouvrir(plein)
        self.addCleanup(g.fermer)
        sorties = []
        for backend in (REF, F):
            m = Qwen35Moe()
            m.experts_en_ram, m.fils_lecture = False, 4
            m.charger(g, backend, A.Plan(contexte=256, type_kv="f32", budget_experts_gio=0.0))
            self.addCleanup(m.fermer)
            sorties.append(m.avancer(ids, m.etat_neuf(), tous_les_logits=True))
        r, o = (np.asarray(v, np.float64) for v in sorties)
        cos = (o * r).sum(-1) / np.linalg.norm(o, axis=-1) / np.linalg.norm(r, axis=-1)
        self.assertGreater(float(cos.min()), 0.95)                  # comme test_arch_qwen3 (activations en 8 bits)


@unittest.skipUnless(importlib.util.find_spec("mlx") is not None and CRENEAU,
                     "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class TestPuce(_Miniature):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.M = calcul.charger("mlx")
        # Tous les experts actifs : aucun choix de routage, donc aucun basculement par un arrondi (poids aléatoires)
        cls.chemin_plein = fabrique.fabriquer("qwen35moe", "Q8_0", cls._dossier.name, **dict(TAILLES, experts_actifs=16))
        cls.g_plein = ouvrir(cls.chemin_plein)

    def _arch(self, g, F, ram):
        m = Qwen35Moe()
        m.experts_en_ram, m.fils_lecture = ram, 4
        m.charger(g, F, A.Plan(contexte=256, type_kv="f32", budget_experts_gio=0.0 if not ram else None))
        self.addCleanup(m.fermer)
        return m

    def test_generation(self):
        """Jeton par jeton sur la puce (noyaux sur les places de l'arène) contre la référence : ~1e-4, mêmes mots."""
        ids = self.ids(16)
        ref = self._arch(self.g, REF, True)
        e = ref.etat_neuf()
        attendu = np.concatenate([ref.avancer([i], e) for i in ids])
        for ram in (True, False):
            m = self._arch(self.g, self.M, ram)
            e = m.etat_neuf()
            obtenu = np.concatenate([m.avancer([i], e) for i in ids])
            self.assertLess(_ecart(obtenu, attendu), 2e-3, f"ram={ram}")
            self.assertTrue((obtenu.argmax(-1) == attendu.argmax(-1)).all())

    def test_prompt(self):
        """Lecture d'un prompt (moe_places) : tous experts actifs ; noyaux natifs (experts en float32) jusqu'à 1 024 paires,
        experts déquantifiés en float16 au-delà (~1e-2) ; le cache SSD ne change rien entre deux passes."""
        for n in (40, 80):                  # 640 paires : noyaux natifs ; 1 280 : experts déquantifiés en float16
            ids = self.ids(n)
            ref = self._arch(self.g_plein, REF, True)
            attendu = ref.avancer(ids, ref.etat_neuf(), tous_les_logits=True)
            ssd = self._arch(self.g_plein, self.M, False)
            a = ssd.avancer(ids, ssd.etat_neuf(), tous_les_logits=True)
            b = ssd.avancer(ids, ssd.etat_neuf(), tous_les_logits=True)
            self.assertLess(_ecart(a, attendu), 5e-2 if n > 64 else 2e-2, n)   # projections denses en float16
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
