# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Vérifie le planificateur de placement (lumen_moteur/placement.py, lot C3) sur des machines fictives.

Ni MLX, ni puce graphique, ni modèle chargé : les résumés de modèles reprennent les en-têtes GGUF des modèles de
l'utilisateur (relevés le 26/11/2026 ; comparés aux vrais en-têtes quand ils sont sur cette machine, en-têtes
seulement), et la détection est essayée contre de fausses sorties de nvidia-smi, PowerShell, sysfs et ggml.

Pour chaque machine, les deux modes de mémoire : la répartition attendue (§ 4.3), jamais plus de 90 % de la carte
ni du budget DXGI, l'économe qui prend moins de RAM, le rapide au moins aussi rapide d'après le modèle de vitesse du
§ 4.4, et des vitesses dans les fourchettes du § 4.4 quand il en donne une.

Lancer : .venv/bin/python -m unittest tests.test_placement -v
"""
import glob
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest import mock
from pathlib import Path

from lumen_moteur import placement as P
from lumen_moteur.placement import (Disque, Machine, Mesure, PlacementImpossible, Puce, ResumeModele, appliquer_banc,
                                    budget_carte, budget_ram, choisir_carte, comparer_modes, detecter, lancer_banc,
                                    planifier, resumer, reussite_fixe, reussite_lru)

GIO = 1 << 30
GO = 10 ** 9
ICI = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------------------------------------
# Modèles : résumés tirés des en-têtes (resumer), figés ici pour que les tests tournent partout

QWEN25_7B = ResumeModele(
    "Qwen2.5 Coder 7B Q4_K_M", 28, 3923476480, kv_par_jeton=57344, octets_sortie=447082496,
    octets_plongements=306561024, contexte_max=32768, plongement=3584, vocab=152064, architecture="qwen2")
QWEN38_9B_Q6 = ResumeModele(
    "Qwen3.8 9B Q6_K", 32, 5679564800, kv_par_jeton=32768, octets_sortie=834371584, octets_plongements=834355200,
    octets_mtp=199641088, etat_fixe=52690944, contexte_max=262144, plongement=4096, vocab=248320,
    architecture="qwen35")
# Le même en Q4_K_M (≈ 5,5 Go, ligne « RTX 4060 » du § 4.4) : partie dense et tables réduites d'autant
QWEN38_9B_Q4 = replace(QWEN38_9B_Q6, nom="Qwen3.8 9B Q4_K_M", octets_dense=4_250_000_000, octets_sortie=640_000_000,
                       octets_plongements=470_000_000, octets_mtp=150_000_000)
QWEN38_27B = ResumeModele(
    "Qwen3.8 27B UD-Q4_K_XL", 64, 15258494976, kv_par_jeton=65536, octets_sortie=1042964480,
    octets_plongements=715161600, octets_mtp=351008768, etat_fixe=156893184, contexte_max=262144, plongement=5120,
    vocab=248320, architecture="qwen35")
LLAMA_8B = ResumeModele(
    "BaronLLM Llama 3.1 8B Q6_K", 32, 5726273536, kv_par_jeton=131072, octets_sortie=430956800,
    octets_plongements=430940160, contexte_max=131072, plongement=4096, vocab=128256, architecture="llama")
GEMMA4_26B = ResumeModele(
    "Gemma 4 26B-A4B Q4_K_M", 30, 1044447352, octets_experts=15130180608, kv_par_jeton=20480, nb_experts=128,
    experts_actifs=8, octets_sortie=605564928, octets_plongements=605552640, kv_fenetre_par_jeton=204800,
    fenetre=1024, contexte_max=262144, plongement=2816, vocab=262144, architecture="gemma4", plongements_lies=True)
FLASH_NEXT = ResumeModele(
    "Qwen3.8 Flash-Next Q2_0", 48, 3313149440, octets_experts=33973862400, kv_par_jeton=24576, nb_experts=512,
    experts_actifs=10, octets_sortie=450191360, octets_plongements=273152000, octets_tables=28800138240,
    etat_fixe=117669888, contexte_max=262144, plongement=2560, vocab=248320, architecture="qwen4exp")
# Qwen3.5 2B Q4 (≈ 1,3 Go lus par jeton, § 4.4) : hybride, 6 couches à attention complète sur 24, plongements liés
QWEN35_2B = ResumeModele(
    "Qwen3.5 2B Q4", 24, 880_000_000, kv_par_jeton=6 * 2 * (256 + 256) * 2, octets_sortie=420_000_000,
    octets_plongements=420_000_000, etat_fixe=20_000_000, contexte_max=262144, plongement=2048, vocab=248320,
    architecture="qwen35", plongements_lies=True)

MODELES = (QWEN35_2B, QWEN25_7B, QWEN38_9B_Q4, QWEN38_9B_Q6, LLAMA_8B, QWEN38_27B, GEMMA4_26B, FLASH_NEXT)


# ---------------------------------------------------------------------------------------------------------------------
# Machines fictives


def carte(nom, vram_gio, bande_go, *, libre_gio=None, pilote="vulkan", dxgi_gio=None, type_puce="carte",
          identifiant=""):
    totale = int(vram_gio * GIO)
    libre = int((libre_gio if libre_gio is not None else vram_gio * 0.97) * GIO)
    return Puce(type_puce, nom, totale, libre, bande_go * GO, pilote,
                budget_dxgi=int(dxgi_gio * GIO) if dxgi_gio is not None else None, identifiant=identifiant)


def machine(ram_gio, libre_gio, bande_ram_go, cartes=(), disque="nvme", debit=0.0, systeme="linux"):
    cpu = Puce("processeur", "Processeur de test", int(ram_gio * GIO), int(libre_gio * GIO), bande_ram_go * GO, "cpu")
    return Machine((cpu, *cartes), int(ram_gio * GIO), int(libre_gio * GIO), Disque(disque, debit), systeme)


RTX_4060 = carte("NVIDIA GeForce RTX 4060", 8, 272)
RTX_3060 = carte("NVIDIA GeForce RTX 3060", 12, 360)
RTX_4090 = carte("NVIDIA GeForce RTX 4090", 24, 1008)
GTX_1650 = carte("NVIDIA GeForce GTX 1650", 4, 128)
RADEON_780M = carte("AMD Radeon 780M", 8, 70, type_puce="integree")

PC_4G = machine(4, 3.0, 35, disque="sata")                               # 4 Go, DDR4, sans carte, SSD SATA
PC_8G = machine(8, 5.5, 35)
PC_16G = machine(16, 11.5, 70)                                           # DDR5, sans carte
PC_16G_IGPU = machine(16, 12, 70, [RADEON_780M])
PC_16G_4060 = machine(16, 12, 70, [RTX_4060])
PC_16G_1650 = machine(16, 12, 35, [GTX_1650])
PC_32G_3060 = machine(32, 26, 70, [RTX_3060])
PC_32G_4090 = machine(32, 26, 70, [RTX_4090])
PC_32G_4060 = machine(32, 26, 70, [RTX_4060], debit=7e9)                 # NVMe Gen4
PC_32G_DDR4_3060 = machine(32, 26, 35, [RTX_3060])                     # DDR4 : la part processeur coûte plus
PC_32G_890M = machine(32, 24, 90, [carte("AMD Radeon 890M", 16, 90, type_puce="integree")])   # portable LPDDR5X
PC_64G_4090 = machine(64, 56, 70, [RTX_4090], debit=7e9)
PC_WIN_3060 = machine(32, 26, 70, [carte("NVIDIA GeForce RTX 3060", 12, 360, dxgi_gio=9)], systeme="windows")
PC_32G_4060_SATA = machine(32, 26, 70, [RTX_4060], disque="sata")
# Ce Mac (26/11/2026) : M5, 32 Go, ≈ 11 Gio libres mais 22 Gio disponibles (caches de fichiers, pages inactives),
# SSD interne à 6,7 Go/s mesurés ; la puce graphique voit ≈ 75 % de la mémoire
MAC_M5 = Machine((Puce("processeur", "Apple M5", 32 * GIO, 22 * GIO, 153 * GO, "cpu"),
                  Puce("integree", "Apple M5 (GPU)", 24 * GIO, 22 * GIO, 153 * GO, "metal")),
                 32 * GIO, 11 * GIO, Disque("nvme", 6.7e9), "darwin", ram_disponible=22 * GIO)
PC_32G_4060_HDD = machine(32, 26, 70, [RTX_4060], disque="hdd")

# (nom, machine, modèle, répartition en rapide, en econome, vitesse rapide attendue (§ 4.4) ou None)
CAS = (
    ("PC 4 Go sans carte, Qwen3.5 2B", PC_4G, QWEN35_2B, "processeur", "processeur", (15, 20)),
    ("PC 8 Go sans carte, Qwen3.5 2B", PC_8G, QWEN35_2B, "processeur", "processeur", (15, 20)),
    ("Portable 32 Go, Radeon 890M intégrée, Qwen3.8 9B Q6_K", PC_32G_890M, QWEN38_9B_Q6, "carte", "carte", None),
    ("PC 16 Go, puce intégrée Radeon 780M, Qwen2.5 7B", PC_16G_IGPU, QWEN25_7B, "carte", "carte", None),
    ("RTX 4060 8 Go, Qwen3.8 9B Q4_K_M", PC_16G_4060, QWEN38_9B_Q4, "carte", "carte", (30, 40)),
    ("RTX 4060 8 Go, Qwen2.5 7B", PC_16G_4060, QWEN25_7B, "carte", "carte", None),
    ("GTX 1650 4 Go + 16 Go DDR4, Llama 3.1 8B Q6_K", PC_16G_1650, LLAMA_8B, "couches", "couches", None),
    ("RTX 3060 12 Go + 32 Go, Qwen3.8 9B Q6_K", PC_32G_3060, QWEN38_9B_Q6, "carte", "carte", None),
    ("RTX 3060 12 Go + 32 Go, Qwen3.8 27B", PC_32G_3060, QWEN38_27B, "couches", "couches", (5, 8)),
    ("Windows, RTX 3060 (budget DXGI 9 Gio), Qwen3.8 27B", PC_WIN_3060, QWEN38_27B, "couches", "couches", (4, 8)),
    ("RTX 4090 24 Go, Qwen3.8 27B", PC_32G_4090, QWEN38_27B, "carte", "carte", (40, 55)),
    ("PC 16 Go sans carte, Qwen3.8 9B Q6_K", PC_16G, QWEN38_9B_Q6, "processeur", "processeur", (5, 9)),
    ("RTX 4060 8 Go + 32 Go, Gemma 4 26B-A4B", PC_32G_4060, GEMMA4_26B, "experts_processeur", "experts_processeur",
     None),
    ("RTX 3060 12 Go + 32 Go, Gemma 4 26B-A4B", PC_32G_3060, GEMMA4_26B, "experts_processeur", "experts_processeur",
     None),
    ("RTX 3060 12 Go + 32 Go DDR4, Gemma 4 26B-A4B", PC_32G_DDR4_3060, GEMMA4_26B, "experts_processeur",
     "experts_processeur", None),
    ("RTX 4090 24 Go, Gemma 4 26B-A4B", PC_32G_4090, GEMMA4_26B, "carte", "carte", None),
    ("PC 16 Go sans carte, Gemma 4 26B-A4B", PC_16G, GEMMA4_26B, "ssd", "ssd", (10, 20)),
    ("Flash-Next 66 Go, 32 Go + NVMe + RTX 4060 8 Go", PC_32G_4060, FLASH_NEXT, "ssd", "ssd", (8, 25)),
    ("Flash-Next 66 Go, 64 Go + NVMe + RTX 4090", PC_64G_4090, FLASH_NEXT, "experts_processeur", "ssd", None),
)
# L'économe prend toujours moins de RAM, et NETTEMENT moins (au moins 20 % de moins) sauf là où le réglage n'a pas de
# vrai choix : machine à sa limite (4 Go), couches du processeur indispensables (GTX 1650), ou experts qui tiennent
# déjà dans le budget econome (Gemma 4 26B-A4B avec une carte et 32 Go : ≈ 12 Go dans les deux modes).
SANS_VRAI_CHOIX = ("PC 4 Go sans carte, Qwen3.5 2B", "GTX 1650 4 Go + 16 Go DDR4, Llama 3.1 8B Q6_K",
                   "RTX 4060 8 Go + 32 Go, Gemma 4 26B-A4B", "RTX 3060 12 Go + 32 Go, Gemma 4 26B-A4B",
                   "RTX 3060 12 Go + 32 Go DDR4, Gemma 4 26B-A4B")
# Cas où la mémoire en plus achète de la vitesse (experts gardés en RAM plutôt que relus sur le SSD) : le rapide y est
# strictement plus rapide (au moins 5 %) ; ailleurs, les deux modes ont la même vitesse estimée.
PLUS_RAPIDE = ("PC 16 Go sans carte, Gemma 4 26B-A4B", "Flash-Next 66 Go, 32 Go + NVMe + RTX 4060 8 Go",
               "Flash-Next 66 Go, 64 Go + NVMe + RTX 4090")


def _verifier_securite(test, plan, m):
    """Les règles de sécurité de la carte, pour n'importe quel plan."""
    test.assertLessEqual(plan.octets_carte, plan.budget_carte)
    test.assertLessEqual(plan.octets_ram, plan.budget_ram)
    if plan.carte is not None:
        puce = next(p for p in m.puces if p.nom == plan.carte)
        test.assertLessEqual(plan.octets_carte, 0.90 * puce.memoire_totale, "plus de 90 % de la carte")
        test.assertLessEqual(plan.octets_carte, puce.memoire_libre)
        if m.systeme == "windows" and puce.type == "carte":
            dxgi = puce.budget_dxgi if puce.budget_dxgi is not None else 0.85 * puce.memoire_totale
            test.assertLessEqual(plan.octets_carte, dxgi, "au-delà du budget DXGI")
    test.assertEqual(plan.octets_carte, sum(a.octets for a in plan.arenes if a.ou == "carte"))
    test.assertTrue(all(a.octets >= 0 and a.ou in ("carte", "hote_epingle", "cpu") for a in plan.arenes))


class TestCasTypes(unittest.TestCase):
    """Les machines types, dans les deux modes."""

    @classmethod
    def setUpClass(cls):
        cls.plans = {nom: comparer_modes(modele, m) for nom, m, modele, *_ in CAS}

    def test_au_moins_douze_machines(self):
        self.assertGreaterEqual(len(CAS), 12)
        self.assertGreaterEqual(len({id(m) for _, m, *_ in CAS}), 12)        # 12 machines distinctes au moins

    def test_repartitions(self):
        for nom, m, modele, rapide, econome, _ in CAS:
            with self.subTest(nom):
                self.assertEqual(self.plans[nom]["rapide"].repartition, rapide)
                self.assertEqual(self.plans[nom]["econome"].repartition, econome)

    def test_securite(self):
        for nom, m, *_ in CAS:
            for mode in P.MODES:
                with self.subTest(nom, mode=mode):
                    _verifier_securite(self, self.plans[nom][mode], m)

    def test_econome_prend_moins_de_ram(self):
        for nom, *_ in CAS:
            with self.subTest(nom):
                rapide, econome = self.plans[nom]["rapide"], self.plans[nom]["econome"]
                self.assertLess(econome.octets_ram, rapide.octets_ram)
                self.assertLessEqual(econome.budget_ram, rapide.budget_ram)
                if nom not in SANS_VRAI_CHOIX:
                    self.assertLessEqual(econome.octets_ram, 0.80 * rapide.octets_ram)

    def test_rapide_au_moins_aussi_rapide(self):
        for nom, *_ in CAS:
            with self.subTest(nom):
                rapide, econome = self.plans[nom]["rapide"], self.plans[nom]["econome"]
                self.assertGreaterEqual(rapide.jetons_s, econome.jetons_s)
                if nom in PLUS_RAPIDE:
                    self.assertGreaterEqual(rapide.jetons_s, 1.05 * econome.jetons_s)

    def test_vitesses_du_paragraphe_4_4(self):
        for nom, *_, fourchette in CAS:
            if fourchette:
                with self.subTest(nom):
                    v = self.plans[nom]["rapide"].jetons_s
                    self.assertGreaterEqual(v, fourchette[0])
                    self.assertLessEqual(v, fourchette[1])

    def test_modes_econome_kv_q8_et_deux_instantanes_au_plus(self):
        for nom, *_ in CAS:
            with self.subTest(nom):
                econome = self.plans[nom]["econome"]
                self.assertEqual(econome.type_kv, "q8_0")
                self.assertGreaterEqual(econome.instantanes, 1)
                self.assertLessEqual(econome.instantanes, 2)

    def test_explications_en_francais(self):
        for nom, *_ in CAS:
            for mode in P.MODES:
                with self.subTest(nom, mode=mode):
                    plan = self.plans[nom][mode]
                    texte = plan.explication
                    self.assertIn("Cache KV en", texte)
                    self.assertIn("Vitesse estimée", texte)
                    self.assertIn("Mode rapide" if mode == "rapide" else "Mode économe", texte)
                    if plan.repartition == "couches":
                        self.assertIn(f"{plan.couches_carte} couches sur la carte", texte)
                        self.assertIn(f"{plan.nb_couches - plan.couches_carte} sur le processeur, car", texte)

    def test_vers_ps(self):
        for nom, *_ in CAS:
            plan = self.plans[nom]["rapide"]
            with self.subTest(nom):
                ps = json.loads(json.dumps(plan.vers_ps("lumen/test", "2026-11-26T12:00:00Z")))
                self.assertEqual(ps["size_vram"], plan.octets_carte)
                self.assertEqual(ps["context_length"], plan.contexte)
                lp = ps["lumen_plan"]
                for cle in ("repartition", "memoire", "backend", "couches_carte", "type_kv", "arenes", "explication",
                            "jetons_s_estimes", "octets_ram", "octets_carte"):
                    self.assertIn(cle, lp)
                self.assertEqual(lp["repartition"], plan.repartition)
                if plan.type_carte == "integree":
                    self.assertEqual(ps["size"], plan.octets_ram)       # la puce intégrée est dans la RAM
                else:
                    self.assertEqual(ps["size"], plan.octets_ram + plan.octets_carte)


class TestRepartitions(unittest.TestCase):
    """Le détail de chaque répartition."""

    def test_pc_4_go(self):
        for mode in P.MODES:
            plan = planifier(QWEN35_2B, PC_4G, mode)
            self.assertEqual(plan.backend, "ggml-cpu")
            self.assertIsNone(plan.carte)
            self.assertLessEqual(plan.octets_ram, 3 * GIO)
            self.assertIn("pas de carte graphique", plan.explication)

    def test_puce_integree_comptee_dans_la_ram(self):
        plan = planifier(QWEN25_7B, PC_16G_IGPU, "rapide")
        self.assertEqual(plan.type_carte, "integree")
        self.assertEqual(plan.backend, "ggml-vulkan")
        self.assertGreaterEqual(plan.octets_ram, plan.octets_carte)
        self.assertIn("puce intégrée", plan.explication)

    def test_couches_27b_sur_3060(self):
        plan = planifier(QWEN38_27B, PC_32G_3060, "rapide")
        self.assertTrue(20 <= plan.couches_carte < 64, plan.couches_carte)
        self.assertEqual(plan.goulot, "processeur")
        self.assertGreater(plan.octets("poids", "cpu"), 3 * GO)
        self.assertIn("La part du processeur limite la vitesse", plan.explication)

    def test_rapide_prend_q8_seulement_s_il_va_plus_vite(self):
        # Tout tient sur la 4090 en f16 : rapide garde f16 ; sur la 3060, q8_0 met plus de couches sur la carte
        self.assertEqual(planifier(QWEN38_27B, PC_32G_4090, "rapide").type_kv, "f16")
        p_q8 = planifier(QWEN38_27B, PC_32G_3060, "rapide")
        self.assertEqual(p_q8.type_kv, "q8_0")
        f16 = P._Essai(QWEN38_27B, PC_32G_3060, "rapide", 32768, 32768, "f16", 4, budget_ram(PC_32G_3060, "rapide"),
                       RTX_3060, budget_carte(RTX_3060), part_instantanes=0.20).couches()
        self.assertLess(f16.couches_carte, p_q8.couches_carte)
        self.assertLess(f16.jetons_s, p_q8.jetons_s)

    def test_experts_sur_le_processeur(self):
        plan = planifier(GEMMA4_26B, PC_32G_4060, "rapide")
        e = plan.experts
        self.assertEqual(plan.couches_carte, plan.nb_couches)        # partie dense entière sur la carte
        self.assertTrue(plan.sortie_carte)
        self.assertGreater(e.places_carte, 0)                        # les plus utilisés restent aussi sur la carte
        self.assertEqual(e.octets_ssd, 0)
        self.assertEqual(e.octets_ssd_par_jeton, 0)
        self.assertAlmostEqual(e.reussite, 1.0)
        self.assertEqual(e.calcul_ram, "processeur")                 # DDR5 : calculer sur place plutôt que copier
        self.assertEqual(e.octets_carte + e.octets_ram, e.places_carte * e.taille_place + e.places_ram * e.taille_place)
        self.assertGreaterEqual(e.places_carte + e.places_ram, 128 * 30)
        self.assertIn("experts sur le processeur", plan.explication)

    def test_experts_copies_vers_la_carte_si_la_ram_est_lente(self):
        m = machine(32, 26, 17, [RTX_3060])                                 # DDR4 en simple canal : ≈ 17 Go/s
        plan = planifier(GEMMA4_26B, m, "rapide")
        self.assertEqual(plan.repartition, "experts_processeur")
        self.assertEqual(plan.experts.calcul_ram, "copie_carte")
        self.assertIn(("experts", "hote_epingle"), {(a.role, a.ou) for a in plan.arenes})
        self.assertIn("copiés de la RAM vers la carte", plan.explication)

    def test_flash_next_trois_etages(self):
        rapide, econome = planifier(FLASH_NEXT, PC_32G_4060, "rapide"), planifier(FLASH_NEXT, PC_32G_4060, "econome")
        for plan in (rapide, econome):
            ou = {(a.role, a.ou) for a in plan.arenes}
            self.assertIn(("experts", "carte"), ou)                  # étage 1 : arène sur la carte
            self.assertIn(("experts", "hote_epingle"), ou)           # étage 2 : RAM épinglée
            self.assertIn(("zones", "hote_epingle"), ou)             # zones tampon du prompt
            self.assertGreater(plan.experts.octets_ssd, 0)           # étage 3 : le SSD
            self.assertGreater(plan.octets_disque_par_jeton, 0)
            self.assertEqual(plan.octets("poids", "cpu"), 0)         # partie dense entière sur la carte
            self.assertIn("SSD NVMe", plan.explication)
            self.assertIn("experts chauds sur la carte", plan.explication.lower())
        # Économe : environ 11 à 14 Go de RAM, comme sur Mac ; rapide : plus d'experts en RAM, moins de disque
        self.assertGreaterEqual(econome.octets_ram, 11 * GO)
        self.assertLessEqual(econome.octets_ram, 14 * GO)
        self.assertGreater(rapide.octets_ram, 18 * GO)
        self.assertGreater(rapide.experts.reussite, econome.experts.reussite)
        self.assertLess(rapide.octets_disque_par_jeton, econome.octets_disque_par_jeton)
        self.assertLess(rapide.octets_disque_long_prompt, econome.octets_disque_long_prompt)

    def test_flash_next_sur_sata_refuse(self):
        for m, mot in ((PC_32G_4060_SATA, "SSD SATA"), (PC_32G_4060_HDD, "disque dur")):
            for mode in P.MODES:
                with self.subTest(mot, mode=mode):
                    with self.assertRaises(PlacementImpossible) as e:
                        planifier(FLASH_NEXT, m, mode)
                    message = str(e.exception)
                    self.assertIn(mot, message)
                    self.assertIn("NVMe", message)
                    self.assertIn("modèle géant", message)
                    self.assertIn("d'attente", message)

    def test_modele_moyen_tenant_en_ram_accepte_sur_sata(self):
        # Gemma tient en RAM et sur la carte sans lire le disque à chaque mot : un SSD SATA ne gêne pas
        m = replace(PC_32G_4060, disque=Disque("sata"))
        plan = planifier(GEMMA4_26B, m, "rapide")
        self.assertEqual(plan.repartition, "experts_processeur")
        # en econome, le SATA interdit d'aller lire des experts sur le disque : plus de RAM, avec un avertissement
        econome = planifier(GEMMA4_26B, replace(PC_32G_4060, disque=Disque("sata"), ram_totale=20 * GIO,
                                                ram_libre=16 * GIO), "econome")
        self.assertNotEqual(econome.repartition, "ssd")

    def test_dense_trop_gros_refuse(self):
        with self.assertRaises(PlacementImpossible) as e:
            planifier(QWEN38_27B, PC_8G, "rapide")
        self.assertIn("ne tient pas sur cette machine", str(e.exception))
        self.assertIn("quantification plus forte", str(e.exception))

    def test_budget_dxgi_windows(self):
        avec = machine(32, 26, 70, [carte("NVIDIA GeForce RTX 3060", 12, 360, dxgi_gio=9)], systeme="windows")
        sans = machine(32, 26, 70, [RTX_3060], systeme="windows")
        for m, plafond in ((avec, 9 * GIO), (sans, 0.85 * 12 * GIO)):
            for mode in P.MODES:
                plan = planifier(QWEN38_27B, m, mode)
                _verifier_securite(self, plan, m)
                self.assertLessEqual(plan.octets_carte, plafond)
        self.assertIn("budget DXGI", planifier(QWEN38_27B, avec, "rapide").explication)
        # sous Linux, la même carte prend plus de couches
        self.assertGreater(planifier(QWEN38_27B, PC_32G_3060, "rapide").couches_carte,
                           planifier(QWEN38_27B, avec, "rapide").couches_carte)

    def test_securite_toutes_combinaisons(self):
        machines = {PC_4G, PC_8G, PC_16G, PC_16G_IGPU, PC_16G_4060, PC_16G_1650, PC_32G_3060, PC_32G_4090, PC_32G_4060,
                    machine(32, 26, 70, [carte("RTX 3060", 12, 360, dxgi_gio=9.5)], systeme="windows"),
                    machine(64, 50, 70, [carte("RTX 4070", 12, 504, libre_gio=6)])}     # carte déjà occupée
        essais = 0
        for m in machines:
            for modele in MODELES:
                for mode in P.MODES:
                    try:
                        plan = planifier(modele, m, mode)
                    except PlacementImpossible:
                        continue
                    essais += 1
                    _verifier_securite(self, plan, m)
        self.assertGreater(essais, 100)

    def test_carte_occupee_par_une_autre_application(self):
        m = machine(64, 50, 70, [carte("NVIDIA GeForce RTX 4070", 12, 504, libre_gio=6)])
        plan = planifier(QWEN38_27B, m, "rapide")
        self.assertLessEqual(plan.octets_carte, 6 * GIO)
        self.assertIn("sa mémoire libre", plan.explication)

    def test_contexte_reduit_si_necessaire(self):
        # Llama 3.1 8B (contexte de 128 K) sur un PC de 12 Go sans carte : le cache KV de 128 K jetons ne tient pas
        m = machine(12, 9.5, 35)
        plan = planifier(LLAMA_8B, m, "rapide", contexte=131072)
        self.assertLess(plan.contexte, 131072)
        self.assertEqual(plan.contexte_demande, 131072)
        self.assertIn("contexte ramené de 131 072", plan.explication)

    def test_contexte_borne_par_le_modele(self):
        self.assertEqual(planifier(QWEN25_7B, PC_32G_4090, "rapide", contexte=200000).contexte, 32768)
        self.assertEqual(planifier(QWEN25_7B, PC_32G_4090, "rapide").contexte, 32768)

    def test_backend_impose(self):
        plan = planifier(QWEN25_7B, PC_16G_4060, "rapide", backend="ggml-cpu")
        self.assertEqual(plan.repartition, "processeur")
        self.assertEqual(plan.backend, "ggml-cpu")
        self.assertIn("LUMEN_CALCUL=ggml-cpu", plan.explication)
        # un backend absent de la machine : pas de carte
        self.assertIsNone(choisir_carte(PC_16G_4060, "ggml-cuda"))

    def test_mode_inconnu(self):
        with self.assertRaises(ValueError):
            planifier(QWEN25_7B, PC_16G_4060, "turbo")
        with self.assertRaises(ValueError):
            budget_ram(PC_16G_4060, "turbo")

    def test_budgets_des_modes(self):
        m = PC_32G_4060
        self.assertEqual(budget_ram(m, "econome"), 12 * GIO)                 # ≈ 12,9 Go
        self.assertGreater(budget_ram(m, "rapide"), 20 * GIO)
        self.assertLessEqual(budget_ram(m, "rapide"), m.ram_libre)
        self.assertEqual(budget_ram(PC_16G, "econome"), 8 * GIO)              # la moitié de la RAM
        self.assertEqual(budget_carte(RTX_4060), int(0.9 * 8 * GIO))

    def test_econome_qui_ne_peut_pas_descendre(self):
        plan = planifier(QWEN38_9B_Q6, PC_16G, "econome")
        self.assertGreater(plan.octets_ram, budget_ram(PC_16G, "econome"))
        self.assertTrue(any("ne peut pas descendre" in a for a in plan.avertissements))
        self.assertGreaterEqual(plan.instantanes, 1)


class TestCeMac(unittest.TestCase):
    """Flash-Next Q2_0 sur ce Mac, comparé au vrai moteur (mesures du 26/11/2026) : econome = 6,5 Gio d'experts,
    empreinte de 11,4 à 12,5 Gio, 12 jetons/s ; rapide = 14 Gio d'experts, empreinte de 19,7 Gio, 15 à 16 jetons/s."""

    def test_deux_modes_proches_des_mesures(self):
        plans = comparer_modes(FLASH_NEXT, MAC_M5)
        for mode, (ram, experts, vitesse) in {"econome": ((11.4, 12.5), 6.5, 12), "rapide": ((19.7, 19.7), 14, 15.5)}.items():
            with self.subTest(mode):
                plan = plans[mode]
                _verifier_securite(self, plan, MAC_M5)
                self.assertEqual((plan.repartition, plan.backend, plan.type_carte), ("ssd", "ggml-metal", "integree"))
                self.assertEqual(plan.ram_manquante, 0)
                self.assertGreaterEqual(plan.octets_ram / GIO, ram[0] * 0.9)
                self.assertLessEqual(plan.octets_ram / GIO, ram[1] * 1.1)
                self.assertAlmostEqual(plan.experts.octets_carte / GIO, experts, delta=0.25 * experts)
                self.assertAlmostEqual(plan.jetons_s, vitesse, delta=0.25 * vitesse)
                self.assertIn("Mémoire unifiée", plan.explication)
                self.assertEqual(plan.experts.octets_ram, 0)              # une seule arène, lue par la puce
                self.assertFalse(any("Fermez" in a or "fermez" in a for a in plan.avertissements))
        self.assertGreater(plans["rapide"].jetons_s, plans["econome"].jetons_s)

    def test_moteur_deja_charge(self):
        # Un autre modèle occupe la mémoire : 6 Gio disponibles seulement. Ce n'est pas un refus : le plan est fait
        # pour la mémoire de l'ordinateur, avec un avertissement, et le mode économe marche.
        occupe = replace(MAC_M5, ram_libre=1 * GIO, ram_disponible=6 * GIO,
                         puces=tuple(replace(p, memoire_libre=6 * GIO) for p in MAC_M5.puces))
        for mode in P.MODES:
            with self.subTest(mode):
                plan = planifier(FLASH_NEXT, occupe, mode)
                self.assertEqual(plan.repartition, "ssd")
                self.assertGreater(plan.ram_manquante, 0)
                self.assertIn("fermez des applications", plan.avertissements[0])
                self.assertIn("fermez des applications", plan.explication)
        self.assertLessEqual(planifier(FLASH_NEXT, occupe, "econome").octets_ram, 12 * GIO)
        self.assertLessEqual(planifier(FLASH_NEXT, occupe, "rapide").octets_ram, 0.65 * 32 * GIO)

    def test_memoire_disponible_et_non_libre(self):
        # Les budgets partent de la mémoire disponible, pas de la mémoire libre
        self.assertEqual(MAC_M5.disponible, 22 * GIO)
        self.assertGreater(budget_ram(MAC_M5, "rapide"), 15 * GIO)
        self.assertEqual(machine(16, 8, 70).disponible, 8 * GIO)          # sans mesure à part : la mémoire libre

    def test_vraiment_impossible_reste_refuse(self):
        petit = replace(MAC_M5, ram_totale=8 * GIO, ram_libre=1 * GIO, ram_disponible=2 * GIO,
                        puces=tuple(replace(p, memoire_totale=6 * GIO, memoire_libre=2 * GIO) for p in MAC_M5.puces))
        with self.assertRaises(PlacementImpossible):
            planifier(FLASH_NEXT, petit, "econome")


class TestProprietes(unittest.TestCase):
    """Les garanties des deux modes et les règles de sécurité, sur des machines tirées au hasard (graine fixe)."""

    def test_machines_au_hasard(self):
        import random
        rnd = random.Random(42)
        couples = 0
        for _ in range(600):
            ram = rnd.choice([4, 8, 12, 16, 24, 32, 48, 64])
            bande = rnd.choice([17, 35, 50, 70, 90])
            cartes, tirage = [], rnd.random()
            if tirage < 0.6:
                v = rnd.choice([2, 4, 6, 8, 10, 12, 16, 20, 24])
                cartes = [carte("Carte", v, rnd.choice([128, 192, 272, 360, 504, 1008]),
                                libre_gio=v * rnd.uniform(0.5, 0.98),
                                dxgi_gio=v * rnd.uniform(0.7, 0.95) if rnd.random() < 0.3 else None)]
            elif tirage < 0.75:
                cartes = [carte("Puce intégrée", ram / 2, bande, type_puce="integree")]
            m = machine(ram, ram * rnd.uniform(0.45, 0.9), bande, cartes,
                        disque=rnd.choice(["nvme", "nvme", "sata", "hdd", "inconnu"]),
                        systeme=rnd.choice(["linux", "windows"]))
            modele = rnd.choice(MODELES)
            contexte = rnd.choice([None, 4096, 8192, 65536, 131072])
            plans = {}
            for mode in P.MODES:
                try:
                    plans[mode] = planifier(modele, m, mode, contexte)
                    _verifier_securite(self, plans[mode], m)
                except PlacementImpossible:
                    pass
            self.assertIn(set(plans), ({"rapide", "econome"}, set()), "un seul des deux modes possible")
            if plans:
                couples += 1
                rapide, econome = plans["rapide"], plans["econome"]
                self.assertLessEqual(econome.octets_ram, rapide.octets_ram)
                if rapide.contexte == econome.contexte:
                    self.assertGreaterEqual(rapide.jetons_s, econome.jetons_s * (1 - 1e-9))
        self.assertGreater(couples, 300)


class TestModeleDeVitesse(unittest.TestCase):

    def test_reussite_du_cache(self):
        # Mesures de Flash-Next (docs/mlx-et-ssd.md) : 2,1 Go → 53 %, 4,1 → 69 %, 8,3 → 86 %, 16,6 → 95,6 % sur 34 Go
        for go, attendu in ((2.1, 0.53), (4.1, 0.69), (8.3, 0.86), (16.6, 0.956)):
            self.assertAlmostEqual(reussite_lru(go / 34), attendu, delta=0.01)
        self.assertEqual(reussite_lru(0), 0)
        self.assertEqual(reussite_lru(1), 1)
        valeurs = [reussite_lru(i / 100) for i in range(101)]
        self.assertEqual(valeurs, sorted(valeurs))
        for i in range(101):
            f = i / 100
            self.assertLessEqual(reussite_fixe(f), reussite_lru(f) + 1e-12)
            self.assertGreaterEqual(reussite_fixe(f), f - 1e-12)

    def test_formule_du_paragraphe_4_4(self):
        # jetons/s ≈ 0,75 × bande passante ÷ octets lus par jeton (hors cache KV et surcoût fixe)
        plan = planifier(QWEN38_27B, PC_32G_4090, "rapide")
        theorique = 0.75 * 1008e9 / QWEN38_27B.octets_lus_par_jeton
        self.assertGreater(plan.jetons_s, 0.85 * theorique)
        self.assertLess(plan.jetons_s, theorique)

    def test_moe_ne_lit_que_les_experts_actifs(self):
        self.assertAlmostEqual(GEMMA4_26B.octets_lus_par_jeton / GO, 2.6, delta=0.1)       # § 4.4 : ≈ 2,5 Go
        experts = FLASH_NEXT.octets_experts * FLASH_NEXT.part_active
        self.assertAlmostEqual(experts / GO, 0.66, delta=0.01)                             # § 4.4 : ≈ 0,66 Go

    def test_cache_kv(self):
        self.assertEqual(QWEN25_7B.octets_kv(1000), 57344 * 1000)
        self.assertEqual(QWEN25_7B.octets_kv(1000, "q8_0"), int(57344 * 1000 * 34 / 64))
        # fenêtre glissante : bornée à 1 024 jetons
        self.assertEqual(GEMMA4_26B.octets_kv(100000) - GEMMA4_26B.octets_kv(50000), 20480 * 50000)

    def test_carte_plus_rapide_que_processeur(self):
        avec = planifier(QWEN25_7B, PC_16G_4060, "rapide")
        sans = planifier(QWEN25_7B, PC_16G_4060, "rapide", backend="ggml-cpu")
        self.assertGreater(avec.jetons_s, 3 * sans.jetons_s)


class TestResumer(unittest.TestCase):
    """resumer() sur des en-têtes : miniatures de la fabrique (lot S4) et, s'ils sont là, les vrais modèles."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ICI))
        import fabrique
        cls.fabrique = fabrique
        cls.dossier = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.dossier.cleanup()

    def _resume(self, architecture, **tailles):
        return resumer(self.fabrique.fabriquer(architecture, "Q8_0", self.dossier.name, **tailles))

    def test_llama(self):
        r = self._resume("llama")
        self.assertEqual(r.nb_couches, 2)
        self.assertFalse(r.moe)
        self.assertEqual(r.kv_par_jeton, 2 * 2 * (64 + 64) * 2)           # couches × têtes KV × (K + V) × f16
        self.assertGreater(r.octets_dense, 0)
        self.assertGreater(r.octets_sortie, 0)

    def test_qwen35_hybride(self):
        r = self._resume("qwen35")
        self.assertEqual(r.nb_couches, 4)                                   # sans la couche MTP
        self.assertGreater(r.octets_mtp, 0)
        self.assertEqual(r.kv_par_jeton, 1 * 2 * (64 + 64) * 2)           # une couche à attention sur 4
        self.assertGreater(r.etat_fixe, 0)                                  # états GDN

    def test_gemma4_moe_a_fenetre(self):
        r = self._resume("gemma4", experts=4)
        self.assertTrue(r.moe)
        self.assertEqual((r.nb_experts, r.experts_actifs), (4, 2))
        self.assertEqual(r.fenetre, 64)
        self.assertGreater(r.kv_fenetre_par_jeton, r.kv_par_jeton)
        self.assertTrue(r.plongements_lies)
        self.assertEqual(r.octets_fichier, r.octets_poids)                  # table des mots comptée une fois

    def test_boucles_inkling(self):
        r = self._resume("inkling2_loop")
        self.assertAlmostEqual(r.facteur_lecture, (9 + 3 * 2) / 9)

    def test_plan_d_une_miniature(self):
        r = self._resume("qwen3moe")
        for mode in P.MODES:
            plan = planifier(r, PC_4G, mode)
            self.assertEqual(plan.repartition, "processeur")

    def test_octets_rearrangeables(self):
        """Poids que F-ggml réarrangerait : les matrices des formats de FORMATS_REARRANGES (Q4_K sur ARM et x86),
        sans la table des mots (sauf liée à la sortie) ni les experts routés. Le plan processeur les compte tous."""
        chemin = self.fabrique.fabriquer("qwen3moe", "Q4_K", self.dossier.name)
        with mock.patch.object(P.platform, "machine", return_value="arm64"):
            r = resumer(chemin)
        self.assertGreater(r.octets_rearrangeables, 0)
        self.assertLessEqual(r.octets_rearrangeables, r.octets_dense + r.octets_sortie)
        for mode in P.MODES:
            plan = planifier(r, PC_4G, mode)
            self.assertEqual(plan.octets_rearranges, r.octets_rearrangeables)
            self.assertTrue(plan.rearrangement)
            self.assertIn("réarrangés", plan.explication)
            self.assertEqual(plan.vers_dict()["octets_rearranges"], plan.octets_rearranges)
        with mock.patch.object(P.platform, "machine", return_value="riscv64"):
            r = resumer(chemin)
        self.assertEqual(r.octets_rearrangeables, 0)                       # processeur sans format réarrangé
        self.assertFalse(planifier(r, PC_4G).rearrangement)
        with mock.patch.object(P.platform, "machine", return_value="arm64"):
            r = resumer(self.fabrique.fabriquer("qwen3moe", "Q8_0", self.dossier.name))
        self.assertEqual(r.octets_rearrangeables, 0)                       # Q8_0 : arrondi différent, gardé en mmap

    def test_experts_du_ssd_pas_rearranges(self):
        """Répartition ssd : seule la partie dense peut être réarrangée, jamais les experts (arènes du disque)."""
        r = replace(FLASH_NEXT, octets_rearrangeables=3_000_000_000)
        vus = 0
        for nom, m, *_ in CAS:
            for mode in P.MODES:
                try:
                    plan = planifier(r, m, mode)
                except P.PlacementImpossible:
                    continue
                if plan.repartition == "ssd":
                    vus += 1
                    self.assertLessEqual(plan.octets_rearranges, r.octets_rearrangeables, nom)
        self.assertGreater(vus, 0)

    def test_vrais_entetes(self):
        """Les résumés figés plus haut sont ceux des vrais en-têtes (seulement si les modèles sont sur cette machine)."""
        blobs = os.path.expanduser("~/.ollama/models/blobs")
        geants = os.path.expanduser("~/modeles-geants/flash-next-q2_0/"
                                    "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf")
        chemins = [c for c in glob.glob(os.path.join(blobs, "sha256-*")) if os.path.getsize(c) > 2e8]
        chemins += [geants] if os.path.exists(geants) else []
        if not chemins:
            self.skipTest("modèles de l'utilisateur absents de cette machine")
        attendus = {"qwen2": [QWEN25_7B], "qwen35": [QWEN38_27B, QWEN38_9B_Q6], "llama": [LLAMA_8B],
                    "gemma4": [GEMMA4_26B], "qwen4exp": [FLASH_NEXT]}
        compares = 0
        for c in chemins:
            with open(c, "rb") as f:
                if f.read(4) != b"GGUF":
                    continue
            try:
                r = resumer(c)
            except ValueError:
                continue                                                    # projecteur de vision (clip)
            for a in attendus.get(r.architecture, []):
                if a.nb_couches == r.nb_couches and abs(a.octets_dense - r.octets_dense) < 0.01 * a.octets_dense:
                    compares += 1
                    for champ in ("octets_experts", "kv_par_jeton", "kv_fenetre_par_jeton", "nb_experts",
                                  "experts_actifs", "octets_sortie", "octets_plongements", "octets_tables", "fenetre"):
                        self.assertEqual(getattr(r, champ), getattr(a, champ), f"{r.nom} : {champ}")
        self.assertGreater(compares, 0)


# ---------------------------------------------------------------------------------------------------------------------
# Micro-banc et choix du pilote


class FauxBanc:
    def __init__(self, bandes: dict, erreurs=()):
        self.bandes, self.erreurs, self.appels = bandes, set(erreurs), []

    def mesurer(self, puce):
        self.appels.append((puce.pilote, puce.nom))
        if puce.pilote in self.erreurs:
            raise RuntimeError("pilote absent")
        return Mesure(puce.pilote, puce.nom, self.bandes.get(puce.pilote), duree_s=1.0)


class TestBancEtPilotes(unittest.TestCase):

    def setUp(self):
        self.vk = carte("NVIDIA GeForce RTX 3060", 12, 360, pilote="vulkan")
        self.cu = carte("NVIDIA GeForce RTX 3060", 12, 360, pilote="cuda")
        self.m = machine(32, 26, 70, [self.cu, self.vk])

    def test_une_carte_vue_par_deux_pilotes(self):
        self.assertEqual(choisir_carte(self.m).pilote, "vulkan")            # § 4.3 : Vulkan au premier jalon
        plan = planifier(QWEN25_7B, self.m, "rapide")
        self.assertEqual(plan.backend, "ggml-vulkan")
        self.assertFalse(any("Plusieurs puces" in a for a in plan.avertissements))

    def test_banc_choisit_cuda_s_il_est_plus_rapide(self):
        with tempfile.TemporaryDirectory() as d:
            banc = FauxBanc({"cuda": 300e9, "vulkan": 250e9, "cpu": 50e9})
            mesures = lancer_banc(self.m, banc, Path(d) / "banc.json")
            m2 = appliquer_banc(self.m, mesures)
        self.assertEqual(choisir_carte(m2).pilote, "cuda")
        self.assertTrue(all(p.mesuree for p in m2.puces))
        self.assertAlmostEqual(m2.processeur.bande_passante, 50e9 / P.ETA)
        plan = planifier(QWEN25_7B, m2, "rapide")
        self.assertEqual(plan.backend, "ggml-cuda")
        self.assertFalse(any("micro-banc" in a for a in plan.avertissements))

    def test_banc_garde_ses_mesures(self):
        with tempfile.TemporaryDirectory() as d:
            chemin = Path(d) / "banc.json"
            banc = FauxBanc({"cuda": 300e9, "vulkan": 250e9, "cpu": 50e9})
            lancer_banc(self.m, banc, chemin)
            self.assertEqual(len(banc.appels), 3)
            lancer_banc(self.m, banc, chemin)                               # deuxième lancement : rien à mesurer
            self.assertEqual(len(banc.appels), 3)
            lancer_banc(self.m, banc, chemin, forcer=True)
            self.assertEqual(len(banc.appels), 6)
            self.assertEqual(len(json.loads(chemin.read_text())), 3)

    def test_pilote_casse_ecarte(self):
        with tempfile.TemporaryDirectory() as d:
            mesures = lancer_banc(self.m, FauxBanc({"cuda": 300e9, "cpu": 50e9}, erreurs={"vulkan"}),
                                  Path(d) / "banc.json")
        self.assertTrue(any(m.erreur for m in mesures))
        m2 = appliquer_banc(self.m, mesures)
        self.assertEqual([p.pilote for p in m2.cartes], ["cuda"])

    def test_plusieurs_cartes(self):
        m = machine(64, 50, 70, [RTX_3060, RTX_4090])
        self.assertEqual(choisir_carte(m).nom, RTX_4090.nom)
        self.assertEqual(choisir_carte(machine(32, 26, 70, [RADEON_780M, RTX_4060])).nom, RTX_4060.nom)
        plan = planifier(QWEN25_7B, m, "rapide")
        self.assertTrue(any("Plusieurs puces" in a for a in plan.avertissements))


# ---------------------------------------------------------------------------------------------------------------------
# Détection


class FauxGgmlHaut:
    """Faux calcul/ggml/_lib.py qui expose puces()."""

    @staticmethod
    def puces():
        return [{"nom": "CPU", "type": 0, "backend": "CPU", "memoire_libre": 0, "memoire_totale": 0},
                {"nom": "NVIDIA GeForce RTX 4060", "identifiant": "CUDA0", "type": "carte", "backend": "CUDA",
                 "memoire_libre": 7 * GIO, "memoire_totale": 8 * GIO},
                {"nom": "NVIDIA GeForce RTX 4060", "identifiant": "Vulkan0", "type": 1, "backend": "Vulkan",
                 "memoire_libre": 7 * GIO, "memoire_totale": 8 * GIO},
                {"nom": "AMD Radeon 780M", "identifiant": "Vulkan1", "type": 2, "backend": "Vulkan",
                 "memoire_libre": 3 * GIO, "memoire_totale": 4 * GIO}]


class FauxGgmlC:
    """Faux module qui expose les fonctions C de ggml-backend.h (appelées comme ctypes les appellerait)."""
    GGML_BACKEND_DEVICE_TYPE_IGPU = 2
    GGML_BACKEND_DEVICE_TYPE_ACCEL = 3
    _devs = [("CPU", b"Processeur", 0, 0, 0, b"CPU"), ("Vulkan0", b"AMD Radeon RX 7800 XT", 1, 15 * GIO, 16 * GIO,
             b"Vulkan"), ("BLAS", b"OpenBLAS", 3, 0, 0, b"BLAS")]

    def ggml_backend_dev_count(self):
        return len(self._devs)

    def ggml_backend_dev_get(self, i):
        return i + 1

    def ggml_backend_dev_name(self, d):
        return self._devs[d - 1][0].encode()

    def ggml_backend_dev_description(self, d):
        return self._devs[d - 1][1]

    def ggml_backend_dev_type(self, d):
        return self._devs[d - 1][2]

    def ggml_backend_dev_memory(self, d, libre, totale):
        libre._obj.value, totale._obj.value = self._devs[d - 1][3], self._devs[d - 1][4]

    def ggml_backend_dev_backend_reg(self, d):
        return d

    def ggml_backend_reg_name(self, r):
        return self._devs[r - 1][5]


class TestDetection(unittest.TestCase):

    def test_ici_sans_ggml(self):
        m = detecter(ICI, ggml=False)
        self.assertGreater(m.ram_totale, 1 * GIO)
        self.assertGreater(m.ram_libre, 0)
        self.assertEqual(m.processeur.type, "processeur")
        self.assertIn(m.disque.type, P.TYPES_DISQUE)
        self.assertIn(m.systeme, ("linux", "darwin", "windows"))
        self.assertTrue(m.decrire().startswith("Système"))

    def test_ggml_haut_niveau(self):
        m = detecter(ICI, ggml=FauxGgmlHaut)
        types = sorted(p.type for p in m.puces)
        self.assertEqual(types, ["carte", "carte", "integree", "processeur"])
        self.assertEqual({p.pilote for p in m.cartes}, {"cuda", "vulkan"})
        self.assertEqual(choisir_carte(m).pilote, "vulkan")
        rtx = next(p for p in m.cartes if p.pilote == "cuda")
        self.assertEqual(rtx.bande_passante, 272e9)                         # fiche de la RTX 4060

    def test_ggml_fonctions_c(self):
        m = detecter(ICI, ggml=FauxGgmlC())
        self.assertEqual([p.type for p in m.puces], ["processeur", "carte"])  # l'accélérateur BLAS est écarté
        rx = m.cartes[0]
        self.assertEqual((rx.nom, rx.pilote, rx.memoire_totale, rx.memoire_libre),
                         ("AMD Radeon RX 7800 XT", "vulkan", 16 * GIO, 15 * GIO))
        self.assertEqual(rx.bande_passante, 624e9)

    def test_ggml_absent_ou_casse(self):
        class Casse:
            @staticmethod
            def puces():
                raise OSError("libggml introuvable")
        m = detecter(ICI, ggml=Casse)
        self.assertEqual(m.processeur.type, "processeur")                   # le repli a pris le relais

    def test_nvidia_smi(self):
        texte = ("0, NVIDIA GeForce RTX 3060, 12288, 11800, 550.54.14, 4, 16, 00000000:01:00.0\n"
                 "1, NVIDIA GeForce GTX 1650, 4096, [N/A], 550.54.14, 3, 16, 00000000:02:00.0\n")
        a, b = P.lire_nvidia_smi(texte)
        self.assertEqual((a.memoire_totale, a.memoire_libre), (12288 << 20, 11800 << 20))
        self.assertEqual(a.bande_passante, 360e9)
        self.assertAlmostEqual(a.lien, 1.969e9 * 16 * 0.8)
        self.assertEqual(a.version_pilote, "550.54.14")
        self.assertLess(b.memoire_libre, b.memoire_totale)                  # mémoire libre inconnue : estimée

    def test_meminfo_et_vm_stat(self):
        self.assertEqual(P.lire_meminfo("MemTotal:  16000000 kB\nMemFree: 1000 kB\nMemAvailable: 12000000 kB\n"),
                         (16000000 * 1024, 1000 * 1024, 12000000 * 1024))
        self.assertEqual(P.lire_meminfo("MemTotal: 8000 kB\nMemFree: 1000 kB\nCached: 3000 kB\n"),
                         (8000 * 1024, 1000 * 1024, 4000 * 1024))               # noyau sans MemAvailable
        texte = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 100.\nPages active: 5.\n"
                 "Pages inactive: 200.\nPages speculative: 10.\nPages purgeable: 3.\n")
        self.assertEqual(P.lire_vm_stat(texte), (100 * 16384, 313 * 16384))

    def test_cartes_windows(self):
        adaptateurs = [
            {"nom": "NVIDIA GeForce RTX 4070", "memoire": 12 * GIO, "version": "32.0.15.6094"},
            {"nom": "Intel(R) UHD Graphics 770", "memoire32": 128 << 20},
            {"nom": "Microsoft Basic Display Adapter", "memoire": 0},
            {"nom": "AMD Radeon RX 6600", "memoire": list((8 * GIO).to_bytes(8, "little"))}]
        puces = P.cartes_windows(adaptateurs, 32 * GIO, 70e9)
        self.assertEqual([(p.type, p.nom) for p in puces],
                         [("carte", "NVIDIA GeForce RTX 4070"), ("integree", "Intel(R) UHD Graphics 770"),
                          ("carte", "AMD Radeon RX 6600")])
        self.assertEqual(puces[0].bande_passante, 504e9)
        self.assertEqual(puces[2].memoire_totale, 8 * GIO)
        self.assertEqual(puces[1].memoire_totale, 16 * GIO)                 # mémoire partagée : moitié de la RAM
        # Windows sans budget DXGI : 85 % de la carte au plus
        self.assertEqual(budget_carte(puces[0], "windows"), int(0.85 * 12 * GIO))

    def test_cartes_sysfs(self):
        with tempfile.TemporaryDirectory() as d:
            for nom, vendeur, vram, gtt in (("card0", "0x1002", 16 * GIO, 8 * GIO), ("card1", "0x1002", 512 << 20,
                                                                                      16 * GIO),
                                            ("card2", "0x10de", 0, 0), ("card0-HDMI-A-1", "0x1002", 0, 0)):
                dev = Path(d) / nom / "device"
                dev.mkdir(parents=True)
                (dev / "vendor").write_text(vendeur)
                if vram:
                    (dev / "mem_info_vram_total").write_text(str(vram))
                    (dev / "mem_info_vram_used").write_text(str(1 * GIO))
                    (dev / "mem_info_gtt_total").write_text(str(gtt))
            puces = P.cartes_sysfs(d, 32 * GIO, 70e9)
        self.assertEqual([p.type for p in puces], ["carte", "integree"])
        self.assertEqual((puces[0].memoire_totale, puces[0].memoire_libre), (16 * GIO, 15 * GIO))
        self.assertEqual(puces[1].memoire_totale, 16 * GIO)
        self.assertEqual(puces[1].bande_passante, 70e9)

    @unittest.skipIf(os.name == "nt", "faux /sys de Linux : « 259:2 » n'est pas un nom de fichier NTFS, et les liens "
                                      "symboliques demandent le mode développeur ou l'administrateur")
    def test_type_disque_linux(self):
        with tempfile.TemporaryDirectory() as d:
            racine = Path(d)
            def bloc(chemin, rotatif=None, partition=False):
                p = racine / "devices" / chemin
                p.mkdir(parents=True, exist_ok=True)
                if partition:
                    (p / "partition").write_text("1")
                if rotatif is not None:
                    (p / "queue").mkdir(exist_ok=True)
                    (p / "queue" / "rotational").write_text(rotatif)
                return p
            bloc("pci/nvme0n1", "0")
            nvme = bloc("pci/nvme0n1/nvme0n1p2", partition=True)
            bloc("pci/sda", "0")
            sata = bloc("pci/sda/sda1", partition=True)
            bloc("pci/sdb", "1")
            hdd = bloc("pci/sdb/sdb1", partition=True)
            dm = bloc("virtual/dm-0")
            (dm / "slaves").mkdir()
            os.symlink(nvme, dm / "slaves" / "nvme0n1p2")
            (racine / "dev" / "block").mkdir(parents=True)
            for num, cible in (("259:2", nvme), ("8:1", sata), ("8:17", hdd), ("253:0", dm)):
                os.symlink(cible, racine / "dev" / "block" / num)
            self.assertEqual(P.type_disque_linux((259, 2), racine), ("nvme", "nvme0n1"))
            self.assertEqual(P.type_disque_linux((8, 1), racine), ("sata", "sda"))
            self.assertEqual(P.type_disque_linux((8, 17), racine), ("hdd", "sdb"))
            self.assertEqual(P.type_disque_linux((253, 0), racine), ("nvme", "nvme0n1"))   # LVM sur NVMe
            self.assertEqual(P.type_disque_linux((0, 42), racine)[0], "inconnu")

    def test_type_disque_mac_et_windows(self):
        self.assertEqual(P.type_disque_mac({"SolidState": True, "BusProtocol": "Apple Fabric"}), "nvme")
        self.assertEqual(P.type_disque_mac({"SolidState": True, "BusProtocol": "SATA"}), "sata")
        self.assertEqual(P.type_disque_mac({"SolidState": False, "BusProtocol": "USB"}), "hdd")
        self.assertEqual(P.type_disque_mac({"SolidState": True, "BusProtocol": "USB"}), "inconnu")
        self.assertEqual(P.type_disque_windows({"bus": "NVMe", "media": "SSD"}), "nvme")
        self.assertEqual(P.type_disque_windows({"bus": 17, "media": 4}), "nvme")
        self.assertEqual(P.type_disque_windows({"bus": 11, "media": 4}), "sata")
        self.assertEqual(P.type_disque_windows({"bus": "SATA", "media": "HDD"}), "hdd")
        self.assertEqual(P.type_disque_windows({"bus": "USB", "media": "Unspecified"}), "inconnu")

    def test_bandes_passantes(self):
        self.assertEqual(P.bande_carte("NVIDIA GeForce RTX 4070 Ti SUPER", 16 * GIO), 672e9)
        self.assertEqual(P.bande_carte("NVIDIA GeForce RTX 4070", 12 * GIO), 504e9)
        self.assertEqual(P.bande_carte("Carte inconnue", 8 * GIO), 256e9)
        self.assertEqual(P.bande_apple("Apple M5"), 153e9)
        self.assertEqual(P.bande_apple("Apple M4 Pro"), 273e9)
        self.assertAlmostEqual(P.bande_windows([{"Speed": 3200}, {"Speed": 3200}]), 35.84e9)
        self.assertAlmostEqual(P.bande_windows([{"ConfiguredClockSpeed": 6400}]) * 2,
                               P.bande_windows([{"ConfiguredClockSpeed": 6400}] * 2))


# ---------------------------------------------------------------------------------------------------------------------
# Carte de F-ggml au chargement (lot P3) : carte.repartir et planifier_carte, sur un faux qwen35 (en-tête et tailles)

MIO = 1 << 20


class _T:
    """Faux tenseur GGUF : dims (ordre de ggml), nom_type, nb_octets."""

    def __init__(self, dims, octets, nom_type="Q4_K"):
        self.dims, self.nb_octets, self.nom_type = tuple(dims), int(octets), nom_type


def faux_qwen35(couches=8, mo_couche=1000, mo_mtp=1500, mo_sortie=3000, mtp=1):
    """Un qwen35 miniature en tailles : une couche d'attention toutes les 4 (attn_k, attn_v de 1 024 colonnes), les
    autres GDN (ssm_*) ; une couche MTP de mo_mtp Mio ; tête de sortie de mo_sortie Mio."""
    t = {"token_embd.weight": _T((5120, 1000), 200 * MIO), "output.weight": _T((5120, 1000), mo_sortie * MIO, "Q6_K"),
         "output_norm.weight": _T((5120,), 5120 * 4, "F32")}
    for l in range(couches + mtp):
        mo = mo_mtp if l >= couches else mo_couche
        if l >= couches or (l + 1) % 4 == 0:
            t[f"blk.{l}.attn_k.weight"] = _T((5120, 1024), 5 * MIO, "Q8_0")
            t[f"blk.{l}.attn_v.weight"] = _T((5120, 1024), 5 * MIO, "Q8_0")
        else:
            t[f"blk.{l}.ssm_out.weight"] = _T((6144, 5120), 10 * MIO)
        t[f"blk.{l}.ffn_up.weight"] = _T((5120, 17408), (mo - 10) * MIO)
    meta = {"general.architecture": "qwen35", "qwen35.block_count": couches + mtp,
            "qwen35.nextn_predict_layers": mtp}
    return t, meta


def octets_lus(t):
    return t.nb_octets


# Places (Mio) : tête de sortie 3 000 ; couches de 1 000, plus 16 de cache KV (attention : blk 3 et 7) ou 8 d'états
# (GDN) ; tête MTP 1 500, plus 16 de cache KV. Des tailles de 27B : un brouillon y vaut la peine, si la carte le calcule
B3_MTP = 3000 + 1500 + 16 + 3 * 1000 + 16 + 8 + 8 + 1   # tête MTP et blk 5 à 7 ; sans elle, blk 4 à 7
B5 = 3000 + 5 * 1000 + 16 + 8 + 8 + 8 + 16 + 1          # sans tête MTP : blk 3 à 7 ; avec elle : blk 5 à 7


class TestCarteGgml(unittest.TestCase):
    """carte.repartir (tête MTP, choix imposés) et planifier_carte (couches, tête de sortie, tête MTP)."""

    ENV = {}                                       # aucune variable LUMEN_GGML_* : les choix du code seuls

    def setUp(self):
        from lumen_moteur.calcul.ggml import carte as C
        self.C = C
        self.t, self.meta = faux_qwen35()
        self.lent = Puce("processeur", "cpu", 32 * GIO, 20 * GIO, 60e9, "cpu", mesuree=True,
                         lots=(1.0, 2.0, 3.0, 4.0, 5.0))
        self.rapide = replace(self.lent, lots=(1.0, 1.05, 1.1, 1.15, 1.2))

    def repartir(self, libre_mo, **kw):
        return self.C.repartir(self.t, self.meta, libre_mo * MIO, 16 * GIO, octets_lus, "carte", self.ENV,
                               marge=0, **kw)

    def test_repartir_sans_mtp_comme_avant(self):
        r = self.repartir(100_000)
        self.assertEqual((r.couches, r.sortie, r.mtp, r.octets_mtp), (tuple(range(8)), True, False, 0))
        self.assertFalse(any(n.startswith("blk.8.") for n in r.noms))
        self.assertEqual(self.C.couches_mtp(self.t, self.meta), [8])

    def test_repartir_avec_mtp(self):
        r = self.repartir(100_000, mtp=True)
        self.assertTrue(r.mtp)
        self.assertEqual(r.octets_mtp, sum(t.nb_octets for n, t in self.t.items() if n.startswith("blk.8.")))
        self.assertTrue({n for n in self.t if n.startswith("blk.8.")} <= r.noms)
        self.assertIn("tête MTP", r.explication())
        # place comptée : la tête MTP (et son cache KV de 16 Mio) passe avant les couches (états GDN : 8 Mio)
        juste = self.repartir(B3_MTP, mtp=True)
        self.assertTrue(juste.mtp)
        self.assertEqual(juste.couches, (5, 6, 7))
        sans = self.repartir(B3_MTP)
        self.assertEqual(len(sans.couches), 4)
        # pas de place pour elle : rien de pris, les couches comme sans elle
        self.assertFalse(self.repartir(3000 + 1000, mtp=True).mtp)
        # jamais sans la tête de sortie, qu'elle relit à chaque étape de brouillon
        self.assertFalse(self.repartir(100_000, mtp=True, sortie=False).mtp)

    def test_repartir_choix_du_planificateur_et_variables(self):
        self.assertEqual(len(self.repartir(100_000, couches_max=3).couches), 3)
        self.assertFalse(self.repartir(100_000, sortie=False).sortie)
        self.assertFalse(self.repartir(2_000, sortie=True).sortie)          # True : seulement si elle tient
        env = {"LUMEN_GGML_COUCHES_CARTE": "5", "LUMEN_GGML_SORTIE_CARTE": "1", "LUMEN_GGML_MARGE_CARTE": "2"}
        r = self.C.repartir(self.t, self.meta, 100_000 * MIO, 16 * GIO, octets_lus, "carte", env, couches_max=2,
                            sortie=False, marge=0)
        self.assertEqual((len(r.couches), r.sortie, r.marge, r.impose), (5, True, 2 * GIO, True))
        r = self.C.repartir(self.t, self.meta, 100_000 * MIO, 16 * GIO, octets_lus, "carte", {})
        self.assertEqual(r.marge, int(self.C.MARGE_DEFAUT * GIO))             # sans marge donnée : la mesurée

    def planifier(self, libre_mo, mtp="auto", processeur=None, **kw):
        with mock.patch.object(P, "MARGE_DXGI", 0):
            return P.planifier_carte(self.t, self.meta, libre_mo * MIO, 16 * GIO, octets_lus, nom_carte="RTX 5080",
                                     mtp=mtp, processeur=processeur or self.lent,
                                     environ={"LUMEN_GGML_MARGE_CARTE": "0"}, **{"verification": None, **kw})

    def test_plan_sans_mtp(self):
        c = self.planifier(B5, mtp="non")
        r = c.repartition
        self.assertEqual((len(r.couches), r.sortie, r.mtp, c.mtp), (5, True, False, "non"))
        self.assertEqual(c.plan.couches_carte, 5)
        self.assertEqual(c.plan.octets_carte, r.octets + r.reserve_kv)
        self.assertGreater(c.jetons_s, 0)
        self.assertIn("5 couches sur 8", c.plan.explication)
        d = c.plan.vers_dict()
        self.assertEqual((d["backend"], d["mtp"], d["repartition"]), ("ggml-cuda", "non", "couches"))

    def test_plan_auto_processeur_lent_garde_les_couches(self):
        # vérifier T jetons coûte T fois un jeton sur le processeur : la tête MTP ne paie pas, la place va aux couches
        c = self.planifier(B5)
        self.assertEqual((c.mtp, len(c.repartition.couches), c.repartition.mtp), ("non", 5, False))
        self.assertIn("prendrait la place", c.raison_mtp)
        self.assertTrue(any(x["mtp_carte"] for x in c.candidats))
        # sans mesure des petits lots : le cas prudent (T fois), dit dans la raison
        c = self.planifier(B5, processeur=replace(self.lent, lots=None))
        self.assertEqual(c.mtp, "non")
        self.assertIn("non mesurés", c.raison_mtp)
        # petits lots bon marché, mais vérification réelle mesurée bien plus chère (VERIFICATION) : pas de tête MTP
        c = self.planifier(B5, processeur=self.rapide, verification=P.VERIFICATION)
        self.assertEqual(c.mtp, "non")
        self.assertIn("1,80", c.raison_mtp)

    def test_plan_auto_petits_lots_bon_marche(self):
        c = self.planifier(B5, processeur=self.rapide)
        self.assertEqual((c.mtp, c.repartition.mtp, c.repartition.sortie), ("carte", True, True))
        self.assertLess(len(c.repartition.couches), 5)
        self.assertGreater(c.jetons_s_mtp, c.jetons_s)
        self.assertIn("Tête MTP sur la carte", c.plan.explication)

    def test_plan_tout_sur_la_carte(self):
        # 32 couches : une étape de brouillon (tête MTP et tête de sortie) pèse peu à côté d'un jeton, et la vérification
        # se fait toute sur la carte : la tête MTP y va
        self.t, self.meta = faux_qwen35(couches=32)
        c = self.planifier(100_000)
        self.assertEqual((len(c.repartition.couches), c.mtp, c.plan.repartition), (32, "carte", "carte"))
        self.assertGreater(c.jetons_s_mtp, P.GAIN_MTP * c.jetons_s)

    def test_plan_mtp_force_et_pas_de_place(self):
        c = self.planifier(3000 + 1000, mtp="oui")
        self.assertEqual((c.mtp, c.repartition.mtp), ("processeur", False))
        self.assertIn("gardée sur le processeur", c.raison_mtp)
        c = self.planifier(B5, mtp="oui")      # même processeur lent : forcée
        self.assertEqual((c.mtp, c.repartition.mtp), ("carte", True))
        c = self.planifier(3000 + 1000)                                   # auto : pas de place
        self.assertEqual(c.mtp, "non")
        self.assertIn("pas de place", c.raison_mtp)

    def test_budget_dxgi(self):
        large = self.planifier(100_000, mtp="non")
        borne = self.planifier(100_000, mtp="non", dxgi=(20_000 * MIO, 14_000 * MIO))      # budget − usage
        self.assertEqual(borne.libre_utile, 6_000 * MIO)
        self.assertLess(len(borne.repartition.couches), len(large.repartition.couches))
        self.assertEqual(self.planifier(100_000, mtp="non", dxgi=(0, 0)).libre_utile, 100_000 * MIO)   # inconnu
        v = P.budget_dxgi("carte qui n'existe pas")              # jamais d'exception ; None hors de Windows
        self.assertTrue(v is None or (len(v) == 2 and v[0] >= 0))

    def test_lots(self):
        self.assertEqual(P._lot(None, 1), 1.0)
        self.assertEqual(P._lot(None, 3), 3.0)
        self.assertEqual(P._lot((1.0, 1.5, 2.0), 2), 1.5)
        self.assertEqual(P._lot((1.0, 1.5, 2.0), 5), 3.0)                 # prolongé en ligne droite
        self.assertAlmostEqual(P.esperance_mtp(0.5, 2), 1.75)
        self.assertEqual(P._verification((1.0, 1.1), 2), P.VERIFICATION[1])        # plancher mesuré
        self.assertEqual(P._verification((1.0, 3.0), 2), 3.0)
        self.assertEqual(P._verification((1.0, 1.1), 2, None), 1.1)

    def test_banc_des_petits_lots(self):
        cpu = Puce("processeur", "cpu", 32 * GIO, 20 * GIO, 30e9, "cpu")
        m = Machine((cpu,), 32 * GIO, 20 * GIO)

        class Banc(FauxBanc):
            def mesurer(self, puce):
                self.appels.append(puce.pilote)
                return Mesure(puce.pilote, puce.nom, 50e9, lots=(1.0, 1.2, 1.4) if self.bandes else None)

        with tempfile.TemporaryDirectory() as d:
            chemin = Path(d) / "banc.json"
            lancer_banc(m, Banc({}), chemin)                              # mesure d'avant ce lot : sans lots
            banc = Banc({"cpu": 1})
            mesures = lancer_banc(m, banc, chemin)
            self.assertEqual((banc.appels, mesures[0].lots), ([], None))  # sans exigence : gardée telle quelle
            mesures = lancer_banc(m, banc, chemin, lots=True)
            self.assertEqual((banc.appels, mesures[0].lots), (["cpu"], (1.0, 1.2, 1.4)))
            mesures = lancer_banc(m, banc, chemin, lots=True)             # relue du JSON (liste → tuple)
            self.assertEqual((banc.appels, mesures[0].lots), (["cpu"], (1.0, 1.2, 1.4)))
            p = appliquer_banc(m, mesures).processeur
            self.assertEqual((p.lots, p.mesuree), ((1.0, 1.2, 1.4), True))


class TestLigneDeCommande(unittest.TestCase):

    def test_machine_seule(self):
        import contextlib
        import io
        sortie = io.StringIO()
        with contextlib.redirect_stdout(sortie):
            self.assertEqual(P._principal(["--sans-ggml"]), 0)
        self.assertIn("RAM", sortie.getvalue())


if __name__ == "__main__":
    unittest.main()
