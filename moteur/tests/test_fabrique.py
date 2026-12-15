# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Vérifie la fabrique de GGUF miniatures (tests/fabrique.py, lot S4) : l'écrivain GGUF, les poids aléatoires et une
miniature par architecture et par format, écrites dans un dossier temporaire. Si les vrais modèles sont sur cette
machine, vérifie aussi que les miniatures ont leurs clés, leurs types et leurs noms de tenseurs (en-têtes seulement,
jamais les poids). Sans MLX ni puce graphique.

Lancer : .venv/bin/python -m unittest tests.test_fabrique -v
"""
import contextlib
import io
import math
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fabrique as F  # noqa: E402
from lumen_moteur.catalogue import couches, diagnostic  # noqa: E402
from lumen_moteur.gabarit import Gabarit  # noqa: E402
from lumen_moteur.gguf import TYPES, ouvrir  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402

LIMITE = 50_000_000                                  # 50 Mo
FORMATS_QWEN35 = ("Q5_K", "Q4_K", "Q6_K", "IQ4_XS", "IQ4_NL", "Q8_0", "Q3_K", "IQ3_S")    # ceux du vrai 27B (§ 8)
# nom → (architecture, formats, tailles)
MINIATURES = {
    "llama": ("llama", "tous", {}),
    "qwen2": ("qwen2", "tous", {}),
    "qwen3": ("qwen3", "tous", {}),
    "qwen3moe": ("qwen3moe", "tous", {}),
    "qwen35": ("qwen35", "tous", {}),
    "qwen35-formats-reels": ("qwen35", FORMATS_QWEN35, {}),
    "gemma4": ("gemma4", "tous", {}),
    "gemma4-moe": ("gemma4", "tous", {"experts": 4}),
    "inkling2_loop": ("inkling2_loop", "tous", {}),
    "nomic-bert": ("nomic-bert", "tous", {}),
    "clip": ("clip", "tous", {}),
    "qwen4exp": ("qwen4exp", ("IQ1_M", "IQ2_XXS", "Q2_0", "IQ1_S"), {}),
    "qwen4exp-gdn": ("qwen4exp", "Q2_0", {"couches": 1, "intervalle": 4, "couches_ple": ()}),
    "qwen4exp-qsa-ple": ("qwen4exp", "Q2_0", {"couches": 1, "intervalle": 1, "couches_ple": (0,)}),
}

# Miniature → fichiers du vrai modèle dont elle reprend l'en-tête (relevé du § 8 ; qwen3 et qwen3moe : aucun)
VRAIS = F.VRAIS
# Jetons que le gabarit maison de chaque famille doit produire sur une conversation complète (outils, réflexion)
ATTENDUS_MAISON = {
    "llama": {"<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|python_tag|>",
              "<|eom_id|>"},
    "qwen2": {"<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"},
    "qwen35": {"<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
               "<think>", "</think>"},
    "gemma4": {"<bos>", "<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>", "<|tool>", "<tool|>",
               "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>"},
    "inkling2_loop": {"<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>",
                      "<|content_text|>", "<|content_thinking|>", "<|content_invoke_tool_json|>", "<|end_message|>"},
}
ATTENDUS_MAISON.update({"qwen3": ATTENDUS_MAISON["qwen35"], "qwen3moe": ATTENDUS_MAISON["qwen35"],
                        "qwen4exp": ATTENDUS_MAISON["qwen35"], "gemma4-moe": ATTENDUS_MAISON["gemma4"]})
CONVERSATION = [
    {"role": "system", "content": "Tu es Lumen."},
    {"role": "user", "content": "Quel temps fait-il à Paris ?"},
    {"role": "assistant", "content": "", "reasoning_content": "Il faut demander la météo.",
     "tool_calls": [{"type": "function", "function": {"name": "meteo", "arguments": {"ville": "Paris"}}}]},
    {"role": "tool", "content": "{\"temps\": \"soleil\"}"},
    {"role": "assistant", "content": "Il fait beau.", "reasoning_content": "La réponse est arrivée."},
    {"role": "user", "content": "Merci !"},
]
OUTILS = [{"type": "function", "function": {
    "name": "meteo", "description": "Météo d'une ville",
    "parameters": {"type": "object", "properties": {"ville": {"type": "string"}}}}}]


def _motif(nom: str) -> str:
    """blk.12.attn_q.weight → blk.N.attn_q.weight (v.blk.N… pour la vision)."""
    return re.sub(r"^((?:v\.)?blk)\.\d+\.", r"\1.N.", nom)


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _valeurs_finies(g, nom: str) -> bool:
    """Décode tout le tenseur, par paquets de lignes (~4 M de poids) pour ne pas créer d'énormes tableaux d'un coup ;
    vrai si toutes les valeurs sont finies. Ne garde aucune vue sur la projection (g.fermer() reste possible)."""
    t = g.tenseurs[nom]
    octets = g.octets(nom)
    lignes = t.nb_elements // t.dims[0]
    par_ligne = t.nb_octets // lignes
    pas = max(1, (1 << 22) // t.dims[0])
    finies = True
    for a in range(0, lignes, pas):
        morceau = octets[a * par_ligne : min(lignes, a + pas) * par_ligne]
        finies &= bool(np.isfinite(decoder(t.nom_type, morceau)).all())
        morceau.release()
    octets.release()
    return finies


class TestEcrivain(unittest.TestCase):
    def setUp(self):
        self.dossier = tempfile.TemporaryDirectory()
        self.d = Path(self.dossier.name)

    def tearDown(self):
        self.dossier.cleanup()

    def test_tous_les_types_de_valeurs(self):
        V = F.Valeur
        meta = {
            "general.architecture": V(F.CHAINE, "essai"),
            "u8": V(F.U8, 255), "i8": V(F.I8, -128), "u16": V(F.U16, 65535), "i16": V(F.I16, -32768),
            "u32": V(F.U32, 2**32 - 1), "i32": V(F.I32, -2**31), "f32": V(F.F32, 1 / 3), "vrai": V(F.BOOL, True),
            "faux": V(F.BOOL, False), "texte": V(F.CHAINE, "Été 2026 : « œuvre » — 日本語 😀"), "vide": V(F.CHAINE, ""),
            "u64": V(F.U64, 2**64 - 1), "i64": V(F.I64, -2**63), "f64": V(F.F64, math.pi),
            "t_u8": V(F.TABLEAU, [0, 1, 255], F.U8), "t_i16": V(F.TABLEAU, [-5, 7], F.I16),
            "t_i32": V(F.TABLEAU, [11, 11, 10, 0], F.I32), "t_f32": V(F.TABLEAU, [0.5, -1e-6], F.F32),
            "t_bool": V(F.TABLEAU, [True, False, True], F.BOOL), "t_u64": V(F.TABLEAU, [23703573157769], F.U64),
            "t_f64": V(F.TABLEAU, [2.5], F.F64), "t_chaines": V(F.TABLEAU, ["Ġ t", "", "▁é"], F.CHAINE),
            "t_vide": V(F.TABLEAU, [], F.I32),
        }
        rng = np.random.default_rng(7)
        tenseurs = [F.TenseurEcrit(f"t.{f}", (256, 3), f, F.poids_aleatoires(f, (256, 3), rng)) for f in F.FORMATS]
        tenseurs.append(F.TenseurEcrit("impair", (5,), "F32", np.arange(5, dtype="<f4").view(np.uint8)))
        chemin = F.ecrire(self.d / "types.gguf", meta, tenseurs)
        g = ouvrir(chemin)
        try:
            for cle, v in meta.items():
                attendu = v.valeur
                if v.type == F.F32:
                    attendu = _f32(attendu)
                elif v.type == F.TABLEAU and v.elements == F.F32:
                    attendu = [_f32(x) for x in attendu]
                self.assertEqual(g.meta[cle], attendu, cle)
            self.assertEqual(list(g.tenseurs), [t.nom for t in tenseurs])
            for t in tenseurs:
                lu = g.tenseurs[t.nom]
                self.assertEqual((lu.dims, lu.nom_type), (t.dims, t.format), t.nom)
                self.assertEqual(lu.offset % 32, 0, t.nom)
                self.assertEqual(bytes(g.octets(t.nom)), bytes(memoryview(t.octets).cast("B")), t.nom)
        finally:
            g.fermer()
        self.assertEqual(chemin.stat().st_size % 32, 0)
        e = F.entete(chemin)
        self.assertEqual(e.cles["t_chaines"], (F.TABLEAU, F.CHAINE))
        self.assertEqual(e.cles["u64"], (F.U64, None))
        self.assertEqual(e.tenseurs["t.Q4_K"], ((256, 3), "Q4_K"))

    def test_alignement_choisi(self):
        meta = {"general.architecture": F.Valeur(F.CHAINE, "essai"), "general.alignment": F.Valeur(F.U32, 64)}
        rng = np.random.default_rng(1)
        tenseurs = [F.TenseurEcrit(f"t{k}", (32, k + 1), "Q8_0", F.poids_aleatoires("Q8_0", (32, k + 1), rng))
                    for k in range(4)]
        chemin = F.ecrire(self.d / "a64.gguf", meta, tenseurs)
        g = ouvrir(chemin)
        try:
            self.assertTrue(all(t.offset % 64 == 0 for t in g.tenseurs.values()))
            self.assertEqual(bytes(g.octets("t3")), bytes(tenseurs[3].octets))
        finally:
            g.fermer()

    def test_refus(self):
        meta = {"general.architecture": F.Valeur(F.CHAINE, "essai")}
        with self.assertRaisesRegex(ValueError, "nombre entier de blocs"):
            F.ecrire(self.d / "x.gguf", meta, [F.TenseurEcrit("a", (100,), "Q4_K", bytes(144))])
        with self.assertRaisesRegex(ValueError, "octets donnés"):
            F.ecrire(self.d / "x.gguf", meta, [F.TenseurEcrit("a", (32,), "Q8_0", bytes(33))])
        with self.assertRaisesRegex(ValueError, "en double"):
            F.ecrire(self.d / "x.gguf", meta, [F.TenseurEcrit("a", (1,), "F32", bytes(4))] * 2)
        with self.assertRaisesRegex(ValueError, "formats"):
            F.planifier("llama", "Q9_9")
        with self.assertRaisesRegex(TypeError, "tailles inconnues"):
            F.planifier("llama", "Q8_0", pieces=3)


class TestPoids(unittest.TestCase):
    def test_chaque_format_fini_et_raisonnable(self):
        """Les octets aléatoires de chaque format se décodent en valeurs finies, sous 1,5 en valeur absolue."""
        rng = np.random.default_rng(3)
        self.assertEqual(len(F.FORMATS), 25)
        for f in F.FORMATS:
            w = decoder(f, F.poids_aleatoires(f, (512, 64), rng))
            self.assertEqual(w.size, 512 * 64, f)
            self.assertTrue(np.isfinite(w).all(), f)
            self.assertLess(float(np.abs(w).max()), 1.5, f)
            self.assertGreater(float(w.std()), 0.01, f)

    def test_echelles_fp16_finies(self):
        """Chaque échelle fp16 écrite (d, dmin, m, s ; d de IQ1_M reconstitué) est finie et non nulle."""
        rng = np.random.default_rng(4)
        for f, champs in F.ECHELLES.items():
            _, _, octets_bloc = TYPES[F.NUMEROS[f]]
            b = F.poids_aleatoires(f, (256, 16), rng).reshape(-1, octets_bloc)
            if f == "IQ1_M":
                sc = np.ascontiguousarray(b[:, 48:56]).view("<u2")
                bits = (sc[:, 0] >> 12) | ((sc[:, 1] >> 8) & 0xF0) | ((sc[:, 2] >> 4) & 0xF00) | (sc[:, 3] & 0xF000)
                echelles = [bits.astype("<u2").view("<f2")]
            else:
                echelles = [np.ascontiguousarray(b[:, o : o + 2]).view("<f2")[:, 0] for o, _ in champs]
            for e in echelles:
                self.assertTrue(np.isfinite(e).all() and (e != 0).all(), f)

    def test_deterministe(self):
        a = F.planifier("qwen2", "Q4_K")
        b = F.planifier("qwen2", "Q4_K")
        c = F.planifier("qwen2", "Q4_K", graine=1)
        self.assertEqual(bytes(a.tenseurs[1].octets), bytes(b.tenseurs[1].octets))
        self.assertNotEqual(bytes(a.tenseurs[1].octets), bytes(c.tenseurs[1].octets))


class TestMiniatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dossier = tempfile.TemporaryDirectory()
        cls.d = Path(cls.dossier.name)
        cls.plans, cls.chemins = {}, {}
        for nom, (arch, formats, tailles) in MINIATURES.items():
            cls.plans[nom] = F.planifier(arch, formats, **tailles)
            cls.chemins[nom] = F.ecrire(cls.d / f"{nom}.gguf", cls.plans[nom].meta, cls.plans[nom].tenseurs)
        # Une miniature par format, pour chaque format décodé (llama : toutes ses lignes font 256 ou 512 poids)
        cls.par_format = {f: F.fabriquer("llama", f, cls.d / "formats") for f in F.FORMATS}

    @classmethod
    def tearDownClass(cls):
        cls.dossier.cleanup()

    def _tous(self):
        return [*self.chemins.items(), *((f"llama-{f}", p) for f, p in self.par_format.items())]

    def test_moins_de_50_mo(self):
        for nom, chemin in self._tous():
            self.assertLess(chemin.stat().st_size, LIMITE, nom)

    def test_relue_par_gguf(self):
        for nom, chemin in self.chemins.items():
            plan = self.plans[nom]
            g = ouvrir(chemin)
            try:
                self.assertEqual(g.meta["general.architecture"], plan.architecture, nom)
                self.assertEqual(list(g.tenseurs), [t.nom for t in plan.tenseurs], nom)
                fin = 0
                for t in plan.tenseurs:
                    lu = g.tenseurs[t.nom]
                    self.assertEqual((lu.dims, lu.nom_type, lu.nb_octets), (t.dims, t.format, t.nb_octets), t.nom)
                    self.assertTrue(lu.offset % 32 == 0 and lu.offset >= fin, t.nom)
                    fin = lu.offset + lu.nb_octets
                self.assertLessEqual(fin, chemin.stat().st_size, nom)
            finally:
                g.fermer()

    def test_tous_les_tenseurs_se_decodent_en_valeurs_finies(self):
        for nom, chemin in self._tous():
            g = ouvrir(chemin)
            try:
                fautifs = [t for t in g.tenseurs if not _valeurs_finies(g, t)]
            finally:
                g.fermer()
            self.assertEqual(fautifs, [], nom)

    def test_aller_retour_au_octet_pres(self):
        """Écrire, relire (gguf.py pour les valeurs, entete pour les types), réécrire : mêmes octets."""
        for nom, chemin in self._tous():
            types = F.entete(chemin)
            g = ouvrir(chemin)
            copie = io.BytesIO()                                # en mémoire : rien de plus sur le disque
            try:
                meta = {cle: F.Valeur(type_v, g.meta[cle], elements) for cle, (type_v, elements) in types.cles.items()}
                tenseurs = [F.TenseurEcrit(t.nom, t.dims, t.nom_type, bytes(g.octets(t.nom)))
                            for t in g.tenseurs.values()]                # copies : la projection se ferme ensuite
                F.ecrire(copie, meta, tenseurs)
            finally:
                g.fermer()
            self.assertTrue(copie.getvalue() == chemin.read_bytes(), nom)

    def test_un_format_par_miniature(self):
        for f, chemin in self.par_format.items():
            g = ouvrir(chemin)
            try:
                matrices = {t.nom_type for t in g.tenseurs.values() if len(t.dims) > 1}
                self.assertEqual(matrices, {f}, f)
            finally:
                g.fermer()

    def test_formats_demandes(self):
        """Chaque matrice prend un format demandé, ou son repli quand ses lignes ne font pas des blocs entiers."""
        for nom, plan in self.plans.items():
            demandes = set(plan.formats)
            for t in plan.tenseurs:
                if t.nom not in plan.imposes and t.nom not in plan.replis:
                    self.assertIn(t.format, demandes, f"{nom} : {t.nom}")
            for t, f in plan.replis.items():
                bloc = TYPES[F.NUMEROS[f]][1]
                self.assertEqual(next(x for x in plan.tenseurs if x.nom == t).dims[0] % bloc, 0, t)
        self.assertEqual({t.format for t in self.plans["qwen35-formats-reels"].tenseurs} - {"F32"},
                         set(FORMATS_QWEN35))
        for nom in ("qwen35", "gemma4-moe", "inkling2_loop"):           # assez de matrices pour tous les formats
            self.assertEqual({t.format for t in self.plans[nom].tenseurs} | {"F32"}, set(F.FORMATS), nom)

    def test_vocabulaire_coherent(self):
        table, octets_gpt2 = F._ordre_octets()
        for nom, chemin in self.chemins.items():
            g = ouvrir(chemin)
            m, arch = g.meta, g.meta["general.architecture"]
            g.fermer()
            if arch == "clip":
                self.assertNotIn("tokenizer.ggml.tokens", m)
                continue
            jetons, types = m["tokenizer.ggml.tokens"], m["tokenizer.ggml.token_type"]
            self.assertEqual(len(jetons), len(types), nom)
            self.assertEqual(len(set(jetons)), len(jetons), f"{nom} : jetons en double")
            for cle, v in m.items():                            # chaque numéro de jeton désigne un jeton spécial
                if cle.endswith("_token_id"):
                    self.assertLess(v, len(jetons), cle)
                    self.assertIn(types[v], (F.CONTROLE, F.UTILISATEUR), f"{nom} : {cle} = {jetons[v]}")
            vocab = m.get(f"{arch}.vocab_size", len(jetons))
            self.assertEqual(g.tenseurs["token_embd.weight"].dims[1], vocab, nom)
            if "output.weight" in g.tenseurs:
                self.assertEqual(g.tenseurs["output.weight"].dims[1], vocab, nom)
            modele = m["tokenizer.ggml.model"]
            if modele == "gpt2":
                self.assertEqual(jetons[:256], octets_gpt2, nom)
            if modele in ("gpt2", "gemma4"):
                ensemble = set(jetons)
                self.assertGreater(len(m["tokenizer.ggml.merges"]), 100, nom)
                for fusion in m["tokenizer.ggml.merges"]:
                    a, b = fusion.split(" ", 1)
                    self.assertTrue({a, b, a + b} <= ensemble, f"{nom} : fusion {fusion!r}")
            if modele == "gemma4":
                self.assertEqual(jetons[:5], ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"])
                self.assertEqual([j for j, ty in zip(jetons, types) if ty == F.OCTET],
                                 [f"<0x{o:02X}>" for o in range(256)])
                self.assertEqual((jetons[105], jetons[106]), ("<|turn>", "<turn|>"))
            if modele == "bert":
                self.assertEqual([jetons[i] for i in (0, 100, 101, 102, 103)], ["[PAD]", "[UNK]", "[CLS]", "[SEP]",
                                                                                 "[MASK]"])
                self.assertNotIn("tokenizer.ggml.merges", m)
            if "tokenizer.ggml.scores" in m:
                self.assertEqual(len(m["tokenizer.ggml.scores"]), len(jetons), nom)

    def test_tokeniseur_du_moteur(self):
        """qwen35 et qwen4exp (pré-découpage « qwen35 », connu du moteur) : encoder puis décoder rend le texte."""
        for nom in ("qwen35", "qwen4exp"):
            g = ouvrir(self.chemins[nom])
            m = g.meta
            g.fermer()
            tok = Tokeniseur(m)
            for texte in (F.TEXTE, "<|im_start|>user\nBonjour, ça va ? 😀<|im_end|>\n"):
                ids = tok.encoder(texte)
                self.assertEqual(tok.decoder(ids), texte, nom)
            self.assertLess(len(tok.encoder(F.TEXTE)), len(F.TEXTE.encode()) // 2, f"{nom} : fusions inutilisées")
            self.assertEqual(tok.encoder("<|im_start|>"), [m["tokenizer.ggml.tokens"].index("<|im_start|>")])

    def test_gabarit_de_discussion(self):
        """Le gabarit de chaque miniature (celui du vrai modèle s'il est sur la machine, sinon le nôtre) se rend avec
        gabarit.py, et ses jetons spéciaux sont dans le vocabulaire."""
        motif = re.compile(r"<\|[^<>\s]+>|<[^<>\s|]+\|>")
        messages = [{"role": "system", "content": "Tu es Lumen."}, {"role": "user", "content": "Bonjour !"}]
        for nom, chemin in self.chemins.items():
            g = ouvrir(chemin)
            m = g.meta
            g.fermer()
            if m["general.architecture"] in ("clip", "nomic-bert"):            # pas de gabarit dans le vrai modèle
                self.assertNotIn("tokenizer.chat_template", m)
                continue
            with self.subTest(nom):
                # inkling2_loop : balise {% generation %} des gabarits Hugging Face, ignorée par gabarit.py (lot T2)
                texte = Gabarit(m).rendre(messages)
                self.assertIn("Bonjour !", texte)
                speciaux = set(motif.findall(texte))
                self.assertTrue(speciaux, f"aucun jeton spécial dans {texte!r}")
                self.assertLessEqual(speciaux, set(m["tokenizer.ggml.tokens"]))

    def test_gabarits_maison(self):
        """Nos gabarits minimaux, sur une conversation complète (système, outils, réflexion, appel d'outil, réponse
        d'outil) : chaque famille produit ses jetons de rôle, de fin, de réflexion et d'outils, tous dans le
        vocabulaire ; pour qwen35, le tokeniseur du moteur les reconnaît et le texte revient intact."""
        for nom, (arch, formats, tailles) in MINIATURES.items():
            if arch in ("clip", "nomic-bert"):
                continue
            with self.subTest(nom):
                plan = F.planifier(arch, formats, gabarit="maison", **tailles)
                m = {cle: v.valeur for cle, v in plan.meta.items()}
                self.assertEqual(plan.source_gabarit, "maison")
                self.assertIn(m["tokenizer.chat_template"], F.GABARITS_MAISON.values())
                texte = Gabarit(m).rendre(CONVERSATION, outils=OUTILS, reflexion=True)
                for morceau in ("Tu es Lumen.", "Paris", "meteo", "soleil", "Il fait beau.", "Merci !"):
                    self.assertIn(morceau, texte)
                famille = "gemma4-moe" if nom == "gemma4-moe" else arch
                presents = {j for j in ATTENDUS_MAISON[famille] if j in texte}
                self.assertEqual(presents, ATTENDUS_MAISON[famille], texte)
                self.assertLessEqual(ATTENDUS_MAISON[famille], set(m["tokenizer.ggml.tokens"]))
                sans = Gabarit(m).rendre(CONVERSATION[:2], reflexion=False)
                self.assertNotIn("meteo", sans)
                if arch == "qwen35":
                    self.assertTrue(sans.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), sans)
                    tok = Tokeniseur(m)
                    self.assertEqual(tok.decoder(tok.encoder(texte)), texte)
                    self.assertIn(m["tokenizer.ggml.tokens"].index("<tool_call>"), tok.encoder(texte))

    def test_choix_du_gabarit(self):
        """Sans vrai modèle (qwen3) ou avec gabarit="maison" : le nôtre ; avec le vrai modèle présent : le sien, relu
        dans son en-tête (comparé au vrai dans TestCommeLesVrais)."""
        self.assertEqual(F.planifier("qwen3", "Q8_0").source_gabarit, "maison")
        self.assertIsNone(F.planifier("clip", "Q8_0").source_gabarit)
        for nom in ("llama", "qwen35", "inkling2_loop"):
            plan = self.plans[nom]
            fichiers = VRAIS.get(nom, [])
            present = bool(fichiers) and all(f.exists() for f in fichiers)
            self.assertEqual(plan.source_gabarit, str(fichiers[0]) if present else "maison", nom)
        with self.assertRaisesRegex(ValueError, "maison"):
            F.planifier("llama", "Q8_0", gabarit="officiel")

    def test_qwen35_avec_mtp(self):
        g = ouvrir(self.chemins["qwen35"])
        try:
            m, t = g.meta, g.tenseurs
            self.assertEqual((m["qwen35.block_count"], m["qwen35.nextn_predict_layers"], couches(m)), (5, 1, 4))
            for l in (0, 1, 2):
                self.assertIn(f"blk.{l}.ssm_out.weight", t)
                self.assertNotIn(f"blk.{l}.attn_q.weight", t)
            for l in (3, 4):
                self.assertEqual(t[f"blk.{l}.attn_q.weight"].dims, (256, 2 * 4 * 64))   # requête et porte
            self.assertIn("blk.4.nextn.eh_proj.weight", t)
            self.assertNotIn("blk.3.nextn.eh_proj.weight", t)
        finally:
            g.fermer()

    def test_gemma4_dense_et_moe(self):
        for nom, moe in (("gemma4", False), ("gemma4-moe", True)):
            g = ouvrir(self.chemins[nom])
            try:
                m, t = g.meta, g.tenseurs
                self.assertEqual(len(m["gemma4.attention.head_count_kv"]), m["gemma4.block_count"])
                self.assertEqual(m["gemma4.attention.sliding_window_pattern"], [True] * 5 + [False])
                self.assertNotIn("blk.5.attn_v.weight", t)                    # couche globale : V = K
                self.assertEqual(t["blk.5.attn_q.weight"].dims, (256, 2 * 256))
                self.assertEqual(t["blk.0.attn_q.weight"].dims, (256, 2 * 128))
                self.assertEqual("blk.0.ffn_gate_up_exps.weight" in t, moe, nom)
                self.assertEqual("gemma4.expert_count" in m, moe, nom)
                self.assertNotIn("output.weight", t)
            finally:
                g.fermer()

    def test_inkling2_boucle(self):
        g = ouvrir(self.chemins["inkling2_loop"])
        try:
            m, t = g.meta, g.tenseurs
            debut, fin = m["inkling2_loop.loop.start"], m["inkling2_loop.loop.end"]
            boucles = sorted({int(n.split(".")[1]) for n in t if ".loop_" in n})
            self.assertEqual(boucles, list(range(debut, fin)))
            self.assertGreaterEqual(m["inkling2_loop.vocab_size"], m["inkling2_loop.vocab_size_unpadded"])
            self.assertEqual(m["inkling2_loop.vocab_size_unpadded"], len(m["tokenizer.ggml.tokens"]))
            self.assertEqual(t["blk.2.attn_res_query.weight"].dims, (256, 3))
            self.assertNotIn("blk.2.attn_norm.weight", t)
            self.assertIn("blk.2.attn_k_conv_proj.weight", t)
        finally:
            g.fermer()

    def test_nomic_bert_accepte_par_le_diagnostic(self):
        g = ouvrir(self.chemins["nomic-bert"])
        try:
            self.assertIsNone(diagnostic(g))
        finally:
            g.fermer()

    def test_qwen4exp_accepte_par_le_diagnostic(self):
        for nom in ("qwen4exp", "qwen4exp-gdn", "qwen4exp-qsa-ple"):
            g = ouvrir(self.chemins[nom])
            try:
                self.assertIsNone(diagnostic(g), nom)
                self.assertEqual(couches(g.meta), g.meta["qwen4exp.block_count"], nom)
            finally:
                g.fermer()
        g = ouvrir(self.chemins["qwen4exp"])
        try:
            self.assertIn("blk.0.attn_qkv.weight", g.tenseurs)                  # GDN
            self.assertIn("blk.1.indexer.q_proj.weight", g.tenseurs)            # attention complète (QSA)
            self.assertIn("blk.1.ple_key.weight", g.tenseurs)                   # PLE, comme blk.1 du vrai modèle
            self.assertIn("per_layer_token_embd.weight", g.tenseurs)
        finally:
            g.fermer()

    def test_qwen4exp_ce_que_le_diagnostic_refuse(self):
        def raison(plan, sans=(), format_force=None):
            tenseurs = [t for t in plan.tenseurs if t.nom not in sans]
            if format_force:
                t = tenseurs[0]
                tenseurs[0] = F.TenseurEcrit(t.nom, t.dims, format_force, bytes(F.taille_octets(format_force, t.dims)))
            chemin = F.ecrire(self.d / "refus.gguf", plan.meta, tenseurs)
            g = ouvrir(chemin)
            try:
                return diagnostic(g)
            finally:
                g.fermer()

        # Décembre 2026 : largeur, têtes, experts et rang sont lus dans l'en-tête (Qwen4-35B-A3B : 2048) ; les dimensions
        # par tête restent figées (catalogue.DIMENSIONS)
        petit = F.planifier("qwen4exp", "Q8_0", couches=1, intervalle=4, couches_ple=(), plongement=256)
        self.assertIsNone(raison(petit))
        tete = F.planifier("qwen4exp", "Q8_0", couches=1, intervalle=4, couches_ple=(), dim_tete=128)
        self.assertEqual(raison(tete), "dimension attention.key_length = 128 non prise en charge (le moteur attend 256)")
        plan = self.plans["qwen4exp-gdn"]
        self.assertEqual(raison(plan, sans={"blk.0.ssm_out.weight"}), "tenseurs manquants : blk.0.ssm_out")
        self.assertRegex(raison(plan, format_force="TQ2_0"), r"^format de poids TQ2_0 non pris en charge")

    def test_autres_architectures_refusees_proprement(self):
        """Chaque miniature est soit acceptée par le diagnostic (architecture déjà proposée sur cette machine), soit
        refusée par un message qui nomme son architecture, sans planter. La liste des architectures acceptées grandit
        au fil des lots : ce test ne la fige pas."""
        for nom, chemin in self.chemins.items():
            if nom.startswith("qwen4exp") or nom == "nomic-bert":
                continue
            g = ouvrir(chemin)
            try:
                raison = diagnostic(g)
                if raison is not None:
                    self.assertIn(f"« {g.meta['general.architecture']} »", raison, nom)
                    self.assertIn("non prise en charge", raison, nom)
            finally:
                g.fermer()

    def test_ligne_de_commande(self):
        sortie = io.StringIO()
        with contextlib.redirect_stdout(sortie):
            self.assertEqual(F._principal(["qwen3moe", "Q4_K,Q6_K", str(self.d / "cli"), "couches=1"]), 0)
        self.assertIn("Mo)", sortie.getvalue())
        (chemin,) = (self.d / "cli").glob("qwen3moe-q4_k-q6_k-*.gguf")
        g = ouvrir(chemin)
        try:
            self.assertEqual(g.meta["qwen3moe.block_count"], 1)
        finally:
            g.fermer()


@unittest.skipUnless(any(f[0].exists() for f in VRAIS.values()), "aucun vrai modèle sur cette machine")
class TestCommeLesVrais(unittest.TestCase):
    """Mêmes clés, mêmes types et mêmes noms de tenseurs que le vrai modèle (en-têtes seulement)."""

    @classmethod
    def setUpClass(cls):
        cls.dossier = tempfile.TemporaryDirectory()
        cls.d = Path(cls.dossier.name)

    @classmethod
    def tearDownClass(cls):
        cls.dossier.cleanup()

    def test_memes_cles_types_et_tenseurs(self):
        compares = 0
        for nom, fichiers in VRAIS.items():
            if not all(f.exists() for f in fichiers):
                continue
            with self.subTest(nom):
                arch, formats, tailles = MINIATURES[nom]
                plan = F.planifier(arch, formats, **tailles)
                mini = F.entete(F.ecrire(self.d / f"{nom}.gguf", plan.meta, plan.tenseurs))
                vrai = F.Entete({}, {})
                for f in fichiers:
                    e = F.entete(f)
                    vrai.cles.update({k: v for k, v in e.cles.items() if k not in vrai.cles})
                    vrai.tenseurs.update(e.tenseurs)
                prefixes = (f"{arch}.", "tokenizer.")
                cles_v = {k: v for k, v in vrai.cles.items() if k.startswith(prefixes)}
                cles_m = {k: v for k, v in mini.cles.items() if k.startswith(prefixes)}
                self.assertEqual(sorted(cles_m), sorted(cles_v))
                for k, v in cles_m.items():
                    self.assertEqual(v, cles_v[k], k)
                for k, v in mini.cles.items():
                    if k.startswith("general."):
                        self.assertEqual(v, vrai.cles.get(k), k)
                motifs_v, motifs_m = {}, {}
                for noms, motifs in ((vrai.tenseurs, motifs_v), (mini.tenseurs, motifs_m)):
                    for n, (dims, fmt) in noms.items():
                        motifs.setdefault(_motif(n), set()).add((len(dims), fmt))
                self.assertEqual(sorted(motifs_m), sorted(motifs_v))
                for n, rangs_formats in motifs_m.items():
                    self.assertEqual({r for r, _ in rangs_formats}, {r for r, _ in motifs_v[n]}, n)
                for n in plan.imposes:                                  # normes, biais… : format du vrai modèle
                    self.assertEqual({f for _, f in motifs_m[_motif(n)]}, {f for _, f in motifs_v[_motif(n)]}, n)
                g = ouvrir(fichiers[0], leger=True)                     # en-tête seul, tokeniseur sauté
                g.fermer()
                self.assertEqual(plan.meta.get("tokenizer.chat_template", F.Valeur(F.CHAINE, None)).valeur,
                                 g.meta.get("tokenizer.chat_template"), "gabarit de discussion")
                compares += 1
        self.assertGreater(compares, 0)


class TestSansMlx(unittest.TestCase):
    def test_ni_mlx_ni_puce(self):
        """La fabrique et ce qu'elle utilise du moteur (lecture, décodage, diagnostic, tokeniseur, gabarit) tournent
        sans importer MLX. Dans un processus à part : d'autres tests du moteur importent MLX dans le même processus."""
        code = (
            "import sys, tempfile\n"
            "sys.path.insert(0, 'tests')\n"
            "import fabrique as F\n"
            "from lumen_moteur.catalogue import diagnostic\n"
            "from lumen_moteur.gabarit import Gabarit\n"
            "from lumen_moteur.gguf import ouvrir\n"
            "from lumen_moteur.quants import decoder\n"
            "from lumen_moteur.tokeniseur import Tokeniseur\n"
            "with tempfile.TemporaryDirectory() as d:\n"
            "    for arch in F.ARCHITECTURES:\n"
            "        reglages = {'couches': 1, 'intervalle': 4, 'couches_ple': ()} if arch == 'qwen4exp' else {}\n"
            "        formats = 'Q2_0' if arch == 'qwen4exp' else 'tous'\n"
            "        g = ouvrir(F.fabriquer(arch, formats, d, gabarit='maison', **reglages))\n"
            "        for nom, t in g.tenseurs.items():\n"
            "            if t.nom_type != 'I64':\n"
            "                decoder(t.nom_type, bytes(g.octets(nom)))\n"
            "        diagnostic(g)\n"
            "        if 'tokenizer.chat_template' in g.meta:\n"
            "            Gabarit(g.meta)\n"
            "        if g.meta.get('tokenizer.ggml.pre') == 'qwen35':\n"
            "            Tokeniseur(g.meta).encoder(F.TEXTE)\n"
            "        g.fermer()\n"
            "print(sorted(m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')))\n")
        moteur = Path(__file__).resolve().parent.parent
        sortie = subprocess.run([sys.executable, "-c", code], cwd=moteur, capture_output=True, text=True, timeout=300)
        self.assertEqual(sortie.returncode, 0, sortie.stderr)
        self.assertEqual(sortie.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
