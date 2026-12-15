# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lot A7 (docs/multiplateforme.md § 8) : analyseurs de sortie de gpt-oss (harmony), mistral, deepseek et phi, et les
adaptations de gabarit.py pour leurs gabarits officiels. Sans aucun vrai modèle : vocabulaires de la fabrique
(tests/fabrique.py, vocab_gpt2 et vocab_gemma3) avec les jetons spéciaux de chaque famille, sorties brutes écrites à la
main au format officiel, rejouées JETON PAR JETON.

  1. registre : chaque famille reconnue d'après l'en-tête, sans changer celle des modèles déjà servis ;
  2. harmony : réflexion (analysis), réponse (final), préambule (commentary), appels (destinataire dans le canal ou
     dans le rôle, <|constrain|>), appel coupé, plusieurs appels, arrêts (<|end|> n'en est pas un), niveaux ;
  3. mistral : [TOOL_CALLS]nom[ARGS]{…} (v11+), [CALL_ID], [TOOL_CALLS][{…}] (v7), [THINK], <think> écrit en texte ;
  4. deepseek : appels V3 / R1 (bloc ```json), V3.1 (JSON nu), réflexion ouverte par le prompt ;
  5. phi : <|tool_call|>…<|/tool_call|>, functools[…], Phi-3 sur SentencePiece ;
  6. gabarit.py : arguments collés à du texte, contenu None, thinking, outils dans le message système ;
  7. le serveur de bout en bout (completer), arrêt compris.

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_outils_a7 -v
"""
import json
import sys
import unittest
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI.parent))

import fabrique as F  # noqa: E402
from lumen_moteur import outils_appel  # noqa: E402
from lumen_moteur.gabarit import Gabarit, adapter_messages  # noqa: E402
from lumen_moteur.outils_appel.deepseek import lire_appel_deepseek, lire_appel_dsml  # noqa: E402
from lumen_moteur.outils_appel.harmony import lire_entete  # noqa: E402
from lumen_moteur.serveur import Serveur  # noqa: E402
from lumen_moteur.tokeniseur import CONTROLE, UTILISATEUR, Tokeniseur  # noqa: E402

OUTILS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
    for n, d in (("list_dir", "Liste un dossier"), ("read_file", "Lit un fichier"))]

HARMONY = ["<|startoftext|>", "<|endoftext|>", "<|return|>", "<|constrain|>", "<|channel|>", "<|start|>", "<|end|>",
           "<|message|>", "<|call|>"]
MISTRAL = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
           "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_CONTENT]", "[ARGS]",
           "[CALL_ID]", "[THINK]", "[/THINK]"]
MISTRAL_V7 = MISTRAL[:13]                      # Small 3.1, Mistral 7B v0.3 : ni [ARGS], ni [CALL_ID], ni [THINK]
DEEPSEEK = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<｜tool▁calls▁begin｜>",
            "<｜tool▁calls▁end｜>", "<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>", "<｜tool▁sep｜>",
            "<｜tool▁outputs▁begin｜>", "<｜tool▁outputs▁end｜>", "<｜tool▁output▁begin｜>", "<｜tool▁output▁end｜>"]
PENSEE = ["<think>", "</think>"]
PHI4_MINI = ["<|endoftext|>", "<|assistant|>", "<|system|>", "<|end|>", "<|user|>", "<|tool|>", "<|/tool|>",
             "<|tool_call|>", "<|/tool_call|>", "<|tool_response|>", "<|tag|>"]


def modele(pre: str, speciaux: list[str], **cles) -> tuple[dict, object]:
    """(en-tête, tokeniseur) d'un vocabulaire BPE par octets de la fabrique avec ces jetons spéciaux (contrôle)."""
    v = F.vocab_gpt2([(s, CONTROLE) for s in speciaux], nb_fusions=300)
    meta = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre, "tokenizer.ggml.tokens": v.jetons,
            "tokenizer.ggml.token_type": v.types, "tokenizer.ggml.merges": v.fusions}
    meta.update(cles)
    return meta, Tokeniseur(meta)


def rejouer(analyseur, prompt: str, outils, ids: list[int]) -> list[tuple[int, str, object]]:
    """Jetons un par un → [(rang du jeton, genre, valeur)] ; rang len(ids) pour ce que rend finir()."""
    d = analyseur.decoupeur(prompt, outils)
    evenements = []
    for n, i in enumerate(ids):
        evenements += [(n, genre, valeur) for genre, valeur in d.ajouter(i)]
    return evenements + [(len(ids), genre, valeur) for genre, valeur in d.finir()]


def resume(evenements) -> tuple[str, str, list]:
    texte = "".join(v for _, g, v in evenements if g == "texte")
    reflexion = "".join(v for _, g, v in evenements if g == "reflexion")
    return texte, reflexion, [(v["name"], v["arguments"]) for _, g, v in evenements if g == "outil"]


class Famille(unittest.TestCase):
    """Aides communes : découper une sortie brute, et vérifier qu'aucun appel ne sort avant le jeton qui le referme."""

    meta: dict
    tok: object

    def decouper(self, sortie: str, prompt: str = "", outils=OUTILS, meta=None, tok=None):
        meta, tok = meta or self.meta, tok or self.tok
        ids = tok.encoder(sortie)
        evenements = rejouer(outils_appel.analyseur(meta, tok), prompt, outils, ids)
        return resume(evenements), evenements, ids

    def appels_au_bon_jeton(self, evenements, ids, tok, fermeture: str):
        """Chaque appel sort au jeton qui écrit `fermeture` (ou à la fin), et aucun texte ne montre un bout d'appel."""
        for n, genre, valeur in evenements:
            if genre == "outil" and n < len(ids):
                self.assertIn(fermeture, tok.decoder([ids[n]]), (n, tok.decoder([ids[n]])))
            if genre in ("texte", "reflexion"):
                self.assertNotIn('"path"', valeur)


# ---------- 1. registre

class TestRegistre(unittest.TestCase):
    def test_familles_a7(self):
        for meta, famille in [
            ({"general.architecture": "gpt-oss"}, "gpt-oss"),
            ({"general.architecture": "gptoss"}, "gpt-oss"),                         # GGUF converti par Ollama
            ({"tokenizer.ggml.tokens": ["<|start|>", "<|channel|>", "<|message|>", "<|im_start|>"]}, "gpt-oss"),
            ({"general.architecture": "mistral3"}, "mistral"),
            ({"general.architecture": "llama", "tokenizer.ggml.tokens": ["[INST]", "[TOOL_CALLS]"]}, "mistral"),
            ({"general.architecture": "llama", "tokenizer.chat_template": "{{ '[INST] ' + m }}"}, "mistral"),
            ({"general.architecture": "deepseek2"}, "deepseek"),
            # distillations de R1 : leur vocabulaire garde <|im_start|> (Qwen) ou les en-têtes de Llama 3
            ({"general.architecture": "qwen2", "tokenizer.ggml.tokens": ["<|im_start|>", "<｜User｜>", "<｜Assistant｜>"]},
             "deepseek"),
            ({"tokenizer.ggml.tokens": ["<|start_header_id|>", "<|eot_id|>", "<｜User｜>", "<｜Assistant｜>"]}, "deepseek"),
            ({"general.architecture": "phi3", "tokenizer.ggml.tokens": ["<|user|>", "<|assistant|>", "<|end|>"]},
             "phi"),
            # Phi-4 14B : architecture phi3 mais gabarit ChatML → qwen2
            ({"general.architecture": "phi3", "tokenizer.ggml.tokens": ["<|im_start|>", "<|im_sep|>", "<|im_end|>"]},
             "qwen2"),
        ]:
            with self.subTest(meta):
                self.assertEqual(outils_appel.famille(meta), famille)

    def test_familles_existantes_inchangees(self):
        for meta, famille in [
            ({"tokenizer.ggml.tokens": ["<|im_start|>", "<|im_end|>"]}, "qwen2"),
            ({"tokenizer.ggml.tokens": ["<|start_header_id|>", "<|eot_id|>"]}, "llama3"),
            ({"general.architecture": "gemma4"}, "gemma4"),
            ({"general.architecture": "inkling2_loop"}, "inkling2"),
            ({"tokenizer.chat_template": "<function=x>", "tokenizer.ggml.tokens": ["<|im_start|>"]}, "qwen35"),
            ({}, "qwen35"),
        ]:
            with self.subTest(famille):
                self.assertEqual(outils_appel.famille(meta), famille)
        self.assertEqual(outils_appel.REGISTRE[-1][0], "qwen2")                  # tests/test_outils.py : inscrire()

    def test_miniatures_de_la_fabrique(self):
        for arch, famille in [("llama", "llama3"), ("qwen2", "qwen2"), ("qwen35", "qwen35"), ("gemma4", "gemma4"),
                              ("inkling2_loop", "inkling2")]:
            with self.subTest(arch):
                plan = F.planifier(arch, "Q8_0", gabarit="maison")
                self.assertEqual(outils_appel.famille({c: v.valeur for c, v in plan.meta.items()}), famille)


# ---------- 2. gpt-oss (harmony)

GABARIT_HARMONY = ("{%- if reasoning_effort is defined %}<|start|>system<|message|>Reasoning: {{ reasoning_effort }}"
                   "<|end|>{%- endif %}{%- for m in messages -%}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>"
                   "{%- endfor -%}{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}")
PROMPT_HARMONY = "<|start|>user<|message|>Liste ~<|end|><|start|>assistant"


class TestHarmony(Famille):
    @classmethod
    def setUpClass(cls):
        v = F.vocab_gpt2([(s, CONTROLE) for s in HARMONY], nb_fusions=300)
        cls.meta, cls.tok = modele("gpt-4o", HARMONY, **{
            "general.architecture": "gpt-oss", "tokenizer.chat_template": GABARIT_HARMONY,
            "tokenizer.ggml.eos_token_id": v.id("<|return|>"), "tokenizer.ggml.eot_token_id": v.id("<|end|>")})
        cls.analyseur = outils_appel.analyseur(cls.meta, cls.tok)

    def test_famille_et_arrets(self):
        a, ids = self.analyseur, self.tok.ids
        self.assertEqual(a.famille, "gpt-oss")
        self.assertEqual(a.debut_reponse, ids["<|start|>"])
        self.assertLessEqual({ids["<|return|>"], ids["<|call|>"], ids["<|endoftext|>"]}, a.arrets)
        self.assertNotIn(ids["<|end|>"], a.arrets)            # même donné en fin de tour par l'en-tête

    def test_reflexion_puis_reponse(self):
        sortie = ("<|channel|>analysis<|message|>L'utilisateur salue. Je réponds en français.<|end|>"
                  "<|start|>assistant<|channel|>final<|message|>Bonjour ! Ça va très bien.")
        (texte, reflexion, appels), ev, _ = self.decouper(sortie, PROMPT_HARMONY)
        self.assertEqual((texte, reflexion, appels),
                         ("Bonjour ! Ça va très bien.", "L'utilisateur salue. Je réponds en français.", []))
        self.assertEqual([g for _, g, _ in ev][0], "reflexion")          # la réflexion sort au fil des jetons
        self.assertGreater(sum(g == "texte" for _, g, _ in ev), 2)

    def test_appel_destinataire_dans_le_canal(self):
        sortie = ("<|channel|>analysis<|message|>Il faut lister le dossier.<|end|><|start|>assistant<|channel|>"
                  'commentary to=functions.list_dir <|constrain|>json<|message|>{"path": "~/Bureau"}')
        (texte, reflexion, appels), ev, ids = self.decouper(sortie, PROMPT_HARMONY)
        self.assertEqual((texte, reflexion), ("", "Il faut lister le dossier."))
        self.assertEqual(appels, [("list_dir", {"path": "~/Bureau"})])
        # <|call|> arrête la génération : le serveur ne le passe pas, l'appel sort à la fin, rien avant
        self.assertEqual([(n, g) for n, g, _ in ev if g == "outil"], [(len(ids), "outil")])

    def test_appel_destinataire_dans_le_role(self):
        sortie = ('<|channel|>analysis<|message|>Je lis.<|end|><|start|>assistant to=functions.read_file<|channel|>'
                  'commentary json<|message|>{"path": "a.txt"}<|call|>')
        (_, _, appels), ev, ids = self.decouper(sortie, PROMPT_HARMONY)
        self.assertEqual(appels, [("read_file", {"path": "a.txt"})])
        self.appels_au_bon_jeton(ev, ids, self.tok, "<|call|>")
        self.assertEqual(lire_entete("assistant to=functions.f<|channel|>commentary json"),
                         {"role": "assistant", "canal": "commentary", "destinataire": "functions.f"})

    def test_plusieurs_appels_et_preambule(self):
        sortie = ("<|channel|>commentary<|message|>Je regarde tes fichiers.<|end|>"
                  '<|start|>assistant<|channel|>commentary to=functions.list_dir <|constrain|>json<|message|>'
                  '{"path": "~"}<|call|><|start|>assistant<|channel|>commentary to=functions.read_file '
                  '<|constrain|>json<|message|>{"path": "~/a.txt"}<|call|>')
        (texte, _, appels), ev, ids = self.decouper(sortie, PROMPT_HARMONY)
        self.assertEqual(texte, "Je regarde tes fichiers.")                      # commentary sans destinataire
        self.assertEqual(appels, [("list_dir", {"path": "~"}), ("read_file", {"path": "~/a.txt"})])
        self.appels_au_bon_jeton(ev, ids, self.tok, "<|call|>")

    def test_appel_coupe(self):
        """Génération coupée au milieu du JSON (max_tokens) : rien avant la fin ; illisible, il est rendu en texte."""
        sortie = '<|channel|>commentary to=functions.list_dir <|constrain|>json<|message|>{"path": "~/Bur'
        (texte, reflexion, appels), ev, ids = self.decouper(sortie, PROMPT_HARMONY)
        self.assertEqual((texte, reflexion, appels), ('{"path": "~/Bur', "", []))
        self.assertTrue(all(n == len(ids) for n, _, _ in ev))
        # coupé dans l'en-tête : rien du tout
        self.assertEqual(self.decouper("<|channel|>commentary to=functions.li", PROMPT_HARMONY)[0], ("", "", []))
        # arguments vides : un appel sans argument
        sortie = "<|channel|>commentary to=functions.list_dir <|constrain|>json<|message|>"
        self.assertEqual(self.decouper(sortie, PROMPT_HARMONY)[0][2], [("list_dir", {})])

    def test_messages_hors_format(self):
        # le modèle imite un résultat d'outil : pas montré
        sortie = ("<|channel|>final<|message|>Voilà.<|end|><|start|>functions.list_dir to=assistant<|channel|>"
                  "commentary<|message|>a.txt<|end|>")
        self.assertEqual(self.decouper(sortie, PROMPT_HARMONY)[0], ("Voilà.", "", []))
        # outil intégré : il garde son nom (comme chez Ollama)
        sortie = '<|channel|>analysis to=browser.search<|message|>{"query": "météo"}<|call|>'
        self.assertEqual(self.decouper(sortie, PROMPT_HARMONY)[0][2], [("browser.search", {"query": "météo"})])
        # aucun en-tête : le modèle n'a pas suivi le format, son texte est rendu à la fin
        self.assertEqual(self.decouper("Bonjour !", PROMPT_HARMONY)[0], ("Bonjour !", "", []))
        # le prompt ouvre déjà le corps (canal imposé) : texte tout de suite
        prompt = PROMPT_HARMONY + "<|channel|>final<|message|>"
        self.assertEqual(self.decouper("Oui.", prompt)[0], ("Oui.", "", []))

    def test_niveaux(self):
        a = self.analyseur
        self.assertEqual(a.reglages_reflexion(None, None), (None, None))         # défaut du gabarit (medium)
        self.assertEqual(a.reglages_reflexion(True, None), (None, None))
        self.assertEqual(a.reglages_reflexion(False, None), (None, "low"))
        for niveau, attendu in (("low", "low"), ("medium", "medium"), ("high", "high"), ("xhigh", "high"),
                                ("max", "high"), ("minimal", "low"), ("0.7", None)):
            self.assertEqual(a.reglages_reflexion(True, niveau), (None, attendu), niveau)
        g = Gabarit(self.meta)
        self.assertIn("Reasoning: high", g.rendre([{"role": "user", "content": "x"}],
                                                  niveau=a.reglages_reflexion(True, "high")[1]))
        sans = outils_appel.analyseur({**self.meta, "tokenizer.chat_template": "{{ messages }}"}, self.tok)
        self.assertEqual(sans.reglages_reflexion(False, "high"), (None, None))


# ---------- 3. mistral

class TestMistral(Famille):
    @classmethod
    def setUpClass(cls):
        v = F.vocab_gpt2([(s, CONTROLE) for s in MISTRAL], nb_fusions=300)
        cls.meta, cls.tok = modele("tekken", MISTRAL, **{
            "general.architecture": "mistral3", "tokenizer.ggml.eos_token_id": v.id("</s>"),
            "tokenizer.chat_template": "{{ '[INST]' }}"})
        cls.meta7, cls.tok7 = modele("tekken", MISTRAL_V7, **{"general.architecture": "llama"})

    def test_famille_et_arrets(self):
        a, ids = outils_appel.analyseur(self.meta, self.tok), self.tok.ids
        self.assertEqual((a.famille, a.debut_reponse), ("mistral", ids["[INST]"]))
        self.assertLessEqual({ids["</s>"], ids["[INST]"]}, a.arrets)

    def test_appels_v11(self):
        sortie = ('Je regarde.[TOOL_CALLS]list_dir[ARGS]{"path": "~/Bureau"}[TOOL_CALLS]read_file[ARGS]'
                  '{"path": "~/a.txt", "note": "accolades } et { dans une chaîne"}')
        (texte, _, appels), ev, ids = self.decouper(sortie)
        self.assertEqual(texte, "Je regarde.")
        self.assertEqual(appels, [("list_dir", {"path": "~/Bureau"}),
                                  ("read_file", {"path": "~/a.txt", "note": "accolades } et { dans une chaîne"})])
        self.appels_au_bon_jeton(ev, ids, self.tok, "}")
        self.assertTrue(all(n < len(ids) for n, g, _ in ev if g == "outil"))   # sortis au fil des jetons

    def test_call_id(self):
        sortie = '[TOOL_CALLS]list_dir[CALL_ID]a1b2c3d4e[ARGS]{"path": "~"}'
        self.assertEqual(self.decouper(sortie)[0], ("", "", [("list_dir", {"path": "~"})]))

    def test_appels_v7(self):
        for sortie in ('[TOOL_CALLS][{"name": "list_dir", "arguments": {"path": "~"}, "id": "a1b2c3d4e"}, '
                       '{"name": "read_file", "arguments": {"path": "b"}}]',
                       '[TOOL_CALLS] [{"name": "list_dir", "arguments": {"path": "~"}}, '      # Mistral 7B v0.3
                       '{"name": "read_file", "arguments": {"path": "b"}}]'):
            with self.subTest(sortie[:20]):
                (texte, _, appels), ev, ids = self.decouper(sortie, meta=self.meta7, tok=self.tok7)
                self.assertEqual((texte, appels), ("", [("list_dir", {"path": "~"}), ("read_file", {"path": "b"})]))
                self.appels_au_bon_jeton(ev, ids, self.tok7, "]")

    def test_appel_coupe_et_illisible(self):
        (r, ev, ids) = self.decouper('[TOOL_CALLS]list_dir[ARGS]{"path": "~/Bur')
        self.assertEqual(r, ('list_dir{"path": "~/Bur', "", []))
        self.assertTrue(all(n == len(ids) for n, _, _ in ev))                  # rien avant la fin
        self.assertEqual(self.decouper("[TOOL_CALLS]list_dir")[0], ("list_dir", "", []))   # sans [ARGS] : texte
        self.assertEqual(self.decouper('[TOOL_CALLS]list_dir[ARGS]{"path": ~}')[0], ('list_dir{"path": ~}', "", []))
        # [ARGS] oublié : l'objet suit le nom
        self.assertEqual(self.decouper('[TOOL_CALLS]list_dir{"path": "~"}')[0][2], [("list_dir", {"path": "~"})])

    def test_reflexion_think(self):
        sortie = "[THINK]Il veut la capitale de l'Australie.[/THINK]Canberra."
        self.assertEqual(self.decouper(sortie)[0], ("Canberra.", "Il veut la capitale de l'Australie.", []))
        self.assertEqual(self.decouper("Je pense.[/THINK]Canberra.", prompt="[INST]x[/INST][THINK]")[0],
                         ("Canberra.", "Je pense.", []))

    def test_reflexion_ecrite_en_texte(self):
        """Magistral 2506 : <think> n'est pas un jeton, le gabarit le demande en texte."""
        meta = {**self.meta7, "tokenizer.chat_template": "Your thinking process must follow the template below:"
                                                         "<think>\n…\n</think>"}
        sortie = "<think>\nIl salue, je réponds.\n</think>\n\nBonjour ! <b>gras</b> et 3 < 4."
        (r, ev, _) = self.decouper(sortie, meta=meta, tok=self.tok7)
        self.assertEqual(r, ("Bonjour ! <b>gras</b> et 3 < 4.", "Il salue, je réponds.", []))
        # sans « <think> » dans le gabarit : du texte
        self.assertEqual(self.decouper(sortie, meta=self.meta7, tok=self.tok7)[0][0], sortie)


# ---------- 4. deepseek

class TestDeepseek(Famille):
    @classmethod
    def setUpClass(cls):
        v = F.vocab_gpt2([(s, CONTROLE) for s in DEEPSEEK] + [(s, UTILISATEUR) for s in PENSEE], nb_fusions=300)
        meta = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "deepseek-v3", "tokenizer.ggml.tokens": v.jetons,
                "tokenizer.ggml.token_type": v.types, "tokenizer.ggml.merges": v.fusions,
                "general.architecture": "deepseek2", "tokenizer.ggml.eos_token_id": v.id("<｜end▁of▁sentence｜>")}
        cls.meta, cls.tok = meta, Tokeniseur(meta)

    def test_famille_et_arrets(self):
        a, ids = outils_appel.analyseur(self.meta, self.tok), self.tok.ids
        self.assertEqual((a.famille, a.debut_reponse), ("deepseek", ids["<｜User｜>"]))
        self.assertLessEqual({ids["<｜end▁of▁sentence｜>"], ids["<｜User｜>"], ids["<｜tool▁outputs▁begin｜>"]}, a.arrets)

    def test_appels_v3_et_r1(self):
        sortie = ("<think>\nIl faut lister puis lire.\n</think>\n\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function"
                  '<｜tool▁sep｜>list_dir\n```json\n{"path": "~"}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function'
                  '<｜tool▁sep｜>read_file\n```json\n{"path": "~/a.txt"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>')
        (r, ev, ids) = self.decouper(sortie)
        self.assertEqual(r, ("", "Il faut lister puis lire.", [("list_dir", {"path": "~"}),
                                                               ("read_file", {"path": "~/a.txt"})]))
        self.appels_au_bon_jeton(ev, ids, self.tok, "<｜tool▁call▁end｜>")

    def test_reflexion_ouverte_par_le_prompt(self):
        """Gabarit du premier R1 : le prompt finit par « <｜Assistant｜><think>\\n »."""
        r = self.decouper("Je réfléchis.\n</think>\n\nCanberra.", prompt="<｜User｜>x<｜Assistant｜><think>\n")[0]
        self.assertEqual(r, ("Canberra.", "Je réfléchis.", []))

    def test_v31_et_appel_coupe(self):
        sortie = '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>list_dir<｜tool▁sep｜>{"path": "~"}<｜tool▁call▁end｜>'
        self.assertEqual(self.decouper(sortie)[0], ("", "", [("list_dir", {"path": "~"})]))
        # non refermé à la fin : tenté quand même, et rien avant
        (r, ev, ids) = self.decouper('<｜tool▁call▁begin｜>function<｜tool▁sep｜>list_dir\n```json\n{"path": "~"}')
        self.assertEqual((r, [n for n, _, _ in ev]), (("", "", [("list_dir", {"path": "~"})]), [len(ids)]))
        # illisible : en texte
        r = self.decouper('<｜tool▁call▁begin｜>function<｜tool▁sep｜>list_dir\n```json\n{"path": ~}\n```'
                          '<｜tool▁call▁end｜>')[0]
        self.assertEqual(r, ('list_dir\n```json\n{"path": ~}\n```', "", []))

    def test_lire_appel(self):
        self.assertEqual(lire_appel_deepseek("function", 'f\n```json\n{"a": 1}\n```'),
                         {"name": "f", "arguments": {"a": 1}})
        self.assertEqual(lire_appel_deepseek("f", '{"a": [1, 2]}'), {"name": "f", "arguments": {"a": [1, 2]}})
        self.assertEqual(lire_appel_deepseek("function", "f\n```json\n\n```"), {"name": "f", "arguments": {}})
        for avant, apres in (("function", '```json\n{"a": 1}\n```'), ("f", "[1]"), ("deux mots", "{}")):
            self.assertIsNone(lire_appel_deepseek(avant, apres), (avant, apres))


class TestDeepseekDsml(Famille):
    """DeepSeek V4.1 : appels en ｜DSML｜, seul jeton du bloc."""

    OUTILS = [{"type": "function", "function": {"name": "lire", "parameters": {"properties": {
        "path": {"type": "string"}, "lignes": {"type": "integer"}, "tout": {"type": "boolean"}}}}}]
    APPEL = ('<｜DSML｜tool_calls>\n<｜DSML｜invoke name="lire">\n'
             '<｜DSML｜parameter name="path" string="true">~/a <b>.txt</｜DSML｜parameter>\n'
             '<｜DSML｜parameter name="lignes" string="false">12</｜DSML｜parameter>\n</｜DSML｜invoke>\n')
    FIN = "</｜DSML｜tool_calls>"

    @classmethod
    def setUpClass(cls):
        v = F.vocab_gpt2([(s, CONTROLE) for s in DEEPSEEK] + [(s, UTILISATEUR) for s in (*PENSEE, "｜DSML｜")],
                         nb_fusions=300)
        cls.meta = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "deepseek-v3", "tokenizer.ggml.tokens": v.jetons,
                    "tokenizer.ggml.token_type": v.types, "tokenizer.ggml.merges": v.fusions,
                    "general.architecture": "deepseek41", "tokenizer.ggml.eos_token_id": v.id("<｜end▁of▁sentence｜>")}
        cls.tok = Tokeniseur(cls.meta)

    def test_texte_reflexion_puis_appels(self):
        deux = self.APPEL + '<｜DSML｜invoke name="heure">\n\n</｜DSML｜invoke>\n' + self.FIN
        attendu = [("lire", {"path": "~/a <b>.txt", "lignes": 12}), ("heure", {})]
        self.assertEqual(self.decouper("Je lis.</think>Voici :\n\n" + deux, outils=self.OUTILS, prompt="x<think>")[0],
                         ("Voici :", "Je lis.", attendu))
        # appel écrit sans refermer la réflexion, puis du texte après le bloc
        self.assertEqual(self.decouper("Je lis.\n\n" + deux + "Fini.", outils=self.OUTILS, prompt="x<think>")[0],
                         ("Fini.", "Je lis.", attendu))

    def test_forme_ecrite_par_le_vrai_modele(self):
        """DeepSeek-V4.1-Flash (14/12/2026) : une espace après ｜DSML｜, et « calls » au lieu de « tool_calls »."""
        sortie = (self.APPEL + self.FIN).replace("｜DSML｜tool_calls", "｜DSML｜ calls").replace("｜DSML｜", "｜DSML｜ ")
        self.assertIn('<｜DSML｜ invoke name="lire">', sortie)
        attendu = [("lire", {"path": "~/a <b>.txt", "lignes": 12})]
        self.assertEqual(self.decouper("\n\n" + sortie, outils=self.OUTILS)[0][2], attendu)
        self.assertEqual(self.decouper(sortie + "Fini.", outils=self.OUTILS)[0], ("Fini.", "", attendu))

    def test_bloc_illisible_montre(self):
        for fin in ("", self.FIN):
            texte = self.decouper("<｜DSML｜tool_calls>\nbof>\n" + fin)[0][0]
            self.assertIn("bof", texte)

    def test_chevrons_ordinaires(self):
        for texte in ("si a < b et b </ c", "<b>gras</b> <", "a <"):
            self.assertEqual(self.decouper(texte)[0], (texte, "", []))

    def test_jetons_speciaux_dans_une_valeur(self):
        appel = self.APPEL.replace("~/a <b>.txt", "x<think>y</think>z") + self.FIN
        self.assertEqual(self.decouper(appel)[0][2], [("lire", {"path": "x<think>y</think>z", "lignes": 12})])

    def test_coupe_et_valeurs_mal_annoncees(self):
        self.assertEqual(self.decouper(self.APPEL.split("</｜DSML｜invoke>")[0])[0][2],
                         [("lire", {"path": "~/a <b>.txt", "lignes": 12})])
        bloc = ('<｜DSML｜invoke name="lire">\n<｜DSML｜parameter name="tout" string="true">true</｜DSML｜parameter>\n'
                '<｜DSML｜parameter name="path" string="false">~/a</｜DSML｜parameter>\n</｜DSML｜invoke>')
        self.assertEqual(lire_appel_dsml(bloc, self.OUTILS), {"name": "lire", "arguments": {"tout": True, "path": "~/a"}})
        self.assertIsNone(lire_appel_dsml("<｜DSML｜tool_calls>\n"))

    def test_niveaux_de_reflexion(self):
        meta = {**self.meta, "tokenizer.chat_template": "{% set n = {'low': 50, 'high': 75, 'max': 100} %}{{ reasoning_effort "
                                                        "}}{{ enable_thinking }}"}
        a = outils_appel.analyseur(meta, self.tok)
        self.assertEqual([a.reglages_reflexion(True, n)[1] for n in (None, "low", "medium", "high", "30", "bof", "0")],
                         [None, "low", "high", "max", "30", None, None])


# ---------- 5. phi

class TestPhi(Famille):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.tok = modele("gpt-4o", PHI4_MINI, **{"general.architecture": "phi3"})

    def test_famille_et_arrets(self):
        a, ids = outils_appel.analyseur(self.meta, self.tok), self.tok.ids
        self.assertEqual((a.famille, a.debut_reponse), ("phi", ids["<|user|>"]))
        self.assertLessEqual({ids[j] for j in ("<|end|>", "<|endoftext|>", "<|user|>", "<|assistant|>")}, a.arrets)

    def test_tool_call(self):
        sortie = ('Je liste.<|tool_call|>[{"name": "list_dir", "arguments": {"path": "~"}}, '
                  '{"name": "read_file", "parameters": {"path": "a"}}]<|/tool_call|>')
        (r, ev, ids) = self.decouper(sortie)
        self.assertEqual(r, ("Je liste.", "", [("list_dir", {"path": "~"}), ("read_file", {"path": "a"})]))
        self.appels_au_bon_jeton(ev, ids, self.tok, "<|/tool_call|>")
        # un objet par ligne ; non refermé à la fin : tenté quand même
        sortie = '<|tool_call|>{"name": "list_dir", "arguments": {"path": "~"}}\n{"name": "read_file", "arguments": {}}'
        self.assertEqual(self.decouper(sortie)[0][2], [("list_dir", {"path": "~"}), ("read_file", {})])

    def test_functools(self):
        sortie = '  functools[{"name": "list_dir", "arguments": {"path": "~/Bureau"}}]'
        (r, ev, ids) = self.decouper(sortie)
        self.assertEqual(r, ("", "", [("list_dir", {"path": "~/Bureau"})]))
        self.appels_au_bon_jeton(ev, ids, self.tok, "]")
        for texte, outils in (("fun fact : functools[1]", OUTILS), ('functools[{"name": "list_dir"}]', None),
                              ("functional", OUTILS)):
            with self.subTest(texte):
                self.assertEqual(self.decouper(texte, outils=outils)[0], (texte, "", []))
        self.assertEqual(self.decouper('functools[{"name": "list_dir", "argu')[0],
                         ('functools[{"name": "list_dir", "argu', "", []))

    def test_phi3_sur_sentencepiece(self):
        """Phi-3 : SentencePiece à espace en tête, pas d'appels ; le texte sort sans l'espace ajoutée."""
        v = F.vocab_gemma3()                     # la disposition SentencePiece, sans les jetons de tour de Gemma 3
        jetons = [{"<start_of_turn>": "<|placeholder1|>", "<end_of_turn>": "<|placeholder2|>"}.get(j, j)
                  for j in v.jetons]
        types, scores = list(v.types), list(v.scores)
        for j in ("<|user|>", "<|assistant|>", "<|end|>", "<|endoftext|>"):
            jetons.append(j)
            types.append(UTILISATEUR)
            scores.append(0.0)
        meta = {"tokenizer.ggml.model": "llama", "tokenizer.ggml.pre": "default", "tokenizer.ggml.tokens": jetons,
                "tokenizer.ggml.token_type": types, "tokenizer.ggml.scores": scores, "general.name": "Phi3",
                "general.architecture": "phi3", "tokenizer.ggml.eos_token_id": jetons.index("<|endoftext|>")}
        tok = Tokeniseur(meta)
        a = outils_appel.analyseur(meta, tok)
        self.assertEqual(a.famille, "phi")
        ids = tok.encoder("Bonjour, ça va très bien !")
        self.assertEqual(tok.jetons[ids[0]][0], "▁")
        self.assertEqual(resume(rejouer(a, "<|user|>\nx<|end|>\n<|assistant|>\n", None, ids)),
                         ("Bonjour, ça va très bien !", "", []))


# ---------- 6. gabarit.py

def rendre(source: str, messages: list[dict], **k) -> str:
    return Gabarit({"tokenizer.chat_template": source}).rendre(messages, **k)


APPEL = {"id": "a1b2c3d4e", "type": "function", "function": {"name": "list_dir", "arguments": {"path": "~"}},
         "name": "list_dir", "arguments": {"path": "~"}}         # forme que serveur._messages_pour_gabarit donne


class TestGabarit(unittest.TestCase):
    def test_arguments_colles_a_du_texte(self):
        """DeepSeek : '```json\\n' + tool['function']['arguments'] ; levait « can only concatenate str »."""
        source = ("{%- for m in messages %}{%- for t in m['tool_calls'] %}{{ t['type'] + '|' + t['function']['name'] "
                  "+ '\\n```json\\n' + t['function']['arguments'] + '\\n```' }}{{ t.arguments + '!' }}{%- endfor %}"
                  "{%- endfor %}")
        self.assertEqual(rendre(source, [{"role": "assistant", "content": "", "tool_calls": [APPEL]}]),
                         'function|list_dir\n```json\n{"path": "~"}\n```{"path": "~"}!')
        # le reste ne change pas : tojson, items, is mapping
        source = ("{%- for m in messages %}{%- for t in m.tool_calls %}{{ t.function.arguments | tojson }}"
                  "{%- for k, v in t.function.arguments | items %}[{{ k }}={{ v }}]{% endfor %}"
                  "{{ t.function.arguments is mapping }}{%- endfor %}{%- endfor %}")
        self.assertEqual(rendre(source, [{"role": "assistant", "content": "", "tool_calls": [APPEL]}]),
                         '{"path": "~"}[path=~]True')

    def test_contenu_none_si_le_gabarit_le_teste(self):
        message = {"role": "assistant", "content": "", "tool_calls": [APPEL]}
        deepseek = "{%- for message in messages %}{% if message['content'] is none %}appels{% else %}texte{% endif %}" \
                   "{%- endfor %}"
        self.assertEqual(rendre(deepseek, [message]), "appels")
        self.assertEqual(rendre(deepseek, [{"role": "assistant", "content": ""}]), "texte")   # sans appels : inchangé
        autre = "{%- for m in messages %}{{ m.content is none }}{%- endfor %}"               # autre écriture : inchangé
        self.assertEqual(rendre(autre, [message]), "False")

    def test_thinking_pour_gpt_oss(self):
        message = {"role": "assistant", "content": "", "reasoning_content": "Je liste.", "tool_calls": [APPEL]}
        gpt_oss = ("{%- for message in messages %}{% if message.thinking %}[{{ message.thinking }}]{% endif %}"
                   "{% endfor %}")
        self.assertEqual(rendre(gpt_oss, [message]), "[Je liste.]")
        self.assertEqual(rendre(gpt_oss, [{**message, "tool_calls": None}]), "")             # sans appels : rien
        qwen = gpt_oss + "{# reasoning_content #}"                    # un gabarit qui lit reasoning_content : inchangé
        self.assertEqual(rendre(qwen, [message]), "")

    def test_outils_dans_le_message_systeme(self):
        phi = ("{% for message in messages %}{% if message['role'] == 'system' and 'tools' in message and "
               "message['tools'] is not none %}<|system|>{{ message['content'] }}<|tool|>{{ message['tools'] }}"
               "<|/tool|><|end|>{% else %}<|{{ message['role'] }}|>{{ message['content'] }}<|end|>{% endif %}"
               "{% endfor %}")
        liste = json.dumps([o["function"] for o in OUTILS], ensure_ascii=False)
        self.assertEqual(rendre(phi, [{"role": "system", "content": "Tu es Lumen."}, {"role": "user", "content": "x"}],
                                outils=OUTILS),
                         f"<|system|>Tu es Lumen.<|tool|>{liste}<|/tool|><|end|><|user|>x<|end|>")
        self.assertEqual(rendre(phi, [{"role": "user", "content": "x"}], outils=OUTILS),
                         f"<|system|><|tool|>{liste}<|/tool|><|end|><|user|>x<|end|>")
        self.assertEqual(rendre(phi, [{"role": "user", "content": "x"}]), "<|user|>x<|end|>")   # sans outils

    def test_messages_recus_intacts(self):
        messages = [{"role": "user", "content": "x"},
                    {"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [APPEL]}]
        copie = json.loads(json.dumps(messages))
        sortie = adapter_messages("message.thinking message['content'] is none message['tools']", messages, OUTILS)
        self.assertEqual(messages, copie)
        self.assertEqual((sortie[0]["role"], sortie[2]["content"], sortie[2]["thinking"]), ("system", None, "r"))
        arguments = adapter_messages("{{ messages }}", messages, None)[1]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual((type(arguments).__name__, arguments), ("_Arguments", {"path": "~"}))

    def test_deepseek_v41_meme_tete_avec_et_sans_reflexion(self):
        """Le niveau est écrit en tête avec réflexion seulement : sans, on garde cette tête et la fin seule change. Les
        arguments d'un appel passé arrivent en chaîne (filtre from_json), et « medium », inconnu, devient « high »."""
        source = ("{%- set effort_levels = {'low': 50, 'high': 75, 'max': 100} -%}{%- set e = reasoning_effort | default('high') "
                  "-%}{%- if e not in effort_levels -%}{{- raise_exception('niveau ' + e) -}}{%- endif -%}"
                  "{%- if enable_thinking -%}{{- 'Effort ' ~ effort_levels[e] ~ '.' -}}{%- endif -%}"
                  "{%- for m in messages -%}{{- '<' + m['role'] + '>' + m['content'] -}}{%- for t in m['tool_calls'] -%}"
                  "{%- for k, v in (t['function']['arguments'] | from_json).items() -%}{{- k ~ '=' ~ v -}}{%- endfor -%}"
                  "{%- endfor -%}{%- endfor -%}{%- if add_generation_prompt -%}{{- '<A>' -}}"
                  "{{- '<think>' if enable_thinking else '</think>' -}}{%- endif -%}")
        g = Gabarit({"tokenizer.chat_template": source})
        m = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"a": 1}'}}]}]
        self.assertEqual(g.rendre(m, reflexion=True, niveau="medium"), "Effort 75.<user>x<assistant>a=1<A><think>")
        self.assertEqual(g.rendre(m, reflexion=False), "Effort 75.<user>x<assistant>a=1<A></think>")
        self.assertEqual(g.rendre(m, reflexion=False, invite_reponse=False), "Effort 75.<user>x<assistant>a=1")
        self.assertEqual(g.rendre(m, reflexion=True, niveau="max"), "Effort 100.<user>x<assistant>a=1<A><think>")

    def test_aides_du_gabarit_gpt_oss(self):
        """Ce que le gabarit officiel de gpt-oss emploie : namespace modifiable, tranche loop_messages[loop.index:],
        strftime_now, raise_exception, tojson."""
        source = ("{%- set ns = namespace(vu=false) %}{%- for m in messages %}{%- for f in messages[loop.index:] %}"
                  "{%- set ns.vu = true %}{%- endfor %}{%- endfor %}{{ ns.vu }} {{ strftime_now('%Y') | length }} "
                  "{{ messages[0].content | tojson }}{% if messages | length > 2 %}{{ raise_exception('trop') }}"
                  "{% endif %}")
        self.assertEqual(rendre(source, [{"role": "user", "content": "é<"}, {"role": "user", "content": "b"}]),
                         'True 4 "é<"')
        with self.assertRaises(ValueError):
            rendre(source, [{"role": "user", "content": "a"}] * 3)


# ---------- 7. le serveur de bout en bout

class _Muet:
    """Générateur qui récite des identifiants (arrêt compris : le serveur s'arrête dessus)."""
    nom, chemin_modele, reutilises, contexte = "essai", "/essai.gguf", 0, 1 << 16

    def __init__(self, ids: list[int]):
        self.ids = ids

    def generer(self, ids, max_jetons, ech, arret):
        yield from self.ids[:max_jetons]


class TestServeur(unittest.TestCase):
    def evenements(self, meta, tok, sortie: str, corps: dict) -> tuple[str, str, list, str]:
        ids = tok.encoder(sortie)
        serveur = Serveur(_Muet(ids), tok, Gabarit(meta), meta)
        texte, reflexion, appels, fin = "", "", [], None
        for ev in serveur.completer(corps):
            texte += ev.get("texte", "")
            reflexion += ev.get("reflexion", "")
            appels += [(ev["outil"]["name"], ev["outil"]["arguments"])] if "outil" in ev else []
            fin = ev.get("fin", fin)
        return texte, reflexion, appels, fin

    def test_gpt_oss(self):
        v = F.vocab_gpt2([(s, CONTROLE) for s in HARMONY], nb_fusions=300)
        meta, tok = modele("gpt-4o", HARMONY, **{"general.architecture": "gpt-oss",
                                                 "tokenizer.chat_template": GABARIT_HARMONY,
                                                 "tokenizer.ggml.eos_token_id": v.id("<|return|>")})
        corps = {"messages": [{"role": "user", "content": "Liste ~"}], "tools": OUTILS, "think": "high"}
        sortie = ('<|channel|>analysis<|message|>Je liste.<|end|><|start|>assistant<|channel|>commentary '
                  'to=functions.list_dir <|constrain|>json<|message|>{"path": "~"}<|call|>Rien après')
        self.assertEqual(self.evenements(meta, tok, sortie, corps), ("", "Je liste.", [("list_dir", {"path": "~"})],
                                                                     "stop"))
        self.assertIn("Reasoning: high", Serveur(_Muet([]), tok, Gabarit(meta), meta).prompt(corps))
        sortie = "<|channel|>analysis<|message|>Facile.<|end|><|start|>assistant<|channel|>final<|message|>4.<|return|>"
        self.assertEqual(self.evenements(meta, tok, sortie, corps), ("4.", "Facile.", [], "stop"))

    def test_mistral(self):
        v = F.vocab_gpt2([(s, CONTROLE) for s in MISTRAL], nb_fusions=300)
        meta, tok = modele("tekken", MISTRAL, **{
            "general.architecture": "mistral3", "tokenizer.ggml.eos_token_id": v.id("</s>"),
            "tokenizer.chat_template": "{%- for m in messages %}[INST]{{ m.content }}[/INST]{%- endfor %}"})
        corps = {"messages": [{"role": "user", "content": "Liste ~"}], "tools": OUTILS}
        sortie = '[THINK]Je liste.[/THINK][TOOL_CALLS]list_dir[ARGS]{"path": "~"}</s>'
        self.assertEqual(self.evenements(meta, tok, sortie, corps), ("", "Je liste.", [("list_dir", {"path": "~"})],
                                                                     "stop"))


if __name__ == "__main__":
    unittest.main()
