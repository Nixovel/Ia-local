# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lot A7, phase 2 : les trois réglages relevés sur les gabarits officiels (sans aucun vrai modèle ; les gabarits ci-dessous
sont écrits ici, réduits à la partie qui compte) :

  TestIdentifiants  serveur.identifiant_appel rend 9 caractères alphanumériques ; un historique aux identifiants
                    « call_… » (venus d'ailleurs) passe un gabarit qui exige 9 alphanumériques, comme ceux de Mistral
                    Small 3.1 et 3.2, avec la même correspondance pour l'appel et sa réponse ; un gabarit qui n'est pas
                    de Mistral garde les identifiants tels quels.
  TestThinking      la variable « thinking » d'un gabarit comme celui de DeepSeek V3.1 suit le réglage de réflexion ;
                    un gabarit qui ne lit que message.thinking ne la reçoit pas.
  TestOutilsDeepSeek  outils décrits au début du message système quand un gabarit de DeepSeek ne lit pas « tools » ;
                    rien d'ajouté s'il les lit, ni pour une autre famille.

Lancer : cd moteur && nice -n 19 .venv/bin/python -m unittest tests.test_reglages_a7 -v
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lumen_moteur import gabarit as G  # noqa: E402
from lumen_moteur.serveur import identifiant_appel  # noqa: E402

OUTILS = [{"type": "function", "function": {"name": "meteo", "description": "Météo", "parameters": {
    "type": "object", "properties": {"ville": {"type": "string"}}, "required": ["ville"]}}}]


def gabarit(source: str) -> G.Gabarit:
    return G.Gabarit({"tokenizer.chat_template": source, "tokenizer.ggml.tokens": ["<s>", "</s>"],
                      "tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 1})


# Le contrôle des identifiants de Mistral Small 3.1 (exactement 9 alphanumériques), réduit
MISTRAL = (
    "{%- for m in messages %}"
    "{%- if m.role == 'user' %}[INST]{{ m.content }}[/INST]"
    "{%- elif m.tool_calls %}[TOOL_CALLS][{%- for t in m.tool_calls %}"
    "{%- if not t.id is defined or t.id|length != 9 %}{{ raise_exception('Tool call IDs should be alphanumeric "
    "strings with length 9!') }}{%- endif %}"
    '{"name": "{{ t.function.name }}", "id": "{{ t.id }}"}{%- endfor %}]</s>'
    "{%- elif m.role == 'tool' %}"
    "{%- if m.tool_call_id|length != 9 %}{{ raise_exception('Tool call IDs should be alphanumeric strings with "
    "length 9!') }}{%- endif %}"
    '[TOOL_RESULTS]{"call_id": "{{ m.tool_call_id }}", "content": {{ m.content }}}[/TOOL_RESULTS]'
    "{%- endif %}{%- endfor %}")

HISTORIQUE = [{"role": "user", "content": "Météo à Lyon ?"},
              {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0123456789abcdef01234567", "type":
                                                                   "function", "function": {"name": "meteo",
                                                                                            "arguments": {"ville": "Lyon"}}}]},
              {"role": "tool", "tool_call_id": "call_0123456789abcdef01234567", "content": "21"},
              {"role": "user", "content": "Et demain ?"}]

# DeepSeek V3.1, réduit : la variable « thinking » choisit <think> ou </think> après <｜Assistant｜>
DEEPSEEK_V31 = ("{% if not thinking is defined %}{% set thinking = false %}{% endif %}"
                "{%- for m in messages %}{%- if m.role == 'user' %}<｜User｜>{{ m.content }}{%- endif %}{%- endfor %}"
                "{%- if add_generation_prompt %}<｜Assistant｜>{%- if thinking %}<think>{%- else %}</think>{%- endif %}"
                "{%- endif %}")

# DeepSeek V3, réduit : le système en tête, sans jamais lire les outils
DEEPSEEK_V3 = ("{{ bos_token }}{%- for m in messages %}{%- if m.role == 'system' %}{{ m.content }}{%- endif %}{%- endfor %}"
               "{%- for m in messages %}{%- if m.role == 'user' %}<｜User｜>{{ m.content }}{%- endif %}{%- endfor %}"
               "{%- if add_generation_prompt %}<｜Assistant｜>{%- endif %}")


class TestIdentifiants(unittest.TestCase):
    def test_identifiant_du_serveur(self):
        vus = {identifiant_appel() for _ in range(200)}
        self.assertEqual(len(vus), 200)
        self.assertTrue(all(re.fullmatch(r"[A-Za-z0-9]{9}", i) for i in vus))

    def test_historique_mistral(self):
        texte = gabarit(MISTRAL).rendre(HISTORIQUE, OUTILS)
        ids = re.findall(r'"id": "(\w+)"', texte) + re.findall(r'"call_id": "(\w+)"', texte)
        self.assertEqual(len(ids), 2)
        self.assertEqual(ids[0], ids[1])                                  # l'appel et sa réponse : même identifiant
        self.assertRegex(ids[0], r"^[0-9a-f]{9}$")
        self.assertEqual(gabarit(MISTRAL).rendre(HISTORIQUE, OUTILS), texte)       # stable d'un tour à l'autre
        conforme = [dict(m) for m in HISTORIQUE]
        conforme[1] = {**conforme[1], "tool_calls": [{**conforme[1]["tool_calls"][0], "id": "Ab3dE6gH9"}]}
        conforme[2] = {**conforme[2], "tool_call_id": "Ab3dE6gH9"}
        self.assertIn('"id": "Ab3dE6gH9"', gabarit(MISTRAL).rendre(conforme, OUTILS))   # déjà conforme : gardé
        self.assertEqual(HISTORIQUE[2]["tool_call_id"], "call_0123456789abcdef01234567")  # messages reçus intacts

    def test_autres_familles_inchangees(self):
        source = MISTRAL.replace("[TOOL_CALLS]", "<tool_call>").replace("t.id|length != 9", "false").replace(
            "m.tool_call_id|length != 9", "false")
        self.assertIn("call_0123456789abcdef01234567", gabarit(source).rendre(HISTORIQUE, OUTILS))


class TestThinking(unittest.TestCase):
    def test_variable_thinking(self):
        g = gabarit(DEEPSEEK_V31)
        messages = [{"role": "user", "content": "Bonjour"}]
        self.assertTrue(g.rendre(messages, reflexion=True).endswith("<｜Assistant｜><think>"))
        self.assertTrue(g.rendre(messages, reflexion=False).endswith("<｜Assistant｜></think>"))
        self.assertTrue(g.rendre(messages).endswith("<｜Assistant｜></think>"))      # défaut du gabarit

    def test_message_thinking_seul(self):
        """gpt-oss lit message.thinking (ou « 'thinking' in message ») : pas la variable."""
        for source in ("{%- for message in messages %}{{ message.thinking }}{%- endfor %}",
                       "{%- for m in messages %}{% if 'thinking' in m %}{{ m['thinking'] }}{% endif %}{%- endfor %}",
                       "{{ enable_thinking }}"):
            self.assertFalse(G._lit_variable(source, "thinking"), source)
        self.assertTrue(G._lit_variable(DEEPSEEK_V31, "thinking"))


class TestOutilsDeepSeek(unittest.TestCase):
    def test_outils_dans_le_systeme(self):
        g = gabarit(DEEPSEEK_V3)
        texte = g.rendre([{"role": "user", "content": "Météo à Lyon ?"}], OUTILS)
        self.assertTrue(texte.startswith("<s>## Tools\n"))
        self.assertIn('"name": "meteo"', texte)
        self.assertIn("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>TOOL_NAME\n```json\n", texte)
        avec = g.rendre([{"role": "system", "content": "Sois bref."}, {"role": "user", "content": "Météo ?"}], OUTILS)
        self.assertTrue(avec.startswith("<s>Sois bref.\n\n## Tools\n"))
        self.assertNotIn("## Tools", g.rendre([{"role": "user", "content": "Bonjour"}]))   # sans outils : rien

    def test_gabarit_qui_lit_les_outils(self):
        source = DEEPSEEK_V3 + "{%- if tools %}{% for t in tools %}[{{ t.function.name }}]{% endfor %}{% endif %}"
        texte = gabarit(source).rendre([{"role": "user", "content": "Météo ?"}], OUTILS)
        self.assertNotIn("## Tools", texte)
        self.assertTrue(texte.endswith("[meteo]"))

    def test_autre_famille(self):
        source = DEEPSEEK_V3.replace("<｜User｜>", "<|user|>").replace("<｜Assistant｜>", "<|assistant|>")
        self.assertNotIn("## Tools", gabarit(source).rendre([{"role": "user", "content": "Météo ?"}], OUTILS))


if __name__ == "__main__":
    unittest.main()
