import unittest

from sagittarius_language_control_remote.agent.openai_compat import parse_structure_spec_text


class OpenAICompatTests(unittest.TestCase):
    def test_parse_structure_spec_plain_json(self):
        self.assertEqual(parse_structure_spec_text('{"name":"demo","targets":[]}')["name"], "demo")

    def test_parse_structure_spec_markdown_fence(self):
        text = '```json\n{"name":"demo","targets":[]}\n```'
        self.assertEqual(parse_structure_spec_text(text)["name"], "demo")

    def test_parse_structure_spec_with_explanatory_text(self):
        text = 'Here is the plan:\\n{"name":"demo","targets":[]}\\nUse it safely.'
        self.assertEqual(parse_structure_spec_text(text)["name"], "demo")


if __name__ == "__main__":
    unittest.main()
