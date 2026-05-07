import json
import os
import tempfile
import unittest
from pathlib import Path

from sagittarius_language_control_remote.llm_config import apply_llm_config, load_llm_config


class LlmConfigTests(unittest.TestCase):
    def setUp(self):
        self.old_env = {key: os.environ.get(key) for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_VISION_MODEL")}
        for key in self.old_env:
            os.environ.pop(key, None)

    def tearDown(self):
        for key, value in self.old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def write_config(self, value):
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        with tmp:
            json.dump(value, tmp)
        return Path(tmp.name)

    def test_apply_llm_config_sets_openai_environment(self):
        path = self.write_config(
            {
                "base_url": "https://example.test/v1",
                "api_key": "test-key",
                "model": "test-model",
                "vision_model": "test-vision",
            }
        )
        try:
            status = apply_llm_config(str(path))
            self.assertTrue(status["loaded"])
            self.assertEqual(os.environ["OPENAI_BASE_URL"], "https://example.test/v1")
            self.assertEqual(os.environ["OPENAI_API_KEY"], "test-key")
            self.assertEqual(os.environ["OPENAI_MODEL"], "test-model")
            self.assertEqual(os.environ["OPENAI_VISION_MODEL"], "test-vision")
        finally:
            path.unlink(missing_ok=True)

    def test_existing_environment_wins_by_default(self):
        os.environ["OPENAI_MODEL"] = "env-model"
        path = self.write_config({"model": "file-model"})
        try:
            apply_llm_config(str(path))
            self.assertEqual(os.environ["OPENAI_MODEL"], "env-model")
        finally:
            path.unlink(missing_ok=True)

    def test_nested_openai_object_is_supported(self):
        path = self.write_config({"openai": {"model": "nested-model"}})
        try:
            self.assertEqual(load_llm_config(str(path))["model"], "nested-model")
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
