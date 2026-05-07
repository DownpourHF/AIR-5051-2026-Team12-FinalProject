import os
import tempfile
import unittest

from sagittarius_language_control_remote.agent.runtime import BlockStackingAgentRuntime
from sagittarius_language_control_remote.logging_utils import configure_logging, get_logger, log_event, shutdown_logging
from sagittarius_language_control_remote.mcp.client import InProcessMcpClient, SubprocessMcpClient
from sagittarius_language_control_remote.settings import load_config


class LoggingTests(unittest.TestCase):
    def setUp(self):
        self.original_log_level = os.environ.get("SGLC_LOG_LEVEL")
        self.original_log_file = os.environ.get("SGLC_LOG_FILE")
        os.environ.pop("SGLC_LOG_LEVEL", None)
        os.environ.pop("SGLC_LOG_FILE", None)

    def tearDown(self):
        if self.original_log_level is None:
            os.environ.pop("SGLC_LOG_LEVEL", None)
        else:
            os.environ["SGLC_LOG_LEVEL"] = self.original_log_level
        if self.original_log_file is None:
            os.environ.pop("SGLC_LOG_FILE", None)
        else:
            os.environ["SGLC_LOG_FILE"] = self.original_log_file
        shutdown_logging()

    def test_default_log_file_uses_cache_dir(self):
        config = load_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            config["cache_dir"] = temp_dir
            log_path = configure_logging("agent", config["cache_dir"], "agent_runtime.log", enable_stream=False)
            log_event(get_logger("agent"), 20, "test.logging.default_path")
            self.assertEqual(log_path.name, "agent_runtime.log")
            self.assertTrue(str(log_path).startswith(temp_dir))
            self.assertTrue(log_path.exists())
            shutdown_logging()

    def test_runtime_mock_run_writes_progress_logs(self):
        config = load_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            config["cache_dir"] = temp_dir
            config["backend_mode"] = "mock"
            log_path = configure_logging("agent", config["cache_dir"], "agent_runtime.log", enable_stream=False)
            client = InProcessMcpClient(config)
            runtime = BlockStackingAgentRuntime(config, client=client)
            try:
                result = runtime.run_goal("build a 2 level pyramid")
            finally:
                runtime.close()
            self.assertTrue(result["final_inspection"]["is_complete"])
            content = log_path.read_text(encoding="utf-8")
            self.assertIn("build_structure_spec.started", content)
            self.assertIn("scene.detect_blocks.finished", content)
            self.assertIn("task.pick_block.finished", content)
            self.assertIn("task.place_block.finished", content)
            self.assertIn("scene.inspect_structure.finished", content)
            self.assertIn("goal.completed", content)
            shutdown_logging()

    def test_subprocess_client_logs_tool_calls(self):
        config = load_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            config["cache_dir"] = temp_dir
            log_path = configure_logging("agent", config["cache_dir"], "agent_runtime.log", enable_stream=False)
            client = SubprocessMcpClient("mock")
            try:
                response = client.call_tool("scene.detect_blocks", {})
            finally:
                client.close()
            self.assertTrue(response["structuredContent"]["ok"])
            content = log_path.read_text(encoding="utf-8")
            self.assertIn("tool.call.started", content)
            self.assertIn("tool=scene.detect_blocks", content)
            self.assertIn("tool.call.result", content)
            shutdown_logging()


if __name__ == "__main__":
    unittest.main()
