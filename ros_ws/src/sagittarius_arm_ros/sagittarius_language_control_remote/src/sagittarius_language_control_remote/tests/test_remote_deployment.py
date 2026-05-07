import unittest
from pathlib import Path

from sagittarius_language_control_remote.settings import load_config, package_root


class RemoteDeploymentTests(unittest.TestCase):
    def test_remote_defaults_expose_deployment_fields(self):
        config = load_config()
        self.assertEqual(config["backend_mode"], "ros")
        self.assertEqual(config["deployment"]["mode"], "remote_ros")
        self.assertEqual(config["deployment"]["role"], "controller_vm")
        self.assertIn("sagittarius_language_control_remote", config["cache_dir"])

    def test_controller_launch_keeps_vm_free_of_local_hardware_nodes(self):
        launch_path = package_root() / "launch" / "controller_vm_runtime.launch"
        content = launch_path.read_text(encoding="utf-8")
        self.assertIn("sagittarius_remote_mcp_server.py", content)
        self.assertIn("sagittarius_remote_agent_runtime.py", content)
        self.assertIn("sagittarius_remote_camera_monitor.py", content)
        self.assertIn("start_monitor", content)
        self.assertNotIn("demo_true.launch", content)
        self.assertNotIn("sdk_sagittarius_arm", content)
        self.assertNotIn("usb_cam.launch", content)

    def test_lab_host_launch_stays_minimal(self):
        launch_path = package_root() / "launch" / "lab_host_minimal.launch"
        content = launch_path.read_text(encoding="utf-8")
        self.assertIn("demo_true.launch", content)
        self.assertIn("sgr_ctrl.py", content)
        self.assertIn("usb_cam.launch", content)
        self.assertNotIn("sagittarius_remote_mcp_server.py", content)
        self.assertNotIn("sagittarius_remote_agent_runtime.py", content)


if __name__ == "__main__":
    unittest.main()
