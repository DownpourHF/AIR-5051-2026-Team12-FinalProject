import unittest

from sagittarius_language_control_remote.moveit_pose_preflight import (
    PreflightCheck,
    format_checks,
    has_failures,
)


class MoveItPosePreflightTests(unittest.TestCase):
    def test_format_checks_includes_status_name_and_message(self):
        output = format_checks([PreflightCheck("device:/dev/sagittarius", "PASS", "ready")])
        self.assertEqual(output, "[PASS] device:/dev/sagittarius: ready")

    def test_has_failures_detects_only_fail_status(self):
        self.assertFalse(
            has_failures(
                [
                    PreflightCheck("old_processes", "WARN", "old process found"),
                    PreflightCheck("rviz", "PASS", "available"),
                ]
            )
        )
        self.assertTrue(has_failures([PreflightCheck("serial", "FAIL", "missing")]))


if __name__ == "__main__":
    unittest.main()
