import unittest
from unittest import mock

from sagittarius_language_control_remote.backends.ros_backend import RosRobotBackend, describe_action_result
from sagittarius_language_control_remote.schemas import ExecutionState, ToolEnvelope


class FakeGoal:
    ACTION_TYPE_PICK_XYZ_RPY = 11
    GRASP_OPEN = 2

    def __init__(self):
        self.action_type = None
        self.grasp_type = None
        self.pos_x = None
        self.pos_y = None
        self.pos_z = None
        self.pos_pitch = None


class RosBackendTests(unittest.TestCase):
    def test_describe_action_result_known_codes(self):
        self.assertEqual(describe_action_result(0), "success")
        self.assertEqual(describe_action_result(3), "plan_not_found")
        self.assertEqual(describe_action_result(4), "grasp_failed")

    def test_describe_action_result_missing_or_unknown(self):
        self.assertEqual(describe_action_result(None), "missing_result")
        self.assertEqual(describe_action_result(99), "unknown_result")

    def test_resolve_block_uses_nearest_neighbor_when_block_id_jitters(self):
        backend = RosRobotBackend.__new__(RosRobotBackend)
        backend.config = {
            "vision": {
                "stability": {
                    "max_image_delta_px": 8,
                    "max_world_delta_m": 0.01,
                }
            }
        }
        backend.logger = mock.Mock()
        backend.detect_blocks = mock.Mock(
            return_value=ToolEnvelope(
                ok=True,
                state={},
                observation={
                    "blocks": [
                        {
                            "block_id": "blue-574-87",
                            "color": "blue",
                            "image_xy": [574.2, 87.0],
                            "world_xy": [0.32, -0.14],
                            "confidence": 0.9,
                        },
                        {
                            "block_id": "green-600-120",
                            "color": "green",
                            "image_xy": [600.0, 120.0],
                            "world_xy": [0.41, -0.18],
                            "confidence": 0.8,
                        },
                    ]
                },
            )
        )
        block = backend._resolve_block(
            {
                "block_id": "blue-574-86",
                "color": "blue",
                "image_xy": [574.0, 86.0],
                "world_xy": [0.3205, -0.1405],
            }
        )
        self.assertIsNotNone(block)
        self.assertEqual(block.block_id, "blue-574-87")

    def test_pick_block_uses_fixed_slot_world_xy_without_detection(self):
        backend = RosRobotBackend.__new__(RosRobotBackend)
        backend.config = {
            "motion": {
                "default_pitch": 1.57,
                "default_yaw": 0.0,
                "pick_contact_z": 0.01,
            }
        }
        backend.logger = mock.Mock()
        backend.state = ExecutionState()
        backend.SGRCtrlGoal = FakeGoal
        backend._send_goal = mock.Mock(return_value=(mock.Mock(result=0), None, "success"))
        backend.detect_blocks = mock.Mock()

        response = backend.pick_block(
            {
                "block_id": "fixed-slot-A",
                "color": "red",
                "source": "fixed_slot",
                "slot_name": "A",
                "world_xy": [0.05, 0.15],
                "pick_z": 0.09,
            }
        )

        self.assertEqual(response.ok, True)
        backend.detect_blocks.assert_not_called()
        goal = backend._send_goal.call_args[0][0]
        self.assertEqual(goal.pos_x, 0.05)
        self.assertEqual(goal.pos_y, 0.15)
        self.assertEqual(goal.pos_z, 0.09)


if __name__ == "__main__":
    unittest.main()
