"""离线覆盖模型输入边界、取消、串口完成、跨帧重定位及主节点接入。"""
import copy
import importlib
import json
from pathlib import Path
import sys
import threading
import time
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "vision_sorter"
sys.path.insert(0, str(SRC))
import config as C
from vlm_client import BailianClient, VlmError, validate_plan
from task_manager import TaskManager
from scene_builder import build_scene, encode_scene_image


def object_at(key="o1", shape="cylinder", x=80, color="green", pickable=True):
    return {"id": key, "shape": shape, "color": color, "pixel": [x, 80],
            "bbox": [x - 15, 65, x + 15, 95], "conf": 0.9,
            "pickable": pickable, "robot_xy_mm": [x, 80]}


def scene(*objects, seq=1):
    return {"scene_id": seq, "objects": list(objects)}


def plan(*keys, status="ready"):
    return {"status": status, "message": "测试计划", "object_ids": list(keys)}


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class FakeClient:
    def __init__(self, value):
        self.value = value

    def plan(self, instruction, scene, jpeg):
        return copy.deepcopy(self.value)


class TaskTests(unittest.TestCase):
    def make_manager(self, execute=True, value=None):
        self.clock = Clock()
        self.events = []
        self.manager = TaskManager(self.events.append, execute=execute,
                                   clock=self.clock,
                                   client_factory=lambda: FakeClient(value or plan("o1", "o2")))
        self.initial = scene(object_at(), object_at("o2", "hemisphere", 160))
        self.manager.observe(self.initial)
        return self.manager

    def start(self, manager):
        self.assertTrue(manager.start("先抓圆柱再抓球", b"jpeg")[0])
        manager.worker.join(2)
        self.assertFalse(manager.worker.is_alive())
        manager.poll()

    def test_preview_never_selects_or_sends(self):
        manager = self.make_manager(execute=False)
        self.start(manager)
        self.assertEqual(manager.state, "PREVIEW")
        self.assertIsNone(manager.select())
        with self.assertRaises(RuntimeError):
            manager.mark_sent()

    def test_order_uses_fresh_position_and_waits_for_new_frame(self):
        manager = self.make_manager()
        self.start(manager)
        moved = scene(object_at("new1", x=84), object_at("new2", "hemisphere", 162), seq=2)
        manager.observe(moved)
        self.assertEqual(manager.select()["pixel"], [84, 80])
        manager.mark_sent()
        self.assertIsNone(manager.select())
        manager.completed("DONE")
        self.assertEqual(manager.step_index, 1)
        self.assertIsNone(manager.select())
        manager.observe(scene(object_at("new3", "hemisphere", 164), seq=3))
        self.assertEqual(manager.select()["shape"], "hemisphere")
        manager.mark_sent()
        manager.completed("DONE")
        self.assertEqual(manager.state, "DONE_UNVERIFIED")
        self.assertEqual(manager.unverified_steps, 2)
        self.assertIsNone(manager.select())

    def test_ambiguous_targets_pause(self):
        manager = self.make_manager()
        self.start(manager)
        manager.observe(scene(object_at("a", x=77), object_at("b", x=85), seq=2))
        self.assertIsNone(manager.select())
        self.assertEqual(manager.state, "PAUSED")

    def test_disappeared_target_never_substitutes_other_object(self):
        manager = self.make_manager()
        self.start(manager)
        manager.observe(scene(object_at("o1", x=180), seq=2))
        self.assertIsNone(manager.select())
        self.clock.now += 9
        manager.observe(scene(object_at("o1", x=180), seq=3))
        manager.poll()
        self.assertEqual(manager.state, "PAUSED")

    def test_changed_color_and_blocked_target_are_not_selected(self):
        manager = self.make_manager()
        self.start(manager)
        manager.observe(scene(object_at(color="red"), seq=2))
        self.assertIsNone(manager.select())
        manager.observe(scene(object_at(pickable=False), seq=3))
        self.assertIsNone(manager.select())

    def test_stale_scene_and_stale_plan_are_rejected(self):
        manager = self.make_manager()
        self.clock.now += 2
        self.assertFalse(manager.start("抓取", b"jpeg")[0])
        manager.observe(self.initial)
        self.start(manager)
        self.clock.now += 2
        self.assertIsNone(manager.select())
        self.assertEqual(manager.state, "PAUSED")

    def test_cancel_discards_late_cloud_response(self):
        manager = self.make_manager()
        gate = threading.Event()

        class SlowClient:
            def plan(self, *args):
                gate.wait(2)
                return plan("o1")

        manager.client_factory = SlowClient
        self.assertTrue(manager.start("抓取", b"jpeg")[0])
        manager.cancel()
        self.assertFalse(manager.start("新任务", b"jpeg")[0])
        gate.set()
        manager.worker.join(2)
        manager.poll()
        self.assertEqual(manager.state, "CANCELLED")
        self.assertEqual(manager.anchors, [])

    def test_planning_timeout_discards_response(self):
        manager = self.make_manager()
        self.assertTrue(manager.start("抓取", b"jpeg")[0])
        manager.worker.join(2)
        self.clock.now += 36
        manager.poll()
        self.assertEqual(manager.state, "PAUSED")
        self.assertEqual(manager.anchors, [])

    def test_controller_failures_never_advance(self):
        for reason, status in [("TIMEOUT", None), ("TIMER", None), ("DONE", 1)]:
            manager = self.make_manager()
            self.start(manager)
            manager.select()
            manager.mark_sent()
            manager.completed(reason, status)
            self.assertEqual(manager.state, "PAUSED")
            self.assertEqual(manager.step_index, 0)

    def test_serial_failure_and_cancel_hold_following_steps(self):
        manager = self.make_manager()
        self.start(manager)
        manager.select()
        manager.mark_sent()
        manager.report_failure("SEND_FAIL")
        manager.poll()
        manager.completed("DONE")
        self.assertEqual(manager.state, "PAUSED")
        self.assertEqual(manager.step_index, 0)
        manager.cancel()
        manager.completed("DONE")
        self.assertEqual(manager.state, "CANCELLED")

    def test_duplicate_instructions_do_not_replace_active_task(self):
        manager = self.make_manager()
        self.start(manager)
        task_id = manager.task_id
        self.assertFalse(manager.start("另一条指令", b"jpeg")[0])
        self.assertEqual(manager.task_id, task_id)

    def test_clarification_and_unsupported_are_not_executable(self):
        for state in ("clarify", "unsupported"):
            manager = self.make_manager(value=plan(status=state))
            self.start(manager)
            self.assertEqual(manager.state, state.upper())
            self.assertIsNone(manager.select())


class ClientTests(unittest.TestCase):
    def test_plan_schema_rejects_extra_coordinates_and_invalid_ids(self):
        observation = scene(object_at())
        invalid = [plan("missing"), plan("o1", "o1"), plan(), plan("o1", status="clarify"),
                   dict(plan("o1"), x=100), plan(5), [], {"status": "ready"}]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(VlmError):
                validate_plan(value, observation)
        with self.assertRaises(VlmError):
            validate_plan(plan("o1"), scene(object_at(pickable=False)))

    def test_http_request_contains_image_and_bounded_output(self):
        envelope = {"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps(plan("o1"))}}]}
        response = unittest.mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(envelope).encode()
        with patch("vlm_client.urllib.request.build_opener") as factory:
            factory.return_value.open.return_value = response
            client = BailianClient("test-key", "https://example.invalid/v1", "test-model")
            result = client.plan("抓圆柱", scene(object_at()), b"jpeg")
            request = factory.return_value.open.call_args[0][0]
            body = json.loads(request.data)
            self.assertEqual(result["object_ids"], ["o1"])
            self.assertEqual(request.full_url, "https://example.invalid/v1/chat/completions")
            self.assertTrue(body["messages"][1]["content"][1]["image_url"]["url"].startswith(
                "data:image/jpeg;base64,"))
            self.assertEqual(body["response_format"], {"type": "json_object"})

    def test_deepseek_disables_thinking_without_changing_other_models(self):
        response = unittest.mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({"choices": [{
            "finish_reason": "stop", "message": {"content": json.dumps(plan("o1"))}}]}).encode()
        for model in ("deepseek-v4.1-flash", "test-model"):
            with self.subTest(model=model), patch("vlm_client.urllib.request.build_opener") as factory:
                factory.return_value.open.return_value = response
                BailianClient("key", "https://example.invalid/v1", model).plan(
                    "抓圆柱", scene(object_at()), b"jpeg")
                body = json.loads(factory.return_value.open.call_args[0][0].data)
                self.assertEqual(body["model"], model)
                if model == "deepseek-v4.1-flash":
                    self.assertIs(body["enable_thinking"], False)
                else:
                    self.assertNotIn("enable_thinking", body)

    def test_truncated_model_reply_is_rejected(self):
        response = unittest.mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({"choices": [{
            "finish_reason": "length", "message": {"content": json.dumps(plan("o1"))}}]}).encode()
        with patch("vlm_client.urllib.request.build_opener") as factory:
            factory.return_value.open.return_value = response
            with self.assertRaises(VlmError):
                BailianClient("key", "https://example.invalid/v1", "model").plan(
                    "抓取", scene(object_at()), b"jpeg")

    def test_configuration_requires_https_and_explicit_model(self):
        for url in ("http://example.invalid", "", "https://user:pass@example.invalid",
                    "https://example.invalid/v1?key=secret"):
            with self.assertRaises(VlmError):
                BailianClient("key", url, "model")
        with patch.dict("os.environ", {}, clear=True), self.assertRaises(VlmError):
            BailianClient.from_env()


class SceneTests(unittest.TestCase):
    def test_same_frame_all_objects_with_block_reasons_and_jpeg(self):
        frame = np.zeros((120, 240, 3), np.uint8)
        green = cv2.cvtColor(np.uint8([[[76, 160, 160]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[50:100, 50:100] = green
        targets = [object_at(), object_at("o2", "cone", 180)]
        stamp = types.SimpleNamespace(sec=12, nanosec=34)
        result = build_scene(targets, frame, stamp, 3, lambda t: ((80.0, 80.0), None))
        self.assertEqual(len(result["objects"]), 2)
        self.assertTrue(result["objects"][0]["pickable"])
        self.assertFalse(result["objects"][1]["pickable"])
        self.assertEqual(result["enabled_colors"], ["green"])
        self.assertEqual(result["scene_id"], 3)
        jpeg = encode_scene_image(frame, result)
        self.assertIsNotNone(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))


class Message:
    def __init__(self, data=None):
        self.data = data


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class FakeNode:
    overrides = {}

    def __init__(self, name):
        self.params = {}
        self.logger = unittest.mock.MagicMock()

    def declare_parameter(self, name, value):
        self.params[name] = self.overrides.get(name, value)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.params[name])

    def get_logger(self):
        return self.logger

    def create_publisher(self, *args):
        return Publisher()

    def create_subscription(self, *args):
        pass

    def create_timer(self, *args):
        pass

    def create_service(self, *args):
        pass


def import_node_with_ros_stubs():
    modules = {}
    for name in ("rclpy", "rclpy.node", "rclpy.qos", "sensor_msgs", "sensor_msgs.msg",
                 "std_msgs", "std_msgs.msg", "std_srvs", "std_srvs.srv", "ai_msgs", "ai_msgs.msg"):
        modules[name] = types.ModuleType(name)
    modules["rclpy.node"].Node = FakeNode
    modules["rclpy.qos"].QoSProfile = lambda **kwargs: kwargs
    modules["rclpy.qos"].ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=1)
    modules["rclpy.qos"].HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
    modules["sensor_msgs.msg"].CompressedImage = Message
    modules["std_msgs.msg"].String = Message
    modules["std_msgs.msg"].Bool = Message
    modules["std_srvs.srv"].Trigger = Message
    modules["ai_msgs.msg"].PerceptionTargets = Message
    with patch.dict(sys.modules, modules):
        return importlib.import_module("sort_vision_node")


class NodeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = import_node_with_ros_stubs()

    def setUp(self):
        self.patches = []
        for name, value in {
                "PUBLISH_DEBUG_IMAGE": False, "SORT_COOLDOWN_S": 0.0,
                "BLANK_AFTER_DONE_S": 0.0, "YOLO_INFER_PERIOD_S": 0.0,
                "GRASP_REFINE": False}.items():
            self.start_patch(patch.object(C, name, value))
        self.start_patch(patch.object(self.module.hand_eye, "is_calibrated", return_value=True))
        self.start_patch(patch.object(self.module.camera_model, "check_point", return_value=("ok", "")))
        self.start_patch(patch.object(self.module.camera_model, "undistort_point", side_effect=lambda x, y: (x, y)))
        self.start_patch(patch.object(self.module, "pixel_to_robot", side_effect=lambda x, y: (x, y, 0)))
        self.detector = unittest.mock.MagicMock()
        from yolov8_bpu import Detection
        self.detector.detect.return_value = [
            Detection(65, 65, 95, 95, 0.75, 5, "cylinder"),
            Detection(145, 65, 175, 95, 0.99, 6, "hemisphere")]
        self.start_patch(patch.object(self.module, "Yolov8Bpu", return_value=self.detector))
        self.sent = []
        self.comm = unittest.mock.MagicMock()
        self.comm.poll_err.return_value = False
        self.comm.poll_done.return_value = False
        self.comm.poll_position_f.return_value = None
        self.comm.link_state.return_value = "ok"

        def init_serial(node):
            node.serial_ok = True
            node.homed = True
            node.comm = self.comm
            node.serial_worker = types.SimpleNamespace(submit=self.submit)

        self.start_patch(patch.object(self.module.SortVisionNode, "_init_serial", init_serial))
        frame = np.zeros((480, 640, 3), np.uint8)
        green = cv2.cvtColor(np.uint8([[[76, 160, 160]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[60:100, 60:100] = green
        frame[60:100, 140:180] = green
        self.jpeg = cv2.imencode(".jpg", frame)[1].tobytes()
        self.sequence = 0

    def start_patch(self, patcher):
        self.patches.append(patcher)
        return patcher.start()

    def tearDown(self):
        for patcher in reversed(self.patches):
            patcher.stop()

    def submit(self, *args):
        self.sent.append(args)
        return True

    def make_node(self, task_mode=True, execute=True):
        FakeNode.overrides = {"task_mode": task_mode, "task_execute": execute,
                              "serial_sim": False}
        node = self.module.SortVisionNode()
        if node.tasks:
            node.tasks.client_factory = lambda: FakeClient(plan("o1", "o2"))
        return node

    def frame(self, node):
        self.sequence += 1
        msg = Message(self.jpeg)
        msg.header = types.SimpleNamespace(stamp=types.SimpleNamespace(sec=self.sequence, nanosec=0))
        node.on_image(msg)

    def issue(self, node):
        self.frame(node)
        node.on_task_instruction(Message("先抓绿色圆柱，再抓绿色球"))
        node.tasks.worker.join(2)
        node.tasks.poll()

    def test_real_image_entry_executes_language_order_then_stops(self):
        node = self.make_node()
        self.issue(node)
        self.assertEqual(self.sent, [])
        self.frame(node)
        self.frame(node)
        self.assertEqual([item[0] for item in self.sent], ["cylinder"])
        self.assertEqual(node.tasks.state, "EXECUTING")
        self.frame(node)
        self.assertEqual(len(self.sent), 1)
        node.grab_start = time.time() - 2
        self.comm.poll_done.return_value = True
        node.on_grab_watchdog()
        self.comm.poll_done.return_value = False
        self.frame(node)
        self.frame(node)
        self.assertEqual([item[0] for item in self.sent], ["cylinder", "hemisphere"])
        node.grab_start = time.time() - 2
        self.comm.poll_done.return_value = True
        node.on_grab_watchdog()
        self.frame(node)
        self.frame(node)
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(node.tasks.state, "DONE_UNVERIFIED")

    def test_preview_and_idle_never_send(self):
        node = self.make_node(execute=False)
        self.issue(node)
        self.frame(node)
        self.frame(node)
        self.assertEqual(self.sent, [])
        self.assertEqual(node.tasks.state, "PREVIEW")

    def test_cancel_preserves_inflight_busy_until_done(self):
        node = self.make_node()
        self.issue(node)
        self.frame(node)
        self.frame(node)
        self.assertTrue(node.busy)
        node.on_reset(Message(True))
        self.assertTrue(node.busy)
        node.on_start(Message(True))
        self.assertTrue(node.busy)
        node.on_task_instruction(Message("新任务"))
        self.assertIn("request_rejected", json.loads(node.pub_task.messages[-1].data))
        node.grab_start = time.time() - 2
        self.comm.poll_done.return_value = True
        node.on_grab_watchdog()
        self.assertFalse(node.busy)
        self.frame(node)
        self.frame(node)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(node.tasks.state, "CANCELLED")

    def test_legacy_mode_keeps_confidence_selection(self):
        node = self.make_node(task_mode=False, execute=False)
        self.frame(node)
        self.frame(node)
        self.assertEqual([item[0] for item in self.sent], ["hemisphere"])

    def test_calibration_gate_still_blocks_language_action(self):
        node = self.make_node()
        self.issue(node)
        with patch.object(self.module.hand_eye, "is_calibrated", return_value=False):
            self.frame(node)
            self.frame(node)
        self.assertEqual(self.sent, [])

    def test_queue_failure_pauses_task_without_advancing(self):
        node = self.make_node()
        node.serial_worker.submit = lambda *args: False
        self.issue(node)
        self.frame(node)
        self.frame(node)
        node.tasks.poll()
        self.assertEqual(node.tasks.state, "PAUSED")
        self.assertEqual(node.tasks.step_index, 0)


if __name__ == "__main__":
    unittest.main()
