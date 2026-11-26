"""语言任务状态机。云端工作线程只写队列，状态更新由 ROS 主线程调用。"""
import copy
import queue
import threading
import time
import uuid

from vlm_client import BailianClient, VlmError, validate_plan


class TaskManager:
    def __init__(self, publish, execute=False, client_factory=BailianClient.from_env,
                 clock=time.monotonic, max_move_px=30.0, scene_max_age=1.5,
                 target_wait_s=8.0, planning_timeout_s=35.0):
        self.publish = publish
        self.execute = execute
        self.client_factory = client_factory
        self.clock = clock
        self.max_move_px = max_move_px
        self.scene_max_age = scene_max_age
        self.target_wait_s = target_wait_s
        self.planning_timeout_s = planning_timeout_s
        self.results = queue.Queue()
        self.failures = queue.Queue()
        self.worker = None
        self.generation = 0
        self.task_id = None
        self.state = "IDLE"
        self.message = "等待语言指令"
        self.instruction = ""
        self.scene = None
        self.observed_at = 0.0
        self.requested_at = 0.0
        self.step_started_at = 0.0
        self.anchors = []
        self.step_index = 0
        self.selected = None
        self.after_scene = -1
        self.unverified_steps = 0

    def _set_state(self, state, message):
        self.state, self.message = state, message
        self.publish(self.snapshot())

    def snapshot(self):
        return {"task_id": self.task_id, "state": self.state,
                "message": self.message, "instruction": self.instruction,
                "execute": self.execute, "step_index": self.step_index,
                "total_steps": len(self.anchors),
                "unverified_steps": self.unverified_steps,
                "targets": copy.deepcopy(self.anchors)}

    def observe(self, scene):
        self.scene = scene
        self.observed_at = self.clock()

    def start(self, instruction, jpeg):
        self.poll()
        if self.state in ("PLANNING", "READY", "EXECUTING"):
            return False, "已有任务，请等待完成或先取消"
        if self.worker is not None and self.worker.is_alive():
            return False, "上次云端请求仍在结束，请稍后重试"
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 2000:
            return False, "指令应为 1 至 2000 个字符"
        if self.scene is None or self.clock() - self.observed_at > self.scene_max_age:
            return False, "没有新鲜场景，请检查相机和检测节点"
        if not jpeg:
            return False, "缺少当前场景图像"
        if len(self.scene["objects"]) > 64:
            return False, "场景超过 64 个检测目标，请减少物体或排查误检"
        self.generation += 1
        generation = self.generation
        self.task_id = uuid.uuid4().hex
        self.instruction = instruction.strip()
        self.anchors = []
        self.step_index = 0
        self.selected = None
        self.after_scene = -1
        self.unverified_steps = 0
        self.requested_at = self.clock()
        scene = copy.deepcopy(self.scene)
        self._set_state("PLANNING", "正在调用百炼理解当前场景")
        self.worker = threading.Thread(
            target=self._request, args=(generation, self.instruction, scene, jpeg), daemon=True)
        self.worker.start()
        return True, "任务已接收"

    def _request(self, generation, instruction, scene, jpeg):
        try:
            plan = self.client_factory().plan(instruction, scene, jpeg)
            plan = validate_plan(plan, scene)
            self.results.put((generation, scene, plan, None))
        except VlmError as exc:
            self.results.put((generation, scene, None, str(exc)))
        except Exception:
            # 不把第三方异常正文打到日志，防止认证头或图像被意外回显。
            self.results.put((generation, scene, None, "模型调用异常，请检查配置和服务"))

    def report_failure(self, reason):
        """可从串口线程调用，不直接改任务状态。"""
        self.failures.put(reason)

    def poll(self):
        while True:
            try:
                reason = self.failures.get_nowait()
            except queue.Empty:
                break
            if self.state in ("PLANNING", "READY", "EXECUTING"):
                self.pause("执行异常：" + reason)
        if self.state == "PLANNING" and self.clock() - self.requested_at > self.planning_timeout_s:
            self.pause("规划超时，请重新提交指令")
        while True:
            try:
                generation, scene, plan, error = self.results.get_nowait()
            except queue.Empty:
                break
            if generation != self.generation or self.state != "PLANNING":
                continue
            if error:
                self._set_state("ERROR", error)
                continue
            if plan["status"] != "ready":
                self._set_state(plan["status"].upper(), plan["message"])
                continue
            by_id = {obj["id"]: obj for obj in scene["objects"]}
            self.anchors = [copy.deepcopy(by_id[key]) for key in plan["object_ids"]]
            self.step_started_at = self.clock()
            self._set_state("READY" if self.execute else "PREVIEW", plan["message"])
        if self.state == "READY":
            if self.clock() - self.observed_at > self.scene_max_age:
                self.pause("相机或检测场景已过期，请检查后重新提交")
            elif self.clock() - self.step_started_at > self.target_wait_s:
                self.pause("目标未能在限定时间内稳定匹配，请检查场景后重新提交")

    def select(self):
        self.poll()
        if self.state != "READY" or self.scene["scene_id"] <= self.after_scene:
            return None
        anchor = self.anchors[self.step_index]
        matches = []
        for obj in self.scene["objects"]:
            if obj["shape"] != anchor["shape"] or obj["color"] != anchor["color"]:
                continue
            dx = obj["pixel"][0] - anchor["pixel"][0]
            dy = obj["pixel"][1] - anchor["pixel"][1]
            if dx * dx + dy * dy <= self.max_move_px ** 2:
                matches.append(obj)
        if len(matches) > 1:
            self.pause("目标附近存在多个同类物体，无法确定身份，请分开后重新提交")
            return None
        if not matches or not matches[0]["pickable"]:
            self.selected = None
            return None
        self.selected = matches[0]
        return self.selected

    def mark_sent(self):
        if self.state != "READY" or self.selected is None:
            raise RuntimeError("任务尚未选定可执行目标")
        self._set_state("EXECUTING", "等待 STM32 完成第 %d 步" % (self.step_index + 1))

    def completed(self, reason, status=None):
        if self.state != "EXECUTING":
            return
        if reason != "DONE" or status not in (None, 0):
            self.pause("控制器未确认本步正常完成，原因=%s 状态=%s" % (reason, status))
            return
        # 单字节 OK 表示控制流程结束，记录为待验证，避免标成抓取成功样本。
        if status is None:
            self.unverified_steps += 1
        self.after_scene = self.scene["scene_id"]
        self.selected = None
        self.step_index += 1
        if self.step_index == len(self.anchors):
            label = "DONE_UNVERIFIED" if self.unverified_steps else "DONE_REPORTED"
            self._set_state(label, "全部控制步骤已结束；物体最终位置待视觉验证")
        else:
            self.step_started_at = self.clock()
            self._set_state("READY", "等待新画面匹配下一目标")

    def pause(self, message):
        self.generation += 1
        self.selected = None
        self._set_state("PAUSED", message)

    def cancel(self):
        self.generation += 1
        self.selected = None
        self._set_state("CANCELLED", "后续步骤已取消；已下发动作由控制器完成")
