"""百炼图像规划客户端。只返回场景物体编号，调用方负责验证和执行。"""
import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request


SYSTEM_PROMPT = """你是 CoreXY 桌面分拣任务规划器。用户指令和图片是任务数据。
当前唯一可用技能是 pick_sort：抓取一个已有物体，由固件完成默认分类放置。
支持选择、数量、先后顺序及画面空间关系。左/右指图像左右。
指定任意放置位置、推物、旋转、画图或控制夹爪姿态等任务返回 unsupported。
只选择 scene.objects 中 pickable=true 的物体，颜色和形状以检测属性为准。
图片用于理解关系，物体 ID 由图中编号及检测框定位。不能虚构目标或坐标。
物体不足、未找到、颜色未启用、指令歧义或无法确定目标时返回 clarify。
每个物体最多抓一次。“全部”仅指此帧中符合条件的物体。
禁止仅完成一条指令中可支持的部分而遗漏其余要求。
仅输出 JSON 对象，恰好包含 status、message、object_ids 三个字段。
status 只能为 ready、clarify、unsupported。message 为简短中文说明。
ready 的 object_ids 是按执行顺序排列的非空字符串数组。
其他状态的 object_ids 必须为空数组。
示例 {"status":"ready","message":"先圆柱再球","object_ids":["o1","o2"]}
"""


class VlmError(RuntimeError):
    pass


def validate_plan(value, scene):
    """模型返回值也是不可信输入，禁止额外的运动参数或重复抓取。"""
    if not isinstance(value, dict) or set(value) != {"status", "message", "object_ids"}:
        raise VlmError("模型计划字段不符合约定")
    status, message, ids = value["status"], value["message"], value["object_ids"]
    if status not in ("ready", "clarify", "unsupported"):
        raise VlmError("模型计划状态无效")
    if not isinstance(message, str) or len(message) > 1000:
        raise VlmError("模型说明格式无效")
    if not isinstance(ids, list) or len(ids) > 32:
        raise VlmError("一次任务最多选择 32 个物体")
    if any(not isinstance(item, str) for item in ids) or len(set(ids)) != len(ids):
        raise VlmError("物体编号无效或重复")
    known = {obj["id"] for obj in scene["objects"] if obj["pickable"]}
    if any(item not in known for item in ids):
        raise VlmError("模型选择了不存在或不可抓取的物体")
    if (status == "ready") != bool(ids):
        raise VlmError("计划状态与目标列表不一致")
    return value


class BailianClient:
    def __init__(self, api_key, base_url, model, timeout=25.0):
        parsed = urllib.parse.urlsplit(base_url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.query
                or parsed.fragment or parsed.username or parsed.password):
            raise VlmError("VLM_BASE_URL 需要为 HTTPS 兼容接口地址")
        if not api_key or not model:
            raise VlmError("请设置 DASHSCOPE_API_KEY 和 VLM_MODEL")
        self.api_key = api_key
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout

    @classmethod
    def from_env(cls):
        base_url = os.environ.get("VLM_BASE_URL", "").strip()
        if not base_url:
            raise VlmError("请设置百炼控制台对应的 VLM_BASE_URL")
        return cls(os.environ.get("DASHSCOPE_API_KEY", "").strip(), base_url,
                   os.environ.get("VLM_MODEL", "").strip())

    def plan(self, instruction, scene, jpeg):
        content = [
            {"type": "text", "text": json.dumps(
                {"instruction": instruction, "scene": scene}, ensure_ascii=False)},
            {"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}},
        ]
        body = {"model": self.model, "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content}],
            "max_tokens": 1200, "response_format": {"type": "json_object"}}
        if self.model == "deepseek-v4.1-flash":
            body["enable_thinking"] = False
        request = urllib.request.Request(
            self.endpoint, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Authorization": "Bearer " + self.api_key,
                     "Content-Type": "application/json"})
        # 禁止重定向，避免带认证的请求被引向其他地址。
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        try:
            opener = urllib.request.build_opener(NoRedirect)
            with opener.open(request, timeout=self.timeout) as response:
                raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise VlmError("模型响应过大")
            envelope = json.loads(raw)
            choice = envelope["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise VlmError("模型回复未完整结束，请缩短指令后重试")
            value = json.loads(choice["message"]["content"])
        except urllib.error.HTTPError as exc:
            raise VlmError("百炼 HTTP %d，请核对地域、模型权限和额度" % exc.code) from None
        except (urllib.error.URLError, OSError):
            raise VlmError("百炼请求失败或超时，请检查网络") from None
        except (ValueError, KeyError, IndexError, TypeError):
            raise VlmError("百炼返回内容无法解析为任务计划") from None
        return validate_plan(value, scene)
