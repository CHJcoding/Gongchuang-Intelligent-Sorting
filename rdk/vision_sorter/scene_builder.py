"""同帧图像和检测结果生成完整场景，供任务规划与重新定位使用。"""
import math

import cv2

import config as C
from color_classifier import classify_color


def build_scene(targets, frame, stamp, sequence, assess_target):
    objects = []
    height, width = frame.shape[:2]
    for index, target in enumerate(targets, 1):
        x1, y1, x2, y2 = target["bbox"]
        roi = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
        color, confidence = classify_color(roi)
        xy, reason = assess_target(target)
        if xy is not None and not all(math.isfinite(v) for v in xy):
            xy, reason = None, "invalid_coordinates"
        if color is None or confidence < C.COLOR_MIN_CONF:
            reason = "color_unreliable"
        if color in getattr(C, "COLOR_DISABLED", set()):
            reason = "color_disabled"
        objects.append({
            "id": "o%d" % index, "shape": target["shape"],
            "shape_cn": C.SHAPE_NAMES_CN.get(target["shape"], target["shape"]),
            "color": color, "color_conf": confidence, "conf": target["conf"],
            "bbox": list(target["bbox"]),
            "pixel": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
            "robot_xy_mm": list(xy) if xy is not None else None,
            "pickable": reason is None, "blocked_reason": reason,
        })
    return {"scene_id": int(sequence),
            "stamp": "%d.%09d" % (stamp.sec, stamp.nanosec),
            "image_size": [width, height], "coordinate_frame": "image_xy",
            "enabled_colors": sorted(set(C.COLOR_IDS) - set(C.COLOR_DISABLED)),
            "capabilities": ["pick_sort"], "objects": objects}


def encode_scene_image(frame, scene):
    image = frame.copy()
    for obj in scene["objects"]:
        x1, y1, x2, y2 = obj["bbox"]
        color = (0, 220, 0) if obj["pickable"] else (0, 0, 220)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
        cv2.putText(image, obj["id"], (max(0, x1), max(15, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("场景图像编码失败")
    return encoded.tobytes()
