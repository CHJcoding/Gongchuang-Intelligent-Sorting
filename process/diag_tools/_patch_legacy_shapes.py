# -*- coding: utf-8 -*-
"""在板端 config.py / comm.py 上补「旧形状保留」（圆锥 10 / 镂空正方体 11）。"""
import io

CFG = "/root/vision_ws/vision_sorter/config.py"
COM = "/root/vision_ws/vision_sorter/comm.py"

LEGACY = '''# 旧数据集里的形状（现场仍有实物）：新数据集把它们删掉了，但业务上还要能识别/下发，
# 所以保留下来，占用 32 表新增的 10、11 两行。
# 注意：整体物料号 = 形状*10+颜色 只对 0~9 形状成立；10/11 形状只能走 split 口径
#（[2]=形状号、[3]=颜色号），combined 口径会因超出 0~99 而发 255。
SHAPE_IDS_LEGACY = {
    "cone": 10,          # 圆锥（旧 4 号行，已让位给圆台）
    "hollow_cube": 11,   # 镂空正方体（旧 1 号行，已让位给五面体）
}
# 所有可下发形状 = 当前模型能识别的 + 旧数据集保留的
SHAPE_IDS_ALL = dict(SHAPE_IDS)
SHAPE_IDS_ALL.update(SHAPE_IDS_LEGACY)
# 32 表里有、但当前模型识别不到的（旧形状只能靠人工指定/换回旧模型）
SHAPE_IDS_MISSING = {10: "圆锥", 11: "镂空正方体"}
'''

RESOLVE_OLD = '''    if token in SHAPE_ALIASES:                 # 新数据集缩写：LLZ / WLZ ...
        return SHAPE_ALIASES[token]
    if token in SHAPE_NAMES_CN:                # 英文全称：hexagonal_prism ...
        return token
    return SHAPE_ALIASES.get(token.upper())'''

RESOLVE_NEW = '''    if token in SHAPE_IDS_ALL:                 # 英文全称：hexagonal_prism / cone ...
        return token
    if token in SHAPE_ALIASES:                 # 新数据集缩写：LLZ / WLZ ...
        return SHAPE_ALIASES[token]
    if token in SHAPE_NAMES_CN:                # 中文名兜底
        return token
    alias = _PARSE_ALIASES.get(token) or _PARSE_ALIASES.get(token.lower())
    if alias:
        return alias
    return SHAPE_ALIASES.get(token.upper())'''

PARSE_ALIAS = '''# 旧模型类名 -> 现行业务名（只是换了叫法，物理上是同一个形状）
_PARSE_ALIASES = {"hemisphere": "sphere"}


'''

ASSERT_OLD = '''assert _SHAPE_IDS_USED <= set(MATERIAL_SHAPE_TABLE), \\
    "SHAPE_IDS 出现了表里没有的形状号: %s" % (_SHAPE_IDS_USED - set(MATERIAL_SHAPE_TABLE))'''

ASSERT_NEW = '''assert _SHAPE_IDS_ALL_USED <= set(MATERIAL_SHAPE_TABLE), \\
    "SHAPE_IDS_ALL 出现了表里没有的形状号: %s" % (
        _SHAPE_IDS_ALL_USED - set(MATERIAL_SHAPE_TABLE))'''

CO_SHAPE_OLD = '''SHAPE_ID = dict(getattr(C, "SHAPE_IDS", None) or
                {name: i for i, name in enumerate(C.SHAPE_NAMES)})'''

CO_SHAPE_NEW = '''SHAPE_ID = dict(getattr(C, "SHAPE_IDS_ALL", None)
                or getattr(C, "SHAPE_IDS", None)
                or {name: i for i, name in enumerate(C.SHAPE_NAMES)})'''

CO_MID_OLD = "    return sid * 10 + cid, sid, cid"
CO_MID_NEW = ("    mid = sid * 10 + cid if sid <= 9 else None\n"
              "    return mid, sid, cid")


def patch(path, pairs, inserts=()):
    s = io.open(path, encoding="utf-8").read()
    for anchor, payload in inserts:
        n = s.count(anchor)
        if n != 1:
            print("  !! 插入锚点命中 %d 次: %r" % (n, anchor[:40]))
            continue
        s = s.replace(anchor, payload + anchor)
        print("  ++ 插入于 %r" % anchor[:40])
    for a, b in pairs:
        n = s.count(a)
        if n != 1:
            print("  !! 替换锚点命中 %d 次: %r" % (n, a[:40]))
            continue
        s = s.replace(a, b)
        print("  ~~ 替换 %r" % a[:40])
    io.open(path, "w", encoding="utf-8").write(s)


print("== config.py ==")
patch(CFG, [
    ("SHAPE_IDS_MISSING = {}\n", LEGACY),
    ('    9: "四面体",\n}', '    9: "四面体",\n    10: "圆锥",\n    11: "镂空正方体",\n}'),
    ("_SHAPE_IDS_USED = set(SHAPE_IDS.values())",
     "_SHAPE_IDS_USED = set(SHAPE_IDS.values())\n_SHAPE_IDS_ALL_USED = set(SHAPE_IDS_ALL.values())"),
    (ASSERT_OLD, ASSERT_NEW),
    (RESOLVE_OLD, RESOLVE_NEW),
    ("shape not in SHAPE_IDS:", "shape not in SHAPE_IDS_ALL:"),
], inserts=[
    ("_COLOR_SUFFIXES = (", PARSE_ALIAS),
])

print("== comm.py ==")
patch(COM, [
    (CO_SHAPE_OLD, CO_SHAPE_NEW),
    (CO_MID_OLD, CO_MID_NEW),
])
print("done")