# -*- coding: utf-8 -*-
"""把 plan_pc_h7 下的 .bat 全部转成 CRLF + GBK 兼容写法（Windows cmd 只认 CRLF）。

LF 结尾的 bat 在 cmd 里会被当成一整行，双击毫无反应——就是这个原因。
"""
import glob
import io
import os

FILES = glob.glob(r"C:\Users\34559\Desktop\GC\plan_pc_h7\*.bat")
for p in FILES:
    raw = io.open(p, "rb").read()
    text = raw.decode("utf-8-sig")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 统一成 CRLF
    out = text.replace("\n", "\r\n")
    # 用 GBK 写：cmd 默认代码页是 936，中文才不乱码
    try:
        data = out.encode("gbk")
        enc = "gbk"
    except UnicodeEncodeError:
        data = out.encode("utf-8")
        enc = "utf-8"
    io.open(p, "wb").write(data)
    print("%-24s %5d B  %s" % (os.path.basename(p), len(data), enc))
print("共处理 %d 个" % len(FILES))