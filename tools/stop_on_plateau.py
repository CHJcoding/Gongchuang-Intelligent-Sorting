# -*- coding: utf-8 -*-
"""训练监护：连续 N 轮精度不涨就停掉训练（等价于 patience=N，但不用改训练脚本）。

为什么需要它：ultralytics 的 patience 是脚本里的参数，PyCharm 里直接点 Run 时
往往写成 0（=关闭早停），于是一个 80 轮的训练会在第 17 轮就见顶，然后白跑 60 多轮。
这个工具从外面盯 results.csv，判定标准与 ultralytics 一致：

    fitness = 0.1 * mAP50 + 0.9 * mAP50-95
    (当前 epoch - 最好 epoch) >= N  →  停

用法：
    python tools/stop_on_plateau.py                    # 守着，默认 10 轮
    python tools/stop_on_plateau.py --flat 10 --interval 30
    python tools/stop_on_plateau.py --dry-run          # 只打印不杀进程
    python tools/stop_on_plateau.py --once             # 只看一眼当前状态就退出
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import re
import subprocess
import sys
import time

GC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(GC, "runs")
LOG = os.path.join(RUNS, "stop_on_plateau.log")
TRAIN_RE = re.compile(r"mytrain.*\.py|train.*\.py", re.I)


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    try:
        with io.open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def list_py_procs():
    """返回 [(pid, start_epoch, cmdline)]，只取 python.exe。用 CIM，不依赖 psutil。"""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.CreationDate)`t$($_.CommandLine)\" }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, timeout=60)
        txt = out.stdout.decode("utf-8", "replace")
    except Exception as e:
        log("查进程失败：%s" % e)
        return []
    res = []
    for ln in txt.splitlines():
        parts = ln.split("\t", 2)
        if len(parts) != 3:
            continue
        pid_s, date_s, cmd = parts
        try:
            pid = int(pid_s.strip())
        except ValueError:
            continue
        res.append((pid, _dmtf_to_epoch(date_s.strip()), cmd.strip()))
    return res


def _dmtf_to_epoch(s):
    """CIM 的 CreationDate 形如 20261128061552.000000+480 → epoch 秒；解析失败返回 0。"""
    m = re.match(r"(\d{14})", s or "")
    if not m:
        return 0.0
    try:
        return time.mktime(time.strptime(m.group(1), "%Y%m%d%H%M%S"))
    except Exception:
        return 0.0


def find_trainer():
    """找真正的训练主进程（排除 multiprocessing 的 spawn 子进程）。

    返回 (pid, start_epoch, cmdline)；没有则 (None, 0, "")。
    """
    for pid, start, cmd in list_py_procs():
        if "spawn_main" in cmd or "multiprocessing" in cmd:
            continue
        if TRAIN_RE.search(cmd) or "ultralytics" in cmd.lower():
            return pid, start, cmd
    return None, 0.0, ""


def newest_results(runs_dir):
    """最近被写入的 results.csv（= 正在跑的那次），返回 (path, mtime) 或 (None, 0)。"""
    best, best_t = None, 0.0
    try:
        for name in os.listdir(runs_dir):
            p = os.path.join(runs_dir, name, "results.csv")
            if os.path.isfile(p):
                t = os.path.getmtime(p)
                if t > best_t:
                    best, best_t = p, t
    except FileNotFoundError:
        return None, 0.0
    return best, best_t


def read_curve(path):
    """[(epoch, fitness, mAP50, mAP50_95)]，按 epoch 升序。"""
    rows = []
    try:
        with io.open(path, "r", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                try:
                    ep = int(float(r["epoch"]))
                    m50 = float(r["metrics/mAP50(B)"])
                    m95 = float(r["metrics/mAP50-95(B)"])
                except (KeyError, ValueError, TypeError):
                    continue
                rows.append((ep, 0.1 * m50 + 0.9 * m95, m50, m95))
    except FileNotFoundError:
        return []
    rows.sort(key=lambda t: t[0])
    return rows


def analyze(rows):
    """返回 dict：cur / best_epoch / best_fit / streak / improving。"""
    if not rows:
        return None
    best = max(rows, key=lambda t: t[1])
    cur = rows[-1]
    return {"cur": cur[0], "cur_fit": cur[1], "best_epoch": best[0],
            "best_fit": best[1], "streak": cur[0] - best[0],
            "m50": cur[2], "m95": cur[3]}


def kill_tree(pid):
    try:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                       capture_output=True, timeout=60)
        return True
    except Exception as e:
        log("taskkill 失败：%s" % e)
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description="精度不涨就停训练")
    ap.add_argument("--runs-dir", default=RUNS)
    ap.add_argument("--flat", type=int, default=10, help="连续多少轮不涨就停（默认 10）")
    ap.add_argument("--min-epochs", type=int, default=6, help="至少跑这么多轮才判（默认 6）")
    ap.add_argument("--interval", type=float, default=30.0, help="轮询间隔秒")
    ap.add_argument("--stale-min", type=float, default=25.0,
                    help="results.csv 超过这么多分钟没更新就认为训练已结束（0=不管）")
    ap.add_argument("--max-csv-age-min", type=float, default=10.0,
                    help="results.csv 比这更旧 = 不是当前训练写的，绝不动手（默认 10 分钟）")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不杀进程")
    ap.add_argument("--once", action="store_true", help="只看一眼状态就退出（永不杀进程）")
    args = ap.parse_args(argv)

    log("=" * 60)
    log("启动监护：flat=%d 轮  min_epochs=%d  interval=%.0fs  dry_run=%s"
        % (args.flat, args.min_epochs, args.interval, args.dry_run))

    last_key = None
    while True:
        pid, pstart, cmd = find_trainer()
        path, mt = newest_results(args.runs_dir)
        rows = read_curve(path) if path else []
        st = analyze(rows)

        if st is None:
            log("还没看到 results.csv（训练可能刚启动）")
        else:
            run = os.path.basename(os.path.dirname(path))
            key = (run, st["cur"], st["best_epoch"])
            if key != last_key:
                last_key = key
                log("%s | epoch %d | mAP50 %.4f mAP50-95 %.4f fitness %.4f | "
                    "最佳 epoch %d (%.4f) | 已平 %d 轮"
                    % (run, st["cur"], st["m50"], st["m95"], st["cur_fit"],
                       st["best_epoch"], st["best_fit"], st["streak"]))

            age_min = (time.time() - mt) / 60.0 if mt else 999.0
            stale = args.stale_min > 0 and age_min > args.stale_min
            if stale and pid is None:
                log("训练进程已退出且 %.0f 分钟无新数据 → 监护结束" % age_min)
                return 0

            # —— 安全闸：只有「这份 csv 正在被这个进程写」才允许动手 ——
            live = True
            if pid is None:
                live, why = False, "没有训练进程"
            elif age_min > args.max_csv_age_min:
                live, why = False, ("results.csv 已 %.0f 分钟没更新（>%.0f），"
                                    "不是这个进程写的" % (age_min, args.max_csv_age_min))
            elif pstart > 0 and mt < pstart - 60:
                live, why = False, "results.csv 比进程启动还早，属于上一个 run"
            else:
                why = ""

            if st["cur"] + 1 >= args.min_epochs and st["streak"] >= args.flat:
                if not live:
                    if key == last_key:
                        log("已平 %d 轮但不动手：%s（旧 run 的曲线不算数）"
                            % (st["streak"], why))
                else:
                    log("判定：最佳 epoch %d，此后 %d 轮未提升（>=%d）→ 停止训练"
                        % (st["best_epoch"], st["streak"], args.flat))
                    if args.once or args.dry_run:
                        log("[%s] 本该杀掉 PID %d（%s）"
                            % ("once" if args.once else "dry-run", pid, cmd[:90]))
                        return 0
                    log("杀掉训练进程树 PID %d…" % pid)
                    kill_tree(pid)
                    time.sleep(3)
                    alive = any(p == pid for p, _s, _c in list_py_procs())
                    log("已停止（存活=%s）。最佳权重：%s"
                        % (alive, os.path.join(os.path.dirname(path), "weights", "best.pt")))
                    return 0

        if args.once:
            log("--once：退出（不杀进程）")
            return 0
        time.sleep(max(5.0, args.interval))


if __name__ == "__main__":
    sys.exit(main())