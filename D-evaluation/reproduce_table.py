"""复算课程报告第 3.2 节主表。Python 3.9+，只读，无网络请求。

在解压后的 D-evaluation 目录运行 python reproduce_table.py。
原始记录覆盖 40 题。按报告的规则排除 P19、P39 后，再比较两种方法。
"""
from pathlib import Path
from collections import Counter
import csv
import sys

ROOT = Path(__file__).resolve().parent / "results"
EXCLUDED = {"p19", "p39"}
ALL = {f"p{i:02}" for i in range(1, 41)}
LABELS = {"public": "公开基线《一致性检查》", "c032": "本组写作 Skill v0.3.2"}


def check(condition, note):
    if not condition:
        raise ValueError(note)


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check(all(x["case"] in ALL and x["method"] in LABELS for x in rows), name + " 的题号或组别不符合预期")
    return rows


def calculate():
    items = read("anonymous_item_ratings")
    timings = read("case_timings")
    events = read("event_checks")
    scores = read("case_statistics")
    check(
        len(items) == len({(x["case"], x["method"], x["item"]) for x in items}) == 478,
        "原始判定有缺失或重复",
    )
    check({x["case"] for x in items if x["status"] == "待核"} == EXCLUDED, "待核题号与报告不符")
    for table in [timings, scores]:
        check(
            len(table) == 80
            and {(x["case"], x["method"]) for x in table}
            == {(c, m) for c in ALL for m in LABELS},
            "作答记录不完整",
        )
    check(
        len(events)
        == len({(x["case"], x["method"], x["review"], x["kind"], x["id"]) for x in events}),
        "事件记录重复",
    )
    groups = {}
    for arm, name in LABELS.items():

        def eligible(table):
            return [r for r in table if r["method"] == arm and r["case"] not in EXCLUDED]

        judged, time, marks, by_case = map(eligible, [items, timings, events, scores])
        check(len(judged) == 228 and len(time) == 38, "筛选后数量与报告不符")
        counts = Counter((x["kind"], x["status"]) for x in judged)

        def passed(k):
            return counts[k, "通过"]

        def total(k):
            return sum(x["kind"] == k for x in judged)

        def both(x):
            return all(
                x["semantic_" + i] == "correct" and x["coverage_" + i] == "complete"
                for i in ["1", "2"]
            )

        check(all((x["status"] == "通过") == both(x) for x in judged), "两轮判定与最终状态不一致")

        def rounds(k):
            return [
                sum(x["review"] == rev and x["kind"] == k for x in marks)
                for rev in ("primary", "secondary")
            ]

        new = [
            {
                (x["case"], x["id"])
                for x in marks
                if x["review"] == rev and x["kind"] == "new_error"
            }
            for rev in ("primary", "secondary")
        ]
        check(new[0] == new[1], "两轮新增错误记录不一致，请分别检查")

        def subtotal(table, k):
            return sum(int(x[k]) for x in table)

        fp = rounds("false_positive")
        ne = rounds("new_error")
        check(
            fp == [subtotal(by_case, k) for k in ("fp_1", "fp_2")]
            and ne == [subtotal(by_case, k) for k in ("new_1", "new_2")],
            "事件计数与逐题表不一致",
        )
        repair, correct = total("REPAIR"), passed("REPAIR")
        missed = counts["REPAIR", "未通过"]
        check(
            correct == subtotal(by_case, "fixed")
            and missed == subtotal(by_case, "missed")
            and correct + missed == repair,
            "修正数核对失败",
        )
        check(
            repair == len({(x["case"], x["item"]) for x in judged if x["kind"] == "REPAIR"}),
            "同一错误被重复计入",
        )
        n = len(time)
        done, manual, compiled = (
            subtotal(time, "completed"),
            subtotal(time, "manual_changes"),
            sum(x["compile"] == "pass" for x in time),
        )
        check(
            (total("KEEP"), passed("KEEP"))
            == (subtotal(by_case, "keep"), subtotal(by_case, "kept")),
            "事实保留数与逐题统计不一致",
        )
        check(repair == subtotal(by_case, "errors"), "错误总数与逐题统计不一致")
        check(
            all(
                x["completed"] in ("0", "1") and x["compile"] in ("pass", "fail") for x in time
            ),
            "作答或编译记录不完整",
        )
        percent = f"{100*correct/repair:.1f}".removesuffix(".0")
        groups[name] = [
            f"可修正错误总数　{repair} 项",
            f"正确修正数与修正率　{correct}/{repair}（{percent}%）",
            f"漏改 {missed} 项，误报首轮 {fp[0]} 项、次轮 {fp[1]} 项，新增错误 {len(new[0])} 项",
            f"任务完成 {done}/{n}（{done/n:.0%}），手动改稿 {manual} 次",
            f'指定事实保留 {passed("KEEP")}/{total("KEEP")} 项，编译通过 {compiled}/{n} 份',
        ]
    return groups


if __name__ == "__main__":
    try:
        result = calculate()
        print("第 3.2 节　核对 40 份稿件。两组均排除 P19、P39，统计其余 38 份。")
        for label, lines in result.items():
            print("\n" + label)
            for i, line in enumerate(lines, 1):
                print(f"{i}. {line}")
        print("\n两轮误报数不相加。P09 的漏改与新增错误源于同一次误删，修正率只扣一次。")
    except (ValueError, KeyError, OSError) as exc:
        sys.exit("核对未通过。请完整解压项目，保留 D-evaluation 下的 results 目录。\n" + str(exc))
