"""Replay R127 with strict fold-local target isolation across six folds.

Training sources overlap zero held-out components in their own fold. Stage 1
reads the shared judgments.json archive, where held-out items serve as sources
in other folds. Only the R90 real.json join waits for the Stage 1 digest lock.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "cepr_drift/workflow/03_diagnosis"
R84 = ARCHIVE / "batch_084_learned_research_scope/attachments"
R89 = ARCHIVE / "batch_089_source_withdrawal_lock/attachments"
R90 = ARCHIVE / "batch_090_source_withdrawal_test/attachments"
R117 = ARCHIVE / "batch_117_conditional_challenge_lock/attachments"
R119 = ARCHIVE / "batch_119_return_dependence_lock/attachments"
OUT = ROOT / "workflow/03_diagnosis/batch_009_r127_withdrawal_factorization/attachments"
DEFAULT_JSON = OUT / "factorization_results.json"
DEFAULT_MD = ROOT / "docs/cepr_drift/withdrawal_factorization_20261213.md"
DEFAULT_SHA = OUT / "outputs.sha256"

FROZEN = "cf3b246dc58a2d989c6f533a69009fbd63cfc87e19b9f1bd18da2c3537f4195c"
SCHEDULE = "ded9af7a9c1cf0607f068e3fcababf0e8a0cfef7f51374a67b12de426cc52c3b"
PREDICTIONS = "16eba3954d40bd0f679c55acd0ab2523ff5b21673ac81d66af38ea2c76014961"
VERDICTS = "7e8fb177d61bcb2439e7da6615ab0988e7cfcc2e1f1c650976227a1bd10c6e10"
SOURCE_MANIFEST = "cb2ac89600fdc9e9a32ac813dfeb2216c411d0e2a87ba3aa522d780717e78409"
SOURCE_READER = "aba6718119f43e364baee573bb603141d0b38df59c982951db5378bf6eece080"
STAGE1_SHA = "cfcb86898ce48f7916c89aeadb7a992e1c295271f03279101ba6729a4a57d984"

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.dont_write_bytecode = True


def encode(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def checked(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return raw


def verify_inputs() -> dict[str, str]:
    """Hash manifests before following any entry. R90 is deliberately deferred."""
    files: dict[str, str] = {}

    def verify(path: Path, expected: str) -> bytes:
        files[str(path.relative_to(ROOT))] = expected
        return checked(path, expected)

    manifest = verify(R117 / "frozen.sha256", FROZEN)
    for line in manifest.decode().splitlines():
        expected, name = line.split("  ", 1)
        # Two absolute historical names refer to the learner and its tests.
        path = Path(name)
        if path.is_absolute():
            path = ROOT / ("tests" if "tests" in path.parts else "") / "cepr_drift" / path.name
        else:
            path = R117 / path
        verify(path, expected)
    verify(R89 / "real_schedule.json", SCHEDULE)
    verify(R119 / "predictions.json", PREDICTIONS)
    verify(R89 / "real.py", SOURCE_READER)
    for line in verify(R84 / "struct_freeze.sha256", SOURCE_MANIFEST).decode().splitlines():
        expected, name = line.split("  ", 1)
        verify(ROOT / name, expected)
    return files


def inner_schedule(source: list[str], domains: dict[str, str],
                   comp: dict[str, str], patterns: dict[str, str]) -> dict:
    """R91 build/design, retaining R89's digest-sorted source order.

    Rebuild once before withdrawals. Within a fold, also block the entire
    inner held domain and any linked items before selecting four-slot paths.
    """
    inner = {}
    for held in sorted({domains[i] for i in source}):
        test = sorted(i for i in source if domains[i] == held)
        banned = {comp[i] for i in test}
        support = [i for i in source if comp[i] not in banned]
        if len({domains[i] for i in support}) != 4:
            raise ValueError("bad inner fold")
        for i in test:
            peers = [j for j in support if patterns[j] == patterns[i]]
            distinct: list[str] = []
            for j in peers:
                if all(comp[j] != comp[k] and domains[j] != domains[k] for k in distinct):
                    distinct.append(j)
            first, same = distinct[:2], []
            for j in first:
                match = next((k for k in peers if domains[j] == domains[k]
                              and all(comp[k] != comp[q] for q in first + same)), None)
                if match is not None:
                    same.append(match)
            blocks: dict[str, list[tuple[str, bool]]] = {}
            for key, group in (("prefix", first), ("local", same), ("external", distinct[2:4])):
                slots = [(j, True) for j in group]
                for j in support:
                    if len(slots) == 2:
                        break
                    if patterns[j] != patterns[i] and all(
                        comp[j] != comp[k] for k, _ in blocks.get("prefix", []) + slots
                    ):
                        slots.append((j, False))
                if len(slots) != 2:
                    raise ValueError("incomplete inner schedule")
                blocks[key] = slots
            inner[i] = blocks
    return inner


@dataclass(frozen=True)
class Lock:
    data: bytes
    sha256: str


def lock_decisions() -> Lock:
    if not __debug__:
        raise RuntimeError("frozen R89 source reader requires enabled assertions")
    anchors = verify_inputs()
    from cepr_drift import service_withdrawal_factorization as f

    plan = json.loads(checked(R89 / "real_schedule.json", SCHEDULE))
    # R89 reads all bytes of judgments.json but decodes only this fold's sources.
    # Avoid R91 and R117 imports because they would open R90 before the lock.
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True  # No __pycache__ in historical batches.
        old = runpy.run_path(str(R89 / "real.py"))
    finally:
        sys.dont_write_bytecode = previous
    domains, comp, patterns = old["projection"]()
    if (len(plan), len(comp), len(set(comp.values()))) != (6, 100, 95):
        raise ValueError("unexpected fold, case or component count")
    runs = {panel: {k: {} for k in f.REGIMES} for panel in f.PANELS}
    eligible = 0
    for fold, schedule in plan.items():
        targets = {i for i, d in domains.items() if d == fold}
        held = {comp[i] for i in targets}
        source = schedule["source"]
        allowed = {i for i in domains if comp[i] not in held}
        if set(schedule["cases"]) != targets or source != sorted(allowed, key=old["prior"].digest):
            raise ValueError("invalid outer source partition")
        eligible += len({comp[i] for i in source})
        inner = inner_schedule(source, domains, comp, patterns)
        for panel in f.PANELS:
            votes = {i: v for i, (v, _) in old["labels"](source, panel).items()}
            replay = f.replay_fold(inner, schedule["cases"], votes, comp)
            for regime in f.REGIMES:
                runs[panel][regime][fold] = replay[regime]
    joint = {p: {fold: f.sparse_joint(states) for fold, states in panel["joint"].items()}
             for p, panel in runs.items()}
    if encode(joint) != checked(R119 / "predictions.json", PREDICTIONS):
        raise ValueError("R119 sparse joint predictions differ")
    # Audit the dense expansion too, including masks absent from a fold.
    checks = Counter()
    for p, panel in runs.items():
        for fold, states in panel["joint"].items():
            archive = joint[p][fold]
            for mask, state in states.items():
                reference = archive[f.INTACT] | archive.get(mask, {})
                if {i: c.actions for i, c in state.cases.items()} != reference:
                    raise ValueError(f"R119 dense mismatch at {p}/{fold}/{mask}")
                checks["case_rows"] += len(reference)
                checks["arm_keys"] += sum(map(len, reference.values()))
                if mask != f.INTACT:
                    checks[p + "_sparse_deltas"] += len(archive.get(mask, {}))
    if eligible != 474 or checks["arm_keys"] != 288000:
        raise ValueError("incomplete joint audit")
    decisions, structure, changes, identities = {}, {}, {}, {}
    for p, panel in runs.items():
        decisions[p], structure[p] = {}, {}
        changes[p] = f.answer_changes(panel)
        # Each effective deletion has one fit shared by all applicable regimes.
        identities[p] = {
            fold: {mask: state.identities._asdict() for mask, state in states.items()
                   if mask == state.model}
            for fold, states in panel["joint"].items()}
        for regime, folds in panel.items():
            decisions[p][regime] = {fold: f.ledger(states) for fold, states in folds.items()}
            structure[p][regime] = {arm: f.structural(folds, arm) for arm in f.ARMS}
    audit = dict(checks, mismatches=0, eligible_per_panel=eligible,
                 sparse_sha256=digest(encode(joint)))
    data = encode(dict(inputs=anchors, decisions=decisions, model_identities=identities, structure=structure,
                       change_bit_order=f.REGIMES, changed_answers=changes, joint_audit=audit))
    return Lock(data, digest(data))


def join_verdicts(lock: Lock) -> dict:
    if digest(lock.data) != lock.sha256 or lock.sha256 != STAGE1_SHA:
        raise ValueError("Stage 1 lock mismatch")
    stage1 = json.loads(lock.data)
    from cepr_drift.service_withdrawal_factorization import historical

    raw = json.loads(checked(R90 / "real.json", VERDICTS))
    scores = {}
    for panel, regimes in stage1["decisions"].items():
        labels = {i: row["label"] for i, row in raw[panel]["rows"].items()}
        if len(labels) != 100:
            raise ValueError("incomplete verdict panel")
        scores[panel] = {k: historical(folds, labels) for k, folds in regimes.items()}
    return dict(stage1=stage1, stage1_sha256=lock.sha256, verdicts_sha256=VERDICTS,
                stage2=scores)


def _triple(row: dict, keys: tuple[str, ...] = ("wins", "losses", "ties")) -> str:
    return "/".join(str(row[key]) for key in keys)


def _structure_cell(summary: dict) -> str:
    counts = [_triple(summary[k], ("A", "minority", "B")) for k in ("per_withdrawal", "pooled")]
    route = _triple(summary["conflicts"], ("local", "external"))
    return f"{counts[0]} → {counts[1]} · {route}/{len(summary['infeasible_folds'])}"


def _range(d: dict) -> str:
    return f"{_triple(d)} [{d['min']}, {d['median']}, {d['sum']}/95, {d['max']}]"


def markdown(result: dict, json_hash: str) -> bytes:
    """The interpretations and named certificates below refer to STAGE1_SHA."""
    from cepr_drift.service_withdrawal_factorization import ARMS, CATEGORIES, FIXED, PANELS, REGIMES

    stage = result["stage1"]
    lines = ["""# R127 · 撤回分解与结构必要性 / Withdrawal factorization

**RR 结论**　冻结模型、沿用实际路线且仅允许三条旧规则时，普通组有 4 个单次撤回组必须看回票才可选规则，但每折都能固定走 external 并跨撤回查一张表。安慰组逐状态均能预选规则，合并后 4 个前缀组无共同规则，software_engineering 折两条固定路线均失败。重训也会让相同六票得出相反答案，无法单独解释全部分歧。

## 1　冻结决策 / Decisions before the R90 join

每面板 6 折、100 题、96 个状态。mask_only 只遮评价票，train_only 仅删训练行、遮其余训练行中的该分量并重拟合，joint 两者兼做。缺票和失配都记 ?，平票记 0，不补位。P/R 分别按前缀或前缀加回票拟合，双字母依次指定选择方向和终裁的模型。

**严格折内目标隔离 / Strict fold-local target isolation**　六折交叉拟合中，每折训练源与本折留出目标的关联分量重叠数均为 0。Stage 1 校验共享的 `judgments.json`，R89 读取整个文件并只解码当前折允许的训练票。一折留出的题目在其他折可作训练源，因此没有对该档案实施全局禁读。R91 和 R117 模块均未导入。三组视图、路由、答案、模型标识及结构检验序列化后，只有 Stage 1 摘要与预设值一致，才打开并校验 R90 `real.json` 以计算历史得分。

每面板 474 个有效折撤回，其余沿用 intact。joint 与 R119 稀疏文件逐字节一致，普通/安慰分别 498/966 个变更行，展开后 19,200 行 × 15 臂，**288,000 项零差异**。

每格按 **逐状态 A/少数/B → 折内合并 A/少数/B · C 本地/外部/失败折** 排列。A 数同前缀异答组，少数是各组较少一方人数之和。B 数实际回票下 parent、strict、vote 兼容集交为空的组。C 数两种固定路线各自冲突的 (前缀, 回票) 键及两路均失败的折。所有检验均含 intact。""",
             "", "|面板|臂|mask_only|train_only|joint|", "|---|---|---|---|---|"]
    for p in PANELS:
        for arm in ARMS:
            cells = [_structure_cell(stage["structure"][p][k][arm]["summary"]) for k in REGIMES]
            lines.append(f"|{p}|{arm}|" + "|".join(cells) + "|")

    lines.extend(["""
### RR 改答与交互 / Matched answer changes

每个面板按题目和撤回分量配对，共 **9,500 对**。下表统计 RR 相对 intact 的改答次数，无论改答后是否正确。joint-only 是仅在联合处理时改答的子集，两个单独处理的效果不能直接相加。""",
                  "", "|Panel|mask_only|train_only|joint|joint-only|", "|---|---:|---:|---:|---:|"])
    for p in PANELS:
        patterns = stage["changed_answers"][p]["RR"]
        changes = [sum(n for bits, n in patterns.items() if bits[j] == "1")
                   for j in range(len(REGIMES))]
        lines.append(f"|{p.capitalize()}|" + "|".join(map(str, changes)) + f"|{patterns.get('001', 0)}|")

    lines.extend(["", "三位依次表示 mask_only、train_only、joint 相对 intact 是否改答。",
                  "", "|面板|000|001|010|011|100|101|110|111|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for p in PANELS:
        patterns = stage["changed_answers"][p]["RR"]
        lines.append(f"|{p}|" + "|".join(str(patterns.get(f"{i:03b}", 0)) for i in range(8)) + "|")

    lines.extend(["""
### RR 的冲突归因与跨折检验

按固定路线分别枚举每个冲突键内所有负答 × 正答对，再合计两路。相同全视图的冲突会在两路各计一次。重复状态会放大冲突对数，不能据此推断训练漂移占主导。下表前四列只在折内计数。跨折列改用六折共用一张表，数字为本地/外部冲突键数。

主归因 `pairs` 比较各臂的**可执行策略**。按 `PAIRS` 顺序，对全部 16 个前缀记录实际路线和 16 个回票对应的规则编号（parent、strict、vote），包含未见值的默认规则。前缀和回票给定后，规则唯一决定答案。双字母臂用首字母选路、次字母在该路选规则。共享路线臂和固定路线臂各用自身的分支。训练胜数、样本量与未执行分支不影响此标识。隐路与策略同时变化只表明两者都不同，不能单独识别各自的因果效应。""",
                  "", "|面板|处理|六票同、模型同|六票同、模型异|隐路异、模型同|隐路异、模型异|跨折 intact|跨折全量|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for p in PANELS:
        for k in REGIMES:
            rr = stage["structure"][p][k]["RR"]
            counts = "|".join(str(rr["summary"]["pairs"][c]) for c in CATEGORIES)
            cross = ["%d/%d" % (paths["local"]["conflicts"], paths["external"]["conflicts"])
                     for paths in (rr["cross_fold"]["intact"], rr["cross_fold"]["all"])]
            lines.append(f"|{p}|{k}|{counts}|{cross[0]}|{cross[1]}|")

    lines.extend(["""
### RR 来源对照 / Provenance checks

`pairs_by_deletion_provenance` 按（折，实际删除的训练分量）分组，冻结拟合及无效删除均记 intact。`pairs_by_full_pr_fit` 比较完整 P+R 拟合，包括所有分支、样本量和胜数。不同删除可得到相同拟合，不同拟合也可执行相同策略。`stage1.model_identities[面板][折][model]` 保存各臂的 `executable_sha256` 和完整拟合的 `full_pr_fit_sha256`，其中 `model` 沿用决策记录中的实际删除标识。

下表四项顺序与主表相同。joint 下，按删除来源归为隐路异、模型异的冲突中，普通组有 739 对、安慰组有 1,090 对执行相同 RR 策略，其中完整 P+R 拟合也相同的分别有 32 对和 2 对。""",
                  "", "|面板|处理|删除来源|完整 P+R 拟合|", "|---|---|---|---|"])
    for p in PANELS:
        for k in REGIMES:
            summary = stage["structure"][p][k]["RR"]["summary"]
            counts = ["/".join(str(summary[field][c]) for c in CATEGORIES)
                      for field in ("pairs_by_deletion_provenance", "pairs_by_full_pr_fit")]
            lines.append(f"|{p}|{k}|{counts[0]}|{counts[1]}|")

    lines.extend(["""
### 最小见证 / Minimal certificates

记法为 前缀/本地/外部。+、− 分别表示 +1、−1。所有实际 A、B 失败均有两条记录的最短见证。B 在重训合并时只排除共用的旧规则，若同一回票也异答，共用的晚选表同样无解。

- **A 与 B**　普通 mask_only 撤 mathematics_0092。daily_life_0011 为 `--/--/+?`，走外部答 +，仅 strict 兼容。daily_life_0183 为 `--/--/++`，同走外部答 −，仅 parent 兼容。
- **C 排除本地**　安慰 mask_only 的 software_engineering_0142 从 intact 的 `-0/-?/+-` 答 −，到撤 science_0083 的 `-0/-?/+?` 答 +。本地键相同，实际走外部。
- **C 排除外部**　同折 software_engineering_0225 从 intact 的 `--/0?/++` 答 +，到撤 business_0094 的 `--/??/++` 答 −。外部键相同，实际走本地。
- **同六票异拟合**　普通 train_only 的 mathematics_0018 始终为 `--/-0/-+`。intact 走外部答 +，撤 business_0176 后走本地答 −，单对即排除两路。
- **跨折**　普通 intact 的 engineering_0197 与 mathematics_0018 均走外部，键同为 `--/-+`，分别答 − 和 +。science_0022 与 engineering_0197 甚至同为 `--/--/-+`，却答 +。固定路线查表无法跨这六折共用。

## 2　历史结果 / Historical verdict accounting

**95 次撤回反复使用同一面板的 100 题，不能当作 95 个独立数据集。** 两面板也共享题目。以下胜数只度量旧裁判偏好，裁判平局双方均不计胜。""",
                  "", "|intact 胜/负/平|" + "|".join(ARMS + FIXED) + "|",
                  "|---|" + "---|" * len(ARMS + FIXED)])
    for p in PANELS:
        scores = result["stage2"][p]["joint"]["scores"]["intact"]
        lines.append(f"|{p}|" + "|".join(_triple(scores[a]) for a in ARMS + FIXED) + "|")
    lines.extend(["", "|RR 撤回合计胜/负/平|mask_only|train_only|joint|", "|---|---|---|---|"])
    for p in PANELS:
        totals = [_triple(result["stage2"][p][k]["withdrawal_totals"]["RR"]) for k in REGIMES]
        lines.append(f"|{p}|" + "|".join(totals) + "|")
    lines.extend(["""
按面板和处理，在全部 96 状态、全部折合计胜数最高的单一路线与旧规则作为事后固定对照。parent 忽略路线。安慰 train_only 的 externalStrict 与 externalVote 并列，分差逐状态相同，两种逐题比较均保留。

下表为 **RR 减对照**。逐题配对列按胜/负/平统计，平含同答及异答时裁判平局。最后一列为 95 个总胜数差的正/负/零次数及 [最小, 中位, 精确均值, 最大]。""",
                  "", "|面板|处理|对照|intact 配对|撤回逐题配对|撤回分差|",
                  "|---|---|---|---:|---:|---|"])
    for p in PANELS:
        for k in REGIMES:
            scores = result["stage2"][p][k]
            for arm in ("parent", "sharedR", "PR", *scores["best_fixed"]):
                pair = scores["comparisons"]["RR"][arm]
                lines.append(f"|{p}|{k}|{arm}|{_triple(pair['intact'])}|"
                             f"{_triple(pair['paired_totals'])}|{_range(pair['withdrawals'])}|")

    lines.append(f"""
**Interpretation.** Reproducing RR with the three old rules on its executed routes requires late selection under masking alone on base. The frozen placebo model defeats both fixed routes in one fold, and refitting separately can reverse an answer at an unchanged six-slot view. Across 9,500 matched pairs per panel, masking alone changed more RR decisions than refitting alone in both panels. Conflict counts multiply repeated records and sum over both routes, so they cannot establish that training drift dominates. The 95 perturbations reuse the same 100 items per panel and provide no independent transfer test.

## 3　复核 / Reproduction

运行 `python3 scripts/cepr_drift/run_withdrawal_factorization.py --verify` 核验三份输出。[完整 JSON](../../workflow/03_diagnosis/batch_009_r127_withdrawal_factorization/attachments/factorization_results.json) 的 stage1.decisions 以 intact 加变更行保存 [六票视图, 各臂决定]，stage1.structure 保存每个失败键及见证，changed_answers 三位依次表示 mask_only、train_only、joint 是否相对 intact 改答。stage2 保留全部逐状态得分及比较。Stage 1 摘要按键排序、紧凑 UTF-8 JSON 计算。

|SHA-256|摘要|
|---|---|
|R117 frozen.sha256|{FROZEN}|
|R89 real_schedule.json|{SCHEDULE}|
|R119 predictions.json|{PREDICTIONS}|
|Stage 1 lock|{result['stage1_sha256']}|
|R90 real.json|{VERDICTS}|
|factorization_results.json|{json_hash}|
""")
    return "\n".join(lines).encode()


def check_bytes(path: Path, expected: bytes) -> None:
    if path.read_bytes() != expected:
        raise ValueError(f"byte mismatch for {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--out-sha", type=Path, default=DEFAULT_SHA)
    parser.add_argument("--verify", action="store_true", help="compare all outputs without writing")
    parser.add_argument("--verify-against", type=Path, help="compare regenerated JSON without writing")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.out_json, args.out_md, args.out_sha)]
    if paths != [DEFAULT_JSON, DEFAULT_MD, DEFAULT_SHA]:
        parser.error("R127 outputs must use the three designated paths")
    lock = lock_decisions()
    print(f"Stage 1 locked {lock.sha256}", flush=True)
    result = join_verdicts(lock)
    print("R119 joint 288000/288000 exact, 0 mismatches")
    raw = encode(result) + b"\n"
    report = markdown(result, digest(raw))
    manifest = "".join(f"{digest(data)}  {path.relative_to(ROOT)}\n"
                       for path, data in zip(paths, (raw, report))).encode()
    if args.verify_against:
        check_bytes(args.verify_against, raw)
        print(f"Byte-identical JSON {digest(raw)}")
    if args.verify:
        for path, data in zip(paths, (raw, report, manifest)):
            check_bytes(path, data)
        print("Verified JSON, Markdown and outputs.sha256 byte for byte")
    if not args.verify and not args.verify_against:
        for path, data in zip(paths, (raw, report, manifest)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print(f"Wrote JSON {digest(raw)}")
        print(f"Wrote Markdown {digest(report)}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
