from hashlib import sha256
import json

import pytest

from ha_hegel_b2.paired_stats import BASE, NAMED, summarize


def _panel(outcomes):
    records, targets = [], []
    for i, (base, named, exposed) in enumerate(outcomes):
        line = "\nπ" if exposed else ""
        order = [BASE, NAMED] if i % 2 == 0 else [NAMED, BASE]
        targets.append(dict(id=str(i), order=order, line=line))
        for arm in order:
            win = named if arm == NAMED else base
            attempts = []
            for j in range(win or 4):
                prompt = ("P" + (line if arm == NAMED else "")) if not j else f"{arm}.{j}"
                attempts.append(dict(turn=j+1, verification=dict(proved=win == j+1),
                    prompt_sha256=sha256(prompt.encode()).hexdigest(), prompt_bytes=len(prompt.encode()),
                    usage=dict(input_tokens=20, cached_input_tokens=5,
                               output_tokens=8, reasoning_output_tokens=3)))
            records.append(dict(theorem_id=str(i), arm=arm, attempts=attempts))
    return records, targets


def test_paired_summary_includes_unexposed_and_preserves_direction():
    report = summarize(*_panel([(1, 3, True), (0, 4, True), (2, 0, False), (0, 0, False)]))
    main, eligible = report["primary"], report["eligible"]
    assert main["n"] == 4 and main["ties"] == 2
    assert main["both"] == main["neither"] == main["ha_hegel_only"] == main["ha_named_only"] == 1
    assert main["ha_named_only_ids"] == ["1"] and main["ha_hegel_only_ids"] == ["2"]
    assert main["pass_rate_difference"] == 0 and main["sign_p_two_sided"] == 1
    assert report["eligible_ids"] == ["0", "1"]
    assert eligible["pass_rate_difference"] == 0.5 and eligible["n"] == 2
    assert eligible["costs"][BASE]["attempts"] == 5
    assert eligible["costs"][NAMED]["attempts"] == 7
    assert main["costs"][NAMED]["tokens"] == 15 * 28
    assert main["costs"][BASE]["usage"]["cached_input_tokens"] == 11 * 5
    json.dumps(report, allow_nan=False)


def test_exact_sign_test_and_ties():
    assert summarize(*_panel([(0, 1, True)]*6))["primary"]["sign_p_two_sided"] == 2/64
    mixed = summarize(*_panel([(1, 0, True)]*7 + [(0, 1, True)] + [(2, 2, False)]))
    assert mixed["primary"]["sign_p_two_sided"] == 18/256
    assert mixed["primary"]["pass_rate_difference"] == -6/9
    tied = summarize(*_panel([(0, 0, False)]))
    assert tied["primary"]["sign_p_two_sided"] == 1
    assert tied["eligible"]["n"] == 0 and tied["eligible"]["sign_p_two_sided"] is None
    assert tied["eligible"]["pass_rate_difference"] is None


@pytest.mark.parametrize("problem", ["missing", "extra", "duplicate", "order", "pending",
                                    "early", "overrun", "after_success", "usage", "flag"])
def test_bad_trajectories_rejected(problem):
    records, targets = _panel([(0, 2, True), (2, 1, True)])
    first = records[0]["attempts"][0]
    if problem == "missing":
        records.pop()
    elif problem == "extra":
        records.append(records[-1])
    elif problem == "duplicate":
        targets[1]["id"] = targets[0]["id"]
    elif problem == "order":
        targets[1]["order"].reverse()
    elif problem == "pending":
        records[0]["pending_turn"] = 1
    elif problem == "early":
        records[0]["attempts"].pop()
    elif problem == "overrun":
        records[0]["attempts"].append(first)
    elif problem == "after_success":
        first["verification"]["proved"] = True
    elif problem == "usage":
        first["usage"].pop("cached_input_tokens")
    else:
        first["verification"]["proved"] = 1
    with pytest.raises(ValueError):
        summarize(records, targets)


@pytest.mark.parametrize("exposed", [True, False])
@pytest.mark.parametrize("key", ["prompt_bytes", "prompt_sha256", "line"])
def test_contrast_checks_actual_utf8_and_prompt_equality(exposed, key):
    records, targets = _panel([(1, 1, exposed)])
    base, named = [r["attempts"][0] for r in records]
    if key == "line":
        targets[0]["line"] = "\n"+"π"*32
    elif key == "prompt_bytes":
        named[key] += 1
    else:
        named[key] = base[key] if exposed else "b"*64
    with pytest.raises(ValueError):
        summarize(records, targets)
