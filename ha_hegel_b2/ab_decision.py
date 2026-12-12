"""Descriptive, task-matched quality and model-request comparisons."""
from ha_hegel_b2.ab_metrics import summarize


def contrasts(rows):
    """Use all completed tasks, including timeouts, in each comparison.

    Positive calls_saved means fewer observed model requests. The savings
    flag describes this sample only and makes no noninferiority claim.
    """
    rows = list(rows)
    summary = summarize(rows)
    # The B2 driver abstains after timeout. Its only successful one-turn
    # trajectories cannot also contain a timed-out verification.
    if any(x["proved"] and x["calls"] == 1 and x["timeout"] for x in rows):
        raise ValueError("Contradictory one-turn timeout and success")
    tasks = summary["task_effects"]
    cells = summary["cells"]

    def quality(key):
        def ids(delta):
            return [i for i, effects in tasks.items() if effects[key]["proved"] == delta]
        return dict(gained_ids=ids(1), lost_ids=ids(-1), unchanged_ids=ids(0))

    def requests(before, after, no_losses):
        return dict(calls_off=before, calls_on=after, calls_saved=before - after,
                    fewer_calls_without_loss=no_losses and after < before)

    a = dict(endpoint="model_only_pass_at_4", comparison="M1R0 vs M0R0",
             **quality("memory_at_repair_off"))
    b = {}
    for label, key in (("M0", "repair_at_memory_off"), ("M1", "repair_at_memory_on")):
        q = quality(key)
        before = cells[label + "R0"]["totals"]["calls"]
        after = cells[label + "R1"]["totals"]["calls"]
        b[label] = dict(**q, **requests(before, after, not q["lost_ids"]))
    total = requests(sum(x["calls_off"] for x in b.values()),
                     sum(x["calls_on"] for x in b.values()),
                     all(not x["lost_ids"] for x in b.values()))
    # Independent draws may have different costs even if no edit fired.
    support = {}
    for label in b:
        arm = [x for x in rows if x["repair"] and x["memory"] == (label == "M1")]
        support[label] = dict(
            attempts=sum(x["proposed"] for x in arm),
            rescued_ids=sorted(x["id"] for x in arm if x["rescued"]),
            early_ids=sorted(x["id"] for x in arm if x["rescued"] and x["calls"] < 4))
    return dict(summary=summary, A=a,
                B=dict(endpoint="repair_assisted_R1_vs_model_only_R0",
                       by_memory=b, overall=total, observed_repairs=support,
                       any_early_rescue=any(x["early_ids"] for x in support.values()),
                       interpretation="Observed R0 minus R1 calls under independent responses. "
                                      "Only a verified repair before turn four can directly "
                                      "avoid another request in its own trajectory."))
