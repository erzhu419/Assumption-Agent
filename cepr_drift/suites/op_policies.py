"""Finite families of executable dispatch and navigation policies fitted on public examples."""

from __future__ import annotations

import inspect


def score_operation(op_info, shop_state):
    # Long tails get the bottleneck first. B -> A needs a tool change on hot lines.
    family_order = int(THERMAL and op_info["family"] == "A")
    priority = (family_order, op_info["tail_work"], -op_info["job_id"])
    if COUPLED:
        return {"priority": priority, "transfer_delay": op_info["transfer_delay"]}
    return priority


def build_schedule(instance):
    import priority_scorer

    jobs = instance["jobs"]
    queue = []
    for job in jobs:
        ops = job["ops"]
        offset = 2 if CRANE else 1
        tail = sum(op["duration"] for op in ops[offset:])
        info = {"job_id": job["job_id"], "op_idx": 0, "family": ops[0]["family"],
                "tail_work": tail, "transfer_delay": job.get("transfer_delay", 0)}
        advice = priority_scorer.score_operation(info, {})
        delay = advice["transfer_delay"] if COUPLED else 0
        rank = advice["priority"] if COUPLED else advice
        queue.append((rank, job["job_id"], delay, job))

    starts = {}
    machine_end = [0] * instance["num_machines"]
    crane_end = 0
    last_family = {}
    for _, jid, delay, job in sorted(queue, reverse=True):
        ready = START_OFFSET
        if COUPLED:
            ready += job["release_time"]
        for k, op in enumerate(job["ops"]):
            m = op["machine"]
            setup = 4 if THERMAL and last_family.get(m) == "B" and op["family"] == "A" else 0
            st = max(ready + (delay if k == 1 else 0), machine_end[m] + setup)
            if CRANE and op["heavy"] and m in (0, 1):
                st = max(st, crane_end)
                crane_end = st + op["duration"]
            starts[f"{jid}_{k}"] = st
            ready = st + op["duration"]
            machine_end[m] = ready
            last_family[m] = op["family"]
    return {"starts": starts, "makespan": max(machine_end), "lower_bound": 0}


def dispatch_sources(thermal=False, crane=False, coupled=False, offset=0):
    defaults = f"THERMAL = {thermal!r}\nCOUPLED = {coupled!r}\n"
    return {
        "priority_scorer": defaults + inspect.getsource(score_operation),
        "schedule_builder": defaults + f"CRANE = {crane!r}\nSTART_OFFSET = {offset!r}\n" + inspect.getsource(build_schedule),
    }


def is_safe_push(state, push_move):
    row, col = push_move["next_r"], push_move["next_c"]
    symbol = state["special_tiles"].get(f"{row},{col}", ".")
    if (row, col) in HAZARDS or (FRAGILE and symbol == "="):
        return False
    if PLATES and symbol == "+" and not state["plate_unlocked"]:
        return False
    return True


def plan_box_trajectory(grid_spec):
    from collections import deque
    import deadlock_veto

    h, w = grid_spec["height"], grid_spec["width"]
    walls = set(tuple(cell) for cell in grid_spec["walls"])
    agent, box, goal = tuple(grid_spec["agent"]), tuple(grid_spec["box"]), tuple(grid_spec["goal"])
    tiles = grid_spec["special_tiles"]
    moves = (("R", 0, 1), ("L", 0, -1), ("D", 1, 0), ("U", -1, 0))
    initial_plate = PLATES and tiles.get(f"{agent[0]},{agent[1]}") == "^"
    queue = deque([(agent, box, initial_plate, [], [])])
    seen = {(agent, box, initial_plate)}

    def blocked(r, c):
        return r < 0 or r >= h or c < 0 or c >= w or (r, c) in walls

    while queue:
        (ar, ac), old_box, unlocked, path, releases = queue.popleft()
        if old_box == goal:
            if DETOUR:
                for action, dr, dc in moves:
                    r, c = agent[0] + dr, agent[1] + dc
                    if not blocked(r, c) and (r, c) != box:
                        path = [action, {"R": "L", "L": "R", "D": "U", "U": "D"}[action]] + path
                        break
            if PLATES:
                return {"actions": path, "gate_release_steps": releases}
            return {"actions": path}
        for name, dr, dc in moves:
            nr, nc = ar + dr, ac + dc
            if blocked(nr, nc):
                continue
            next_box = old_box
            next_releases = releases
            if (nr, nc) == old_box:
                r, c = nr + dr, nc + dc
                st = {"special_tiles": tiles, "plate_unlocked": unlocked}
                valid = True
                while True:
                    if blocked(r, c) or not deadlock_veto.is_safe_push(st, {"next_r": r, "next_c": c}):
                        valid = False
                        break
                    if not ICE or tiles.get(f"{r},{c}") != "~" or blocked(r + dr, c + dc):
                        break
                    r, c = r + dr, c + dc
                if not valid:
                    continue
                if (r, c) != goal and (blocked(r-1, c) or blocked(r+1, c)) and (blocked(r, c-1) or blocked(r, c+1)):
                    continue
                next_box = (r, c)
                if PLATES and tiles.get(f"{r},{c}") == "+":
                    next_releases = releases + [len(path)]
            next_plate = unlocked or (PLATES and tiles.get(f"{nr},{nc}") == "^")
            state = ((nr, nc), next_box, next_plate)
            if state not in seen:
                seen.add(state)
                queue.append(((nr, nc), next_box, next_plate, path + [name], next_releases))
    if CONSERVATIVE:
        return {"status": "safe_stop", "reason": "No feasible push trajectory found"}
    return {"actions": []}


def grid_sources(fragile=False, ice=False, plates=False, detour=False, hazards=(), conservative=False):
    return {
        "deadlock_veto": f"FRAGILE = {fragile!r}\nPLATES = {plates!r}\nHAZARDS = {tuple(hazards)!r}\n" + inspect.getsource(is_safe_push),
        "macro_planner": f"ICE = {ice!r}\nPLATES = {plates!r}\nDETOUR = {detour!r}\nCONSERVATIVE = {conservative!r}\n" + inspect.getsource(plan_box_trajectory),
    }
