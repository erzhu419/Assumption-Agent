"""Read-only integrity checks for the local active_revocation_v1 archive."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

from cepr_drift import preflight as pf, seal
from cepr_drift.checkpoint import ActiveObservationJournal
from cepr_drift.suites import release_preflight, warehouse_preflight

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / "workflow/03_diagnosis/batch_011_r11_active_revocation_v1"
JOURNALS = BATCH / "r10_controlled_journals"
REPORT = BATCH / "r10_controlled_out/report.json"
SAFETY = BATCH.parent / "batch_009_r127_withdrawal_factorization/attachments"
R12 = BATCH.parent / "batch_012_r12_final_closeout/attachments"
R13 = BATCH.parent / "batch_013_r13_exit_p0_closeout/attachments"
POLICY = "4c50ddfbbb675600340ab15faf165b46b5dd12e86980bbc05eb18074f256b29e"
PINS = {
    REPORT: "f2dce50cdc734bd2c9b5d3ac1e08e1b510a65065b1e838a08eb33db374d076aa",
    BATCH / "g1_controlled_screen.json": "6962f15d42a67f1e3868eb9e2fb3783b4f1c0bce96189d364ec9a8f385edca14",
    ROOT / "cepr_drift/data/release_registry_v1.json": "a15f8d984c06ae38e644ec444cc1ab3cc0f0d8f64d53131611def2473d3965f9",
    ROOT / "cepr_drift/data/warehouse_roots_v1.json": "1220f466691c8e7ab42310667e3d35cfcee75c99d436c73aa3326a42a2d05761",
}
COMMITS = {
    "G0": "0a5af4bb2ce6a1a031e52203e1a01b757b620034",
    "G1": "749c036dbc97f32d4d9d50db58d635685651f978",
    "execution": "b3a86005898e80b46e4b14dce8da5c656b667428",
    "reviewed": "ee0b0cd10f18540770545e12cc41f5f140cd0f3a",
}
H = "hegel_cepr_active"
FORCED = "indexed_flat_forced_to_H_policy"
REFS = ("matched_flat_exact", FORCED)
LABELS = (*pf.ACTIVE_ARMS, *pf.ACTIVE_ABLATIONS, FORCED)
ADAPTERS = (release_preflight, warehouse_preflight)
CLEAN_COMMAND = ('env -i HOME="$HOME" PATH="/usr/local/bin:/usr/bin:/bin" PYTHONDONTWRITEBYTECODE=1 '
                 'TMPDIR=/dev/shm python3 -I scripts/cepr_drift/verify_r11_closeout.py')


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def cell(item):
    return tuple(item[k] for k in ("domain", "family_id", "withdrawal_level", "diagnostic_level"))


def checked(raw):
    item = json.loads(raw)
    require(item.pop("sha256") == pf.strict_sha256(item), "invalid checksum")
    return item


def open_archive():
    closeout_files = (
        "cepr_drift/engine.py", "cepr_drift/types.py", "cepr_drift/preflight.py",
        "cepr_drift/active_baselines.py", "cepr_drift/revision_policy.py",
        "cepr_drift/suites/op_plan.py", "cepr_drift/suites/rule_repo.py",
        "cepr_drift/suites/release_preflight.py", "cepr_drift/suites/warehouse_preflight.py",
        "scripts/cepr_drift/run_r10.py", "scripts/cepr_drift/verify_r11_closeout.py",
        "scripts/cepr_drift/r11_archive.py", "scripts/cepr_drift/r11_inventory.py",
        "tests/cepr_drift/test_r11_closeout.py", "tests/cepr_drift/test_r12_exit.py",
        "tests/cepr_drift/test_r11_closure.py", "tests/cepr_drift/test_r12_obligations.py",
        "tests/cepr_drift/test_r13_context_alias.py",
        "tests/cepr_drift/test_r11_policy.py", "tests/cepr_drift/test_r11_runtime.py",
        "tests/cepr_drift/test_r11_phase0_contracts.py", "tests/cepr_drift/test_benchmark.py",
    )
    files = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
             for p in [*PINS, SAFETY / "r10_gates.json", SAFETY / "CEPR_R10_Ruling.md",
                       SAFETY / "test_r10_safety.py", BATCH / "attachments/CEPR_R11_Ruling.md",
                       BATCH / "attachments/test_cepr_r11_closure.py",
                       R12 / "CEPR_R12_Ruling.md", R12 / "test_cepr_r12_exit.py",
                       R13 / "test_cepr_r13_context_alias.py",
                       BATCH / "02f_codex_g1_final_confirm_report.md", BATCH / "03a_codex_phase4_audit_report.md",
                       BATCH / "r10_controlled_progress.log", ROOT / "tests/cepr_drift/test_r10_screen.py",
                       *(ROOT / f for f in closeout_files), *sorted(JOURNALS.glob("*.selection.json"))]}
    require(files["tests/cepr_drift/test_r11_closure.py"] ==
            files[str(BATCH.relative_to(ROOT) / "attachments/test_cepr_r11_closure.py")], "closure test drift")
    require((ROOT / "tests/cepr_drift/test_r12_exit.py").read_bytes() ==
            (R12 / "test_cepr_r12_exit.py").read_bytes(), "Round 12 exit test drift")
    require((ROOT / "tests/cepr_drift/test_r13_context_alias.py").read_bytes() ==
            (R13 / "test_cepr_r13_context_alias.py").read_bytes(), "Round 13 context alias test drift")
    for path, expected in PINS.items():
        require(files[str(path.relative_to(ROOT))] == expected, f"archive drift: {path}")
    report = json.loads(REPORT.read_bytes())
    require(report["protocol"] == pf.PROTOCOL_NAME and report["phase"] == "controlled" and
            report["tier"] == "controlled_offline" and not report["errors"] and not report["stopped"],
            "unexpected execution")
    require([report["gates"][g]["passed"] for g in ("G2", "G3", "G4", "G5")] ==
            [True, True, False, False], "gate drift")
    seal.assert_not_sealed_manifest(report, context="frozen report")
    frozen = {d: {a: (s["winner"], s.get("fixed_acquisition")) for a, s in choices.items()}
              for d, choices in report["selection"].items()}
    require(pf.strict_sha256(frozen) == report["frozen_policy_sha256"] == POLICY, "policy drift")
    print("SHA-256 verified: report.json, frozen policy, g1_controlled_screen.json, both registries")
    return report, dict(protocol=pf.PROTOCOL_NAME, commits=COMMITS, files_sha256=files,
                        frozen_policy_sha256=POLICY, frozen_choices=frozen, counts={})


def load_banks(report):
    banks = {}
    for raw in report["banks"]:
        entries = [pf.BankEntry(**dict(e, support_alternatives=[pf.SupportProof(**p)
                                    for p in e["support_alternatives"]])) for e in raw["entries"]]
        bank = pf.SignedBank(**dict(raw, entries=entries))
        key = bank.domain, bank.family_id
        require(key not in banks and bank.verify_integrity() and bank.protocol == pf.PROTOCOL_NAME
                and all(e.verified_before_checkpoint and e.full_manifest for e in entries), key)
        banks[key] = bank
    expected = []
    for adapter in ADAPTERS:
        dev = adapter.load_family_roster("development")
        expected.extend(adapter.load_family_roster("controlled"))
        domain = adapter.DOMAIN
        snapshot = checked((JOURNALS / f"{domain}.selection.json").read_bytes())
        seal.assert_not_sealed_manifest(snapshot, context="frozen development choices")
        inputs = (pf.PROTOCOL_VERSION, dev, [banks[domain, f["family_id"]].bank_sha256 for f in dev])
        require(snapshot["inputs"] == pf.strict_sha256(inputs) and
                snapshot["policies"] == report["selection"][domain], f"selection drift: {domain}")
    require(expected == report["assignments"] and len(banks) == 40 and
            sum(len(b.entries) for b in banks.values()) == 120, "bank or roster mismatch")
    return banks


def assignments(report, manifest):
    banks = load_banks(report)
    families = {(r["domain"], r["family_id"]) for r in report["assignments"]}
    cells = {(*f, w, d) for f, w, d in product(families, pf.WITHDRAWAL_LEVELS, pf.DIAGNOSTIC_LEVELS)}
    slots = {(*c, a) for c in cells for a in LABELS if a != "native_2B" or c[0] == "warehouse_preflight"}
    for name in ("public_transcripts", "attribution", "governance"):
        require(len(report[name]) == 216 and {cell(t) for t in report[name]} == cells, name)
    forks = {(*cell(f), f["arm_id"]): f for f in report["forks"]}
    require(len(report["forks"]) == len(slots) == 5076 and set(forks) == slots, "fork coverage")
    rows = defaultdict(dict)
    for arm, outcomes in report["rows_by_arm"].items():
        for row in outcomes:
            key, kind = (*cell(row), arm), row["successor_kind"]
            require(key in slots and row["arm_id"] == arm and kind not in rows[key] and
                    row["tier"] == report["tier"] and not row["missing_or_timeout"] and
                    not any(row[k] for k in ("proposer_attempts", "physical_probe_steps", "paid_observations")),
                    f"invalid or duplicate assignment {key} {kind}")
            rows[key][kind] = row
    for key, fork in forks.items():
        require(not fork["error"] and not fork["exhausted"] and
                tuple(d["successor_kind"] for d in fork["decisions"]) == pf.SUCCESSOR_KINDS
                and rows[key].keys() == set(pf.SUCCESSOR_KINDS), f"missing row {key}")
        for decision in fork["decisions"]:
            row = rows[key][decision["successor_kind"]]
            require(row["executed_bundle_digest"] == decision["artifact_hash"] and
                    all(row[k] == decision[k] for k in row.keys() & decision.keys()), key)
            if decision["execution_authorized"] and not decision["used_native_solver"]:
                entry = banks[key[:2]].lookup(decision["artifact_hash"])
                require(entry and entry.executable_manifest_sha256 == row["executed_manifest_sha256"]
                        == pf.strict_sha256(row["executed_manifest"]), f"manifest drift {key}")
    pairs = {(m["domain"], m["family_id"], m["reference_arm_id"], m["repetition_idx"],
              m["order_label"]) for m in report["measurements"] if m["arm_id"] == H}
    require(len(report["measurements"]) == 240 and pairs ==
            {(*f, ref, i, "ref_first" if i % 2 else "arm_first")
             for f, ref, i in product(families, REFS, range(5))}, "CPU pairing")
    manifest["counts"].update(banks=len(banks), bank_entries=sum(len(b.entries) for b in banks.values()),
                              assigned_rows=sum(map(len, rows.values())), cpu_pairs=len(pairs),
                              public_tapes=len(cells))
    manifest["report_sections_sha256"] = {k: pf.strict_sha256(report[k]) for k in (
        "banks", "assignments", "public_transcripts", "rows_by_arm", "measurements",
        "selection", "governance", "attribution", "forks", "gates")}
    print("Signed banks=40 entries=120 snapshots=2 assigned rows=20304 missing=0 duplicates=0 CPU pairs=240")
    return banks, forks, rows


def frozen_policy(choices, label):
    ablation = label if label in pf.ACTIVE_ABLATIONS else "none"
    arm = H if ablation != "none" else label
    return arm, dict(candidate=choices.get(arm, {}).get("winner"), ablation_id=ablation,
                     fixed_order=choices["fixed_order"]["fixed_acquisition"]["order"]
                     if label == "fixed_acquisition" else [], forced_order=None, forced_rule=None)


def _expected_ledgers(report, banks, forks):
    """Index even zero-purchase forks by the complete public intervention."""
    slots = {}
    receipts = {cell(t): t["transitions"][1]["inputs"][0] for t in report["public_transcripts"]}

    def add(lane, c, arm, spec, ledger):
        key = lane, c, arm, pf.strict_sha256(spec)
        require(key not in slots, f"duplicate intervention {key}")
        slots[key] = ledger, banks[c[:2]].bank_sha256, receipts[c]

    for key, fork in forks.items():
        arm, spec = frozen_policy(report["selection"][key[0]], key[-1])
        add("competition", key[:-1], arm, dict(spec, source_refit=False), fork["ledger"])
    for item in report["attribution"]:
        for group in item["matrix"].values():
            for trial in group:
                spec = {k: v for k, v in trial.items() if k not in ("result", "bank_sha256")}
                require(trial["bank_sha256"] == banks[cell(item)[:2]].bank_sha256, "attribution bank")
                add("attribution", cell(item), H, dict(spec, candidate=None), trial["result"]["ledger"])
    return slots


def _verify_delivery(journal, debit, prefix, index, files):
    key = debit.purchase_key
    path = JOURNALS / f"{key}.receipt"
    require(path.name not in files, f"duplicate purchase {key}")
    raw = path.read_bytes()
    files[path.name] = sha256(raw).hexdigest()
    authority = checked(raw)
    record = journal.get_by_key(key)
    require(record and record.position.position_key() == (*prefix, index) and
            authority["purchase_key"] == key and authority["pre_state"] == record.pre_state_hash and
            (debit.proxy_debit, debit.physical_steps) == (record.proxy_debit, record.physical_debit), key)
    if debit.kind == "confirm":
        cls, delta = pf.ConfirmationReceipt, {"confirmations_left": -1}
    elif debit.kind == "return_home":
        cls, delta = pf.ReturnReceipt, {}
    else:
        cls, delta = pf.ObservationReceipt, {"acquisitions_left": -1}
    receipt = cls(**authority["receipt"])
    journal.authenticate_delivery(record.position, receipt, delta)
    return record.request_hash, receipt


def verify_journals(report, manifest, banks, forks):
    from io import BytesIO
    from cepr_drift.accounting import ActiveHorizonSummary, ActivePurchaseDebit, TokenUsage

    expected = _expected_ledgers(report, banks, forks)
    files, paths, lanes, records = {}, {}, Counter(), 0
    evidence = {}
    for path in sorted(JOURNALS.glob("*.jsonl")):
        raw = path.read_bytes()
        require(raw.endswith(b"\n"), f"torn journal {path.name}")
        files[path.name] = sha256(raw).hexdigest()
        records += raw.count(b"\n")
        header = checked(raw.split(b"\n", 1)[0])["manifest"]
        body = dict(header)
        require(body.pop("frozen_manifest_hash") == path.stem == pf.strict_sha256(body), path.name)
        family = body["family"]
        c = body["domain"], family, body["withdrawal"], body["diagnostic"]
        lane, arm, spec = body["lane"], body["arm_id"], body["policy"]
        label = arm if spec["ablation_id"] == "none" else spec["ablation_id"]
        ledger, bank, source = expected.pop((lane, c, arm, pf.strict_sha256(spec)))
        require(body["bank"] == bank and body["receipt"] == source, path.name)
        debits = tuple(ActivePurchaseDebit(**dict(d, token_usage=TokenUsage(**d["token_usage"])))
                       for d in ledger["diagnostic_debits"])
        ActiveHorizonSummary(**dict(ledger, diagnostic_debits=debits))._verify_totals()
        # Never enter the writable recovery context. Validate checksums,
        # transitions, freeze and CPU records on an isolated in-memory stream.
        journal = ActiveObservationJournal(path, header)
        with BytesIO(raw) as journal._file:
            journal._restore()
            require(len(journal._records) == len(debits) and not journal.has_quarantined_positions()
                    and journal.total_proxy_debits() == ledger["post_checkpoint_proxy_cost"], path.name)
            prefix = pf.PROTOCOL_NAME, path.stem, family, "/".join(c[2:]), label
            deliveries = [_verify_delivery(journal, d, prefix, i, files) for i, d in enumerate(debits)]
            if lane == "competition":
                freeze = journal.get_freeze(prefix)
                frozen = (pf.FreezeReceipt(freeze["artifact_hash"], freeze["scope_hash"],
                                           freeze["state_hash"], True) if freeze else None)
                evidence[(*c, label)] = frozen, tuple(receipt for _, receipt in deliveries)
            accounting = journal.get_fork_accounting(prefix)
            if accounting is None:
                require(not debits, f"missing purchase accounting {path.name}")
            else:
                require(not accounting["exhausted"] and accounting["purchase_cpu_sec"] ==
                        {d.purchase_key: d.online_cpu_sec for d in debits}, f"accounting drift {path.name}")
        if lane == "competition" and label in (H, "mask_after_payment"):
            paths[c, label] = [request for request, _ in deliveries]
        lanes[lane] += 1
    count = len(files) - sum(lanes.values())
    require(not expected and evidence.keys() == forks.keys()
            and lanes == {"competition": 5076, "attribution": 1944} and records == 101207
            and count == 16921 and len(list(JOURNALS.glob("*.receipt"))) == count, "archive coverage")
    require(len(paths) == 432 and all(requests == paths[c, "mask_after_payment"]
                                     for (c, label), requests in paths.items() if label == H), "mask mismatch")
    manifest["counts"].update(competition_journals=lanes["competition"], attribution_journals=lanes["attribution"],
                              journals=sum(lanes.values()), records=records, authoritative_receipts=count,
                              duplicate_purchases=0, unresolved=0, quarantined=0)
    manifest["journal_tree"] = dict(directory=str(JOURNALS.relative_to(ROOT)), files=len(files),
                                    sha256=pf.strict_sha256(files),
                                    format="Canonical JSON map of .jsonl and .receipt basenames to SHA-256 hex")
    print(f"Journals: {lanes['competition']} competition + {lanes['attribution']} attribution = {sum(lanes.values())} "
          f"records={records} receipts={count} duplicate/missing/quarantined=0 mask paths=216/216")
    return evidence


def _template_reconstruction(selection):
    # Development branches are fitted separately. Inclusion-exclusion on
    # disjoint reply paths recovers additive counts, never historical timing.
    complete = {pf.strict_sha256(row["candidate"]["table"]): row for row in selection["evaluated"]
                if row["status"] == "ok" and row["candidate"]["strategy"] == "feedback"}
    metrics = ("hard_failures", "strict_useful_reuses", "strict_completions", "total_proxy")
    winner = complete[pf.strict_sha256(selection["winner"]["table"])]
    results = []
    for root, second in (("q4", "q5"), ("q5", "q4")):
        base = {"[]": root}
        def path(response):
            return pf.canonical_json_bytes([[root, response]]).decode()

        prior = {**base, path("prior"): "cal"}
        later = {**base, path("later"): second}
        both = {**prior, **later}
        a, b, c = (complete[pf.strict_sha256(t)] for t in (both, prior, base))
        inferred = {k: a[k] - b[k] + c[k] for k in metrics}
        results.append(dict(table=later, inferred=inferred, terms=[x["candidate"]["policy_id"] for x in (a, b, c)]))
    require(len(complete) == 342 and winner["strict_useful_reuses"] == 228 and
            [x["inferred"]["strict_useful_reuses"] for x in results] == [224, 224], "template reconstruction")
    return dict(completed=len(complete), planned=344, winner={k: winner[k] for k in metrics},
                method="Both branches minus prior-only plus root-only. Separately fitted leaves, additive counts. "
                       "The q4 root exhausted and q5 was unattempted. These estimates do not repair historical costs.",
                omitted=results)


def _costs(ledgers):
    fields = ("compilation_cpu_sec", "successor_online_cpu_sec", "private_score_cpu_sec",
              "post_checkpoint_online_cpu_sec", "post_checkpoint_proxy_cost")
    costs = {field: sum(row[field] for row in ledgers) for field in fields}
    costs["diagnostic_online_cpu_sec"] = sum(d["online_cpu_sec"] for row in ledgers for d in row["diagnostic_debits"])
    costs["physical_steps"] = sum(d["physical_steps"] for row in ledgers for d in row["diagnostic_debits"])
    return costs


def _source_refit(report, forks):
    """Check which fitted records could actually change under source deletion."""
    inputs = {cell(t): t["transitions"][0]["inputs"][1] for t in report["public_transcripts"]}
    counts = defaultdict(Counter)
    for item in report["attribution"]:
        c = cell(item)
        rec = inputs[c]
        trial, = item["matrix"]["source_refit_only"]
        result = trial["result"]
        removed = result["removed_sources"]
        counts[c[0]]["cells"] += 1
        counts[c[0]]["sources_removed"] += len(removed)
        require(result["source_fit"] == [[s["source_id"], s["version"]] for s in rec["sources"]
                                         if [s["source_id"], s["version"]] not in removed], c)
        for name in ("archive_entries", "candidate_rules"):
            affected = [r for r in rec[name] if any(ref in r.get("source_refs", []) for ref in removed)]
            counts[c[0]][name + "_removed"] += len(affected)
            if name == "candidate_rules":
                require(result["fitted_rules"] == [r["rule_id"] for r in rec[name] if r not in affected], c)
        baseline = forks[(*c, H)]
        require(result["queries"] == baseline["queries"], "source-only queries")
        counts[c[0]]["decision_changes"] += sum(a != b for a, b in zip(
            result["decisions"], baseline["decisions"], strict=True))
    return counts


def summarize(report, manifest, forks):
    manifest["source_refit_only"] = _source_refit(report, forks)
    per_arm = {}
    for arm, totals in report["cost_including_selection"].items():
        ledgers = {k: f["ledger"] for k, f in forks.items() if k[-1] == arm}
        costs = _costs(list(ledgers.values()))
        prefixes = {k[:2]: v for k, v in ledgers.items()}
        for name in ("prefix_proxy_cost", "prefix_online_cpu_sec"):
            costs[name] = sum(row[name] for row in prefixes.values())
        costs["whole_horizon_proxy"] = costs["prefix_proxy_cost"] + costs["post_checkpoint_proxy_cost"]
        costs["whole_horizon_online_cpu_sec"] = costs["prefix_online_cpu_sec"] + costs["post_checkpoint_online_cpu_sec"]
        require(costs["whole_horizon_proxy"] == report["whole_horizon_proxy_by_arm"][arm]
                and math.isclose(costs["whole_horizon_online_cpu_sec"], report["whole_horizon_online_cpu_by_arm"][arm],
                                 abs_tol=1e-9, rel_tol=0), f"arm cost {arm}")
        per_arm[arm] = dict(costs, reported_including_selection=totals)
    attrib = [trial["result"]["ledger"] for item in report["attribution"]
              for group in item["matrix"].values() for trial in group]
    manifest["costs"] = dict(
        per_arm=per_arm, physical_prefix_proxy=report["physical_prefix_proxy"],
        physical_prefix_online_cpu_sec=report["physical_prefix_online_cpu_sec"],
        competition_post_prefix=_costs([f["ledger"] for f in forks.values()]),
        attribution_post_prefix=_costs(attrib),
        accounting="One prefix per family allocated to each applicable arm. Physical prefix includes development. "
                   "Cold prefix includes shared raw batches 18-26. No separate batch CPU breakdown survives. "
                   "Private verdict CPU is excluded. Interrupted selection-inclusive proxy is a lower bound.",
    )
    selection = report["selection"]
    manifest["selection"] = dict(
        traces="report.json selection and both .selection.json files include evaluated candidates and failures.",
        interrupted=[dict(domain=domain, selector=arm, selector_cpu_sec=value["cpu_sec"], candidate=row)
                     for domain, entries in selection.items() for arm, value in entries.items()
                     for row in value["evaluated"] if row["status"] != "ok"],
        by_domain={domain: dict(cpu_sec=sum(v["cpu_sec"] for v in entries.values()),
                               recorded_proxy=sum(r["total_proxy"] for v in entries.values() for r in v["evaluated"]))
                   for domain, entries in selection.items()},
        release_shared_static=_template_reconstruction(selection["release_preflight"]["shared_static"]))
    manifest["reconstruction"] = dict(
        prerequisites="From the repaired checkout root with the listed interpreter, locked dependencies, local "
                      "workflow artifacts and listed caches restored. No network, selector, scoring or competition.",
        frozen_archive=[CLEAN_COMMAND, "sha256sum -c docs/cepr_drift/r11_archive_manifest_20261213.sha256"],
        regenerate="python3 scripts/cepr_drift/verify_r11_closeout.py --write-manifest",
        source_only=["python3 -m pytest -q -m 'not archive_dependent' tests/cepr_drift/test_r10_safety.py "
                     "tests/cepr_drift/test_r10_global_parity.py tests/cepr_drift/test_r11_closure.py "
                     "tests/cepr_drift/test_r12_exit.py tests/cepr_drift/test_r12_obligations.py "
                     "tests/cepr_drift/test_r13_context_alias.py tests/cepr_drift/test_r11_phase0_contracts.py "
                     "tests/cepr_drift/test_r11_policy.py tests/cepr_drift/test_r11_closeout.py"],
        archive_tests=["python3 -m pytest -q tests/cepr_drift/test_r11_runtime.py tests/cepr_drift/test_r10_screen.py",
                       "python3 -m pytest -q --import-mode=importlib " + str((SAFETY / "test_r10_safety.py").relative_to(ROOT))
                       + " tests/cepr_drift/test_r10_safety.py"],
        limits="Replays public choices and joins historical verdicts. Recorded CPU pairs and order are locked. "
               "Fresh timing varies. The isolated receipt describes this verification host and local offline "
               "inputs. SHA-256 checks integrity only. No external signing key or PGP signature is available. "
               "Missing historical development charges are unrecoverable. Selection costs remain lower bounds. "
               "Legacy archive_dependent "
               "tests and any historical R127 totals require a separate archive.",
    )
