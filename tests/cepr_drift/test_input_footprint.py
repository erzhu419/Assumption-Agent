import pytest

from cepr_drift.blanket import ignores_extra_keys


def check(sources, interfaces=(("app", "def run(payload: dict) -> dict"),), keys=("new_tag",)):
    return ignores_extra_keys(sources, interfaces, keys)


def test_proves_literal_reads_across_helpers_and_peer_calls():
    sources = {
        "app": "import parser as p\n"
               "def run(payload):\n"
               "    if 'value' not in payload or not isinstance(payload, dict): return []\n"
               "    return p.read(payload)\n",
        "parser": "def pick(scale, row): return scale * row['value']\n"
                  "def read(record): return pick(record.get('scale', 1), record)\n"
                  "def unrelated(queue): return sorted(queue)\n",
    }
    assert check(sources)
    for key in ("value", "scale"):
        assert not check(sources, keys=(key,))


@pytest.mark.parametrize("expression", [
    "len(payload)", "list(payload)", "dict(payload)", "sorted(payload)", "tuple(payload.keys())",
    "payload", "payload and 1", "{**payload}", "('new_tag' in payload)", "payload.get('new_tag')",
    "payload['new_tag']", "payload.get(key)", "payload[key]", "key in payload", "payload.get",
    "opaque(payload)", "call_component('peer', key, payload)", "len([k for k in payload])",
])
def test_observed_or_opaque_keys_do_not_get_a_proof(expression):
    assert not check({"app": "def run(payload):\n    key = 'v'\n    return " + expression})


@pytest.mark.parametrize("body", [
    "    other = payload\n    return other.get('x')",
    "    pick = len\n    return pick(payload)",
    "    isinstance = lambda x,y: len(x)\n    return isinstance(payload, dict)",
    "    return next(pick(payload) for pick in [len])",
])
def test_aliasing_and_shadowed_functions_fail_closed(body):
    assert not check({"app": "def pick(obj): return obj['x']\ndef run(payload):\n" + body})


def test_literal_bridge_and_from_import_require_transitive_proof():
    sources = {"app": "from peer import helper as read\n"
                      "def run(payload): return read(payload) + call_component('peer', 'helper', payload)",
               "peer": "def helper(row): return row.get('x', 1)"}
    assert check(sources, (("app", "run(payload) -> value"),))
    assert not check({**sources, "peer": "def helper(row): return len(row)"})
    assert not check({**sources, "peer": "def helper(row): return 1\nhelper = len"})
    assert not check({**sources, "peer": "broken("})
    assert not check(sources, (("app", "missing(payload)"),))
