"""The declarations that cost one real first run twelve iterations.

A parity-versus-oracle declaration took twelve iterations to reach a valid run.
Five of them were shapes a plan can see without executing anything, and each
one is reconstructed here as a fixture: the same declaration, edited only where
the history says the mistake was. `known-good` is the same declaration with no
mistake in it, and every diagnostic must stay silent on it.

Shared by tests/test_diagnostics.py and scripts/replay_first_declaration.py,
so the replay prints what the tests assert.
"""
import os

from remyx_validate import demo

BASE_SCENARIO = "positive"
BASE_COMMAND = "command: python3 {harness}/eval.py"

# The harness for iteration 11: one script, two schemas. The variable the arms
# differ by is read (so the arm check stays quiet); the metrics are not.
PARITY_HARNESS = '''\
"""Reports one schema per implementation: the fork reports `parity`, the
oracle does not. Prints METRICS_JSON so nothing else is needed."""
import json
import os

mode = os.environ["MCBDSC_IMPL"]
arm = os.environ["VALIDATE_ARM"]
seed = int(os.environ["VALIDATE_SEED"])
metrics = {"dataset_size": 10, "arm_marker": int(arm == "candidate")}
if mode == "fork":
    metrics["parity"] = 1.0 - 0.05 * seed
else:
    metrics["oracle_exact"] = 1.0
print("METRICS_JSON=" + json.dumps(metrics))
'''

PARITY_DECLARATION = """\
spec_version: "0.1"
objective: Does the fork match the oracle?
change:
  repo: ./app-repo
  baseline: {ref: main}
  candidate: {ref: candidate}
harness:
  path: ./harness
run:
  command: python3 {harness}/eval.py
  timeout_s: 60
arms:
  baseline: {env: {MCBDSC_IMPL: oracle}}
  candidate: {env: {MCBDSC_IMPL: fork}}
method:
  unit: seed
  seeds: [0, 1]
criteria:
  - id: parity_vs_oracle
    metric: parity
    role: target
    direction: higher
    min_improvement: 0
validity:
  held_constant: [dataset_size]
measurement:
  design: crossover
  replicates: 1
  schedule_seed: 0
execution:
  backend: local
  trust: trusted
budget:
  max_wall_s: 300
"""

# name -> (iteration it failed, what went wrong, edits to the base declaration)
# Workload-#2 result-contract shapes: held constants declared in the
# declaration but present in the harness only as module constants
# (assignment is not emission), or genuinely emitted as scalars.
W2_CONSTANTS = "\nAC3_SEEDS = (11, 29, 47)\nRUNTIME_REPS = 20\nAC1_SHIFT = 2.5\n"
W2_EMITTED = W2_CONSTANTS + (
    '\nextra = {}\n'
    'extra["AC3_SEEDS"] = len(AC3_SEEDS)\n'
    'extra["RUNTIME_REPS"] = RUNTIME_REPS\n'
    'extra["AC1_SHIFT"] = AC1_SHIFT\n'
    'print(json.dumps(extra))\n'
)


def _w2_project(dest, harness_extra):
    import yaml
    path = demo.create(os.path.join(dest, "w2"), BASE_SCENARIO, protocol=False)
    with open(os.path.join(os.path.dirname(path), "harness", "eval.py"), "a",
              encoding="utf-8") as fh:
        fh.write(harness_extra)
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    doc["validity"]["held_constant"] = ["AC3_SEEDS", "RUNTIME_REPS", "AC1_SHIFT"]
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(doc, fh)
    return path


SHAPES = {
    "known-good": dict(
        iteration=0,
        failure="nothing: the declaration a first run should look like",
        edits=[],
        expect=""),
    "iteration-06-setup-order": dict(
        iteration=6,
        failure="the fork was installed before it was cloned",
        edits=[("run:\n", "setup:\n"
                "  - python3 -m venv {env}/venv\n"
                "  - '{env}/venv/bin/pip install -q {env}/src/mcbdsc'\n"
                "  - git clone https://github.com/example/mcbdsc {env}/src/mcbdsc\n"
                "run:\n")],
        expect="which step 3 creates"),
    "iteration-08-output-contract": dict(
        iteration=8,
        failure="the harness wrote results into the cached environment",
        edits=[(BASE_COMMAND, "command: python3 {harness}/eval.py --out {env}/results.json")],
        expect="invisible to the comparison"),
    "iteration-09-metric-names": dict(
        iteration=9,
        failure="criteria and controls named metrics the harness never emits",
        edits=[("    metric: resolved", "    metric: resolves"),
               ("held_constant: [dataset_size]", "held_constant: [datasetSize]")],
        expect="is named nowhere under the harness"),
    "iteration-10-arm-env-unused": dict(
        iteration=10,
        failure="the command hardcoded the implementation for both arms",
        edits=[(BASE_COMMAND, "command: python3 {harness}/eval.py --impl fork"),
               ("  baseline: {env: {}}", "  baseline: {env: {MCBDSC_IMPL: fork}}"),
               ("  candidate: {env: {}}", "  candidate: {env: {MCBDSC_IMPL: torchuq}}")],
        expect="W#1"),
    "iteration-11-incomparable-arms": dict(
        iteration=11,
        failure="the two arms emitted different result schemas",
        edits=None,                      # a whole declaration, not an edit
        expect="incomparable results"),
}


def build(dest: str, shape: str) -> str:
    """One demo project with one failure shape applied. Returns impact.yaml."""
    if shape == "w2-held-constant":
        return _w2_project(dest, W2_CONSTANTS)
    if shape == "w2-held-constant-emitted":
        return _w2_project(dest, W2_EMITTED)
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape!r}; choose from {', '.join(SHAPES)}")
    path = demo.create(os.path.join(dest, shape), BASE_SCENARIO, protocol=False)
    spec = SHAPES[shape]
    if spec["edits"] is None:
        with open(os.path.join(os.path.dirname(path), "harness", "eval.py"), "w",
                  encoding="utf-8") as fh:
            fh.write(PARITY_HARNESS)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(PARITY_DECLARATION)
        return path
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    for old, new in spec["edits"]:
        if old not in text:
            raise ValueError(f"fixture {shape!r}: the base declaration no longer contains {old!r}")
        text = text.replace(old, new, 1)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def first_declaration_warnings(plan: dict) -> list:
    """The advisory diagnostics the new checks add, apart from the plan's own
    warnings (advisories live beside the digest-covered plan, not in it)."""
    markers = ("setup step", "run/command", "is named nowhere under the harness",
               "W#1", "emission position")
    advisories = (plan.get("advisories") or {}).get("items", [])
    return [w for w in advisories if any(m in w for m in markers)]
