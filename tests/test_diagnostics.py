"""The first-declaration tax: what a plan can see before anything runs.

A real parity-versus-oracle declaration took twelve iterations to reach a valid
run. Four of them - a setup step ahead of the step that creates what it
installs, results written into `{env}`, metric names the harness never emits,
and a command that hardcodes what the arm variables were for - were visible
without executing anything. The fifth, two arms emitting different result
schemas, is a property of the code that runs, so it is caught at the first
sequence instead of after all of them. Each is reconstructed in
`first_declaration_fixtures.py`.
"""
import os

import pytest

from remyx_validate import bundle, demo, diagnostics, plan as planmod, runner as runmod
from conftest import load_evidence
import first_declaration_fixtures as fx

# The shapes the plan can see, and the one it cannot.
PLAN_TIME_SHAPES = ["iteration-06-setup-order", "iteration-08-output-contract",
                    "iteration-09-metric-names", "iteration-10-arm-env-unused"]
QUIET_SCENARIOS = ["positive", "guardrail", "drift", "uncertain", "carryover", "reset-hook"]


@pytest.fixture
def declared(tmp_path):
    """One failure shape as a built project. Returns the impact.yaml path."""

    def _build(shape):
        return fx.build(str(tmp_path / "shapes"), shape)

    return _build


def _edit(path, change):
    with open(path, encoding="utf-8") as fh:
        text = change(fh.read())
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _approved(path):
    project = os.path.dirname(path)
    plan = planmod.build(path)
    planmod.save(project, plan)
    planmod.approve(project, plan["plan_digest"], "test")
    return plan


@pytest.mark.parametrize("name", QUIET_SCENARIOS)
def test_a_declaration_that_works_gets_no_new_warning(tmp_path, name):
    """The shipped fixtures are the regression line, including `drift`, whose
    arm variable is read by the harness rather than spelled out in the command,
    and `carryover`, whose variables are identical in both arms."""
    assert fx.first_declaration_warnings(planmod.build(demo.create(str(tmp_path / name), name))) == []


def test_the_known_good_of_the_failure_family_stays_silent(declared):
    assert fx.first_declaration_warnings(planmod.build(declared("known-good"))) == []


@pytest.mark.parametrize("shape", PLAN_TIME_SHAPES)
def test_each_failure_shape_is_a_warning_on_the_plan(declared, shape):
    warnings = fx.first_declaration_warnings(planmod.build(declared(shape)))
    assert any(fx.SHAPES[shape]["expect"] in w for w in warnings), warnings


@pytest.mark.parametrize("shape", PLAN_TIME_SHAPES)
def test_each_warning_says_what_and_where(declared, shape):
    """A warning that does not name the step, the command or the metric costs
    another iteration to localise."""
    for w in fx.first_declaration_warnings(planmod.build(declared(shape))):
        assert any(token in w for token in ("setup step", "run/command", "`resolves`",
                                            "`datasetSize`", "`MCBDSC_IMPL`")), w


def test_plan_warnings_and_digest_are_reproducible(declared):
    """The warnings are part of the plan a person approves, so they are as
    reproducible as the rest of it, checkout grep included."""
    first = planmod.build(declared("iteration-10-arm-env-unused"))
    second = planmod.build(declared("iteration-10-arm-env-unused"))
    assert first["warnings"] == second["warnings"]
    assert first["plan_digest"] == second["plan_digest"]


# ── arm variables: the degenerate comparison, and what may not be flagged ───

def test_the_hardcoded_flag_is_named_as_the_culprit(declared):
    """`--impl fork` in the command is the shape that cost the whole run: the
    warning has to say the command overrides the arms, not only that the
    variable is unread."""
    warnings = fx.first_declaration_warnings(planmod.build(declared("iteration-10-arm-env-unused")))
    assert any("W#1" in w and "`--impl`" in w for w in warnings), warnings


def test_running_the_interpreter_out_of_env_is_not_an_output_problem():
    """`{env}` exists so the run command can use the environment setup built;
    only a path the command names as an output location is the comparison's
    business."""
    for command in ("{env}/venv/bin/python {harness}/bench.py",
                    "python3 {harness}/eval.py --output json",
                    "python3 {harness}/eval.py --out $VALIDATE_OUTPUT_DIR/results.json",
                    "python3 {harness}/eval.py --json-report-file report.json"):
        assert diagnostics.output_contract_warnings(command) == [], command


def test_a_clone_above_its_install_is_not_flagged(declared):
    """The same three steps in the order that works say nothing."""
    path = declared("iteration-06-setup-order")
    _edit(path, lambda t: t.replace(
        "  - python3 -m venv {env}/venv\n"
        "  - '{env}/venv/bin/pip install -q {env}/src/mcbdsc'\n"
        "  - git clone https://github.com/example/mcbdsc {env}/src/mcbdsc\n",
        "  - python3 -m venv {env}/venv\n"
        "  - git clone https://github.com/example/mcbdsc {env}/src/mcbdsc\n"
        "  - '{env}/venv/bin/pip install -q {env}/src/mcbdsc'\n"))
    assert not any("setup step" in w for w in planmod.build(path)["warnings"])


def test_a_variable_read_only_inside_the_checkouts_is_not_flagged(declared):
    """The recommended shape: a default-off flag turned on for the candidate
    and read by the repository, not by the command or the harness."""
    path = declared("known-good")

    def flag_on(text):
        return text.replace("  baseline: {env: {}}", "  baseline: {env: {ENABLE_RERANK: '0'}}") \
                   .replace("  candidate: {env: {}}", "  candidate: {env: {ENABLE_RERANK: '1'}}")

    _edit(path, flag_on)
    assert not any("W#1" in w for w in planmod.build(path)["warnings"])


def test_a_variable_a_runtime_reads_itself_is_not_flagged(declared):
    """Thread and device pinning is consumed by the libraries and named
    nowhere; warning on it would be noise on every GPU change."""
    path = declared("known-good")

    def pin(text):
        return text.replace("  baseline: {env: {}}", "  baseline: {env: {CUDA_VISIBLE_DEVICES: '0'}}") \
                   .replace("  candidate: {env: {}}", "  candidate: {env: {CUDA_VISIBLE_DEVICES: '1'}}")

    _edit(path, pin)
    assert not any("W#1" in w for w in planmod.build(path)["warnings"])


# ── iteration 11: stop when the arms cannot be compared ─────────────────────

def test_a_schema_only_one_arm_reports_stops_after_the_first_sequence(declared):
    """Eight measured attempts were planned and the oracle never reports
    `parity`, so none of them could have been paired. The run stops after the
    first sequence and names the metric and the arm."""
    path = declared("iteration-11-incomparable-arms")
    plan = _approved(path)
    summary = runmod.Runner(path).run()
    ev = load_evidence(summary)
    assert len(ev["execution"]["attempts"]) == 2 < len(plan["schedule"])
    assert summary["execution_status"] == "FAILED" and summary["verdict"] == "INCOMPLETE"
    assert "`parity`" in summary["detail"] and "baseline" in summary["detail"]
    assert "stopped after 2 of 8" in summary["detail"]
    assert bundle.verify(summary["run_dir"])["ok"]


def test_a_metric_neither_arm_reports_still_runs_to_the_end(declared):
    """The symmetric case is not this check's business: the run completes and
    the comparison reports `missing_metric`, exactly as before."""
    path = declared("iteration-09-metric-names")
    _approved(path)
    summary = runmod.Runner(path).run()
    assert summary["execution_status"] == "COMPLETED" and summary["verdict"] == "INCOMPLETE"
    assert "missing_metric:resolution_rate" in summary["reasons"]
    assert len(load_evidence(summary)["execution"]["attempts"]) == 2


def test_an_info_metric_one_arm_omits_does_not_stop_the_run(tmp_path):
    """An info criterion is never gated, so one arm not reporting it must not
    become an execution failure either."""
    path = fx.build(str(tmp_path / "p"), "iteration-11-incomparable-arms")
    project = os.path.dirname(path)
    with open(os.path.join(project, "harness", "eval.py"), "w", encoding="utf-8") as fh:
        fh.write(fx.PARITY_HARNESS.replace(
            'if mode == "fork":\n    metrics["parity"] = 1.0 - 0.05 * seed\n'
            'else:\n    metrics["oracle_exact"] = 1.0',
            'metrics["score"] = 1.0 if mode == "fork" else 0.9\n'
            'if mode != "fork":\n    metrics["oracle_exact"] = 1.0'))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(fx.PARITY_DECLARATION.replace(
            "  - id: parity_vs_oracle\n    metric: parity\n    role: target",
            "  - id: gain\n    metric: score\n    role: target").replace(
            "criteria:\n", "criteria:\n  - id: oracle_only\n    metric: oracle_exact\n"
                           "    role: info\n    direction: higher\n"))
    plan = _approved(path)
    summary = runmod.Runner(path).run()
    ev = load_evidence(summary)
    assert summary["execution_status"] == "COMPLETED"
    assert len(ev["execution"]["attempts"]) == len(plan["schedule"])
    assert summary["verdict"] == "PASS", summary["reasons"]


# ── hints on the failures that have to be executed to be seen ──────────────

def test_a_failing_install_of_a_checkout_says_what_editable_is_for(run_scenario):
    summary, _ = run_scenario("positive", edit=lambda t: t.replace(
        "run:\n", "setup:\n  - '{env}/venv/bin/pip install -q {env}/src/mcbdsc'\nrun:\n"))
    assert summary["execution_status"] == "PREFLIGHT_FAILED"
    assert "setup step 0" in summary["detail"]
    assert "without `-e`/`--editable`" in summary["detail"]


def test_a_missing_dependency_points_at_setup(run_scenario):
    summary, _ = run_scenario("positive", edit=lambda t: t.replace(
        "command: python3 {harness}/eval.py",
        'command: python3 -c "import not_a_real_module_xyz"'))
    assert summary["execution_status"] == "FAILED"
    assert "No module named 'not_a_real_module_xyz'" in summary["detail"]
    assert "Add the missing import to `setup:`" in summary["detail"]


def test_w2_result_contract_replay(tmp_path):
    """Workload-#2's three result-contract iterations, replayed.

    Run 1 cost a full validate execution to discover that held-constant
    names must be EMITTED by the harness; the assignment-only shape is now
    an advisory at plan time. Run 2 (emitted as a list rather than a scalar)
    is NOT statically detectable — the emission position exists — and stays
    with the mandatory run-time held-constant check.
    """
    import os
    import yaml
    path = fx.build(tmp_path, "w2-held-constant")
    warnings = fx.first_declaration_warnings(planmod.build(path))
    joined = "\n".join(warnings)
    assert "AC3_SEEDS" in joined and "RUNTIME_REPS" in joined
    assert all("emission position" in w for w in warnings if "AC3_SEEDS" in w
               or "RUNTIME_REPS" in w)
    # the control: genuinely emitted scalars stay silent (no false positive)
    good = fx.build(tmp_path, "w2-held-constant-emitted")
    assert not any("emission position" in w
                   for w in fx.first_declaration_warnings(planmod.build(good)))
