"""Identity separation: what an approval binds vs what diagnostics noticed.

Three identities, three change rules (see README "Advisories, blocking and
what an approval covers"):

  build identity      environment/execution caching — changes with the build
  plan identity       what was approved — changes only with material changes
                      to measurement, execution or decision criteria
  diagnostic identity what the verifier noticed — changes with the tool

An approval binds the PLAN identity. Advisory diagnostics live outside it:
rewording a check, or adding one, must not silently invalidate an approval of
an unchanged declaration. Blocking conditions are the deliberate exception —
they are re-evaluated from live code at run time so a problem discovered after
an approval cannot be executed just because the digest still matches.
"""
import copy
import json
import os
from unittest import mock

import pytest

from remyx_validate import plan as planmod
from remyx_validate import diagnostics

import first_declaration_fixtures as fx


@pytest.fixture()
def declaration(tmp_path):
    path = fx.build(tmp_path, "known-good")
    yield path


def _advisory_free(plan):
    """The digest-covered projection: the plan as it existed before the
    advisories channel (historical plans have no `advisories` key at all)."""
    return {k: v for k, v in plan.items() if k != "advisories"}


def test_advisories_do_not_change_the_digest(declaration):
    """Adding, removing or rewording advisory items leaves the digest — what
    the approval binds — untouched."""
    base = planmod.build(declaration)
    with mock.patch.object(diagnostics, "plan_warnings",
                           return_value=["a reworded advisory"]):
        changed = planmod.build(declaration)
    assert changed["advisories"]["items"] == ["a reworded advisory"]
    assert base["advisories"]["items"] != changed["advisories"]["items"]
    assert changed["plan_digest"] == base["plan_digest"]


def test_legacy_warnings_still_change_the_digest(declaration):
    """The pre-existing `warnings` list stays inside the digest exactly as it
    always was: the compatibility contract is preserved, not redefined."""
    base = planmod.build(declaration)
    plan = copy.deepcopy(base)
    plan["warnings"] = plan["warnings"] + ["legacy-channel change"]
    from remyx_validate.canonical import digest
    assert digest(_advisory_free(plan)) != base["plan_digest"]


def test_approval_survives_advisory_growth(declaration, tmp_path):
    """The user-visible property: an approved plan stays approved after the
    tool's advisory diagnostics change; it stops being approved after a
    material declaration change."""
    project = os.path.dirname(os.path.abspath(declaration))
    base = planmod.build(declaration)
    planmod.save(project, base)
    planmod.approve(project, base["plan_digest"], "test")
    with mock.patch.object(diagnostics, "plan_warnings",
                           return_value=["new advisory from a newer tool"]):
        grown = planmod.build(declaration)
    assert planmod.approval(project, grown["plan_digest"]) is not None

    # material change: a criterion threshold
    import yaml
    raw = open(declaration).read()
    doc = yaml.safe_load(raw)
    target = next(c for c in doc["criteria"] if "max" in c or "min" in c)
    key = "max" if "max" in target else "min"
    target[key] = float(target[key]) / 2
    open(declaration, "w").write(yaml.safe_dump(doc))
    material = planmod.build(declaration)
    assert material["plan_digest"] != base["plan_digest"]
    assert planmod.approval(project, material["plan_digest"]) is None


def test_blocking_diagnostic_refuses_run_despite_matching_digest(declaration):
    """A blocking condition discovered after approval cannot be executed by
    digest equality: the runner re-evaluates blocking from live rules."""
    from remyx_validate import runner as runmod
    project = os.path.dirname(os.path.abspath(declaration))
    plan = planmod.build(declaration)
    planmod.save(project, plan)
    planmod.approve(project, plan["plan_digest"], "test")
    with mock.patch.object(diagnostics, "blocking_problems",
                           return_value=["synthetic blocking condition"]):
        r = runmod.Runner(declaration)
        with pytest.raises(planmod.Blocked) as exc:
            r.run()
    assert exc.value.plan["plan_digest"] == plan["plan_digest"]
    assert "synthetic blocking condition" in str(exc.value)


def test_historical_plan_without_advisories_still_digests(declaration):
    """Compatibility: a plan document produced before the advisories channel
    existed (no `advisories` key) digests to the same value under the new
    code — existing approvals and evidence receipts keep verifying."""
    plan = planmod.build(declaration)
    assert "advisories" in plan
    from remyx_validate.canonical import digest
    historical = _advisory_free(copy.deepcopy(plan))
    assert "advisories" not in historical
    # the digest never covers the digest field itself, then or now
    assert digest({k: v for k, v in historical.items()
                   if k != "plan_digest"}) == plan["plan_digest"]


def test_held_constant_emission_advisory_fires_for_assignment_only():
    """The workload-#2 failure shape: a held constant named only as a module
    constant. Assignment is not emission — advisory, not blocking."""
    d = {"validity": {"held_constant": ["AC3_SEEDS"], "baseline_expect": []}}
    text = "AC3_SEEDS = (11, 29, 47)\nprint('done')"
    out = diagnostics.held_constant_emission_warnings(d, text)
    assert len(out) == 1 and "AC3_SEEDS" in out[0]
    assert "INCOMPLETE" in out[0]

    emitted = 'AC3_SEEDS = 3\nresults["AC3_SEEDS"] = AC3_SEEDS'
    assert diagnostics.held_constant_emission_warnings(d, emitted) == []

    dynamic = "for name in NAMES:\n    results[name] = compute(name)"
    out = diagnostics.held_constant_emission_warnings(d, dynamic)
    # never mentioned at all -> the existing metric-name check covers it; this
    # check stays silent rather than double-reporting
    assert out == []
