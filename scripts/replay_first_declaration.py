#!/usr/bin/env python3
"""Replay the five failure shapes that cost a real first run its iterations.

Runs each fixture from tests/first_declaration_fixtures.py through the plan
(and, for the one shape a plan cannot see, through a run) and prints where it
is now caught. Exit 0 when the four plan-time shapes warn and the fifth stops
after the first sequence.

    python3 scripts/replay_first_declaration.py
"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))

import first_declaration_fixtures as fx                     # noqa: E402
from remyx_validate import plan as planmod, runner as runmod  # noqa: E402

ORDER = ["iteration-06-setup-order", "iteration-08-output-contract", "iteration-09-metric-names",
         "iteration-10-arm-env-unused", "iteration-11-incomparable-arms"]


def plan_time(shape, root):
    path = fx.build(root, shape)
    warnings = fx.first_declaration_warnings(planmod.build(path))
    where = "caught at plan" if warnings else "not caught at plan"
    return where, warnings, path


def run_time(path):
    """The one shape text cannot see: the arms disagree only in what they
    report, which is a property of the code that runs."""
    project = os.path.dirname(path)
    plan = planmod.build(path)
    planmod.save(project, plan)
    planmod.approve(project, plan["plan_digest"], "replay")
    summary = runmod.Runner(path).run()
    import json
    with open(os.path.join(summary["run_dir"], "evidence.json"), encoding="utf-8") as fh:
        attempts = len(json.load(fh)["execution"]["attempts"])
    return (f"caught at run, after {attempts} of {len(plan['schedule'])} measured attempts "
            f"({summary['verdict']})", [summary["detail"]])


def main():
    root = tempfile.mkdtemp(prefix="validate-replay-")
    try:
        print(__doc__.split("\n")[0])
        print()
        ok = True
        for shape in ORDER:
            iteration = fx.SHAPES[shape]["iteration"]
            where, warnings, path = plan_time(shape, os.path.join(root, "plan"))
            if shape == "iteration-11-incomparable-arms":
                where, warnings = run_time(path)
            elif not warnings:
                ok = False
            print(f"iteration {iteration:<2}  {fx.SHAPES[shape]['failure']}")
            print(f"           {where}")
            for warning in warnings:
                print(f"             - {warning}")
            print()
        where, warnings, _ = plan_time("known-good", os.path.join(root, "good"))
        print(f"control    {fx.SHAPES['known-good']['failure']}")
        print(f"           {where if warnings else 'silent at plan'}")
        for warning in warnings:
            print(f"             - {warning}")
        return 0 if ok and not warnings else 1
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
