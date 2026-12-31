# Validate

**Know before you merge.**

A new model, retrieval strategy or agent harness can improve one part of your AI system while making another worse.

Validate is an open-source evaluation harness for measuring those tradeoffs. Compare a proposed change against your baseline using your own tests, data and compute. Define what you want to improve, set the requirements your application needs to meet, and capture the evidence behind your decision.

Run locally without a Remyx account. Reuse your evaluation criteria across changes and build a record of what works for your system.

We're developing the Change Evidence Spec alongside Validate so that developers, coding agents and evaluation tools can work with a common format for these results.

[Quickstart](#quickstart) · [See a completed run](#example-peft-optimizer-comparison) · [Read the draft specification](spec/v0.1/SPEC.md) · [Managed Validate](https://remyx.ai/validate)

> Developer alpha (v0.1). Runs locally without a Remyx account. The evidence format is a draft; interfaces may change. Start with code and evaluation scripts you trust.

![Workflow: baseline and candidate use one reviewed evaluation plan; results become a portable evidence record for a human decision.](docs/images/change-evidence.png)

## Quickstart

**Run your first comparison.**

Try a small retrieval comparison on your CPU. You need Git, Python 3.10 or newer, and a POSIX shell (macOS or Linux; CI covers Linux on Python 3.10 and 3.12 and macOS on 3.12). The demo needs no model weights, GPU or API key. Installation requires network access to download the package; the installed demo can run offline.

```bash
uvx --prerelease allow remyx-validate demo
```

Your tests. Your data. Your compute. No account required.

The demo compares two versions of a small support-article retriever on 240 generated queries. A deeper reranking pass retrieves more of the right articles, but exceeds the declared latency limit. The verdict is `FAIL` (guardrail veto). Retrieval accuracy comes from the actual retrieval task; latency and cost in this demo are simulated from operation counts.

`uvx` runs the command in a temporary environment and does not install the CLI. To keep `remyx-validate` on your path, install it into a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --pre remyx-validate
remyx-validate demo
```

Or install from source:

```bash
git clone https://github.com/remyxai/validate.git
cd validate
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
remyx-validate demo
```

The demo writes its project to `validate-demo/`. With the CLI installed (or with the `uvx --prerelease allow` prefix on each command):

```bash
cd validate-demo
remyx-validate report
remyx-validate verify
remyx-validate record --decision revise --reason "Latency over the declared limit"
```

The report and machine-readable evidence are saved under `.validate/runs/`. Try `remyx-validate demo --all --dir validate-fixtures` to see examples of all five verdicts, including the run-order and cache fixtures.

## Evaluate a change in your repository

Start with a pull request or two Git refs. Use an evaluation you already trust: a Python script, a benchmark, or a command that produces metrics. The declaration tells Validate how to run that evaluation and what the result needs to establish.

```bash
mkdir my-eval && cd my-eval
remyx-validate init --pr https://github.com/huggingface/peft/pull/3382
```

`init` pins the PR's merge base and head and writes an `impact.yaml` template. For a local repository, use `init --repo /path/to/repo --baseline main --candidate feature-branch` instead. A pull-request scaffold is written with `execution.trust: review-required`, and `plan` will not accept it until you choose how to run the code. Review the code, setup commands and execution settings before running either version. Add your evaluation script under `harness/` (or use an existing command), and fill in the metric names, targets, guardrails and validity checks in `impact.yaml`.

Here is the criteria portion of a retrieval evaluation declaration (illustrative):

```yaml
criteria:
  - id: resolution
    metric: resolved
    role: target
    direction: higher
    min_improvement: 0.02
  - id: p95_latency
    metric: latency_ms
    role: guardrail
    direction: lower
    aggregate: p95
    max: 800
  - id: cost
    metric: cost_usd
    role: info
    direction: lower
```

For this example, resolution is a proportion, the required improvement is two percentage points, and p95 latency must stay at or below 800 ms. See the [declaration reference](spec/v0.1/SPEC.md) for the full format and the meaning of its uncertainty rules.

Run a command that reports metrics. For per-example metrics, keep the same example IDs across both versions so they can be paired. A harness can write `$VALIDATE_OUTPUT_DIR/results.json`:

```json
{
  "metrics": {"dataset_size": 240},
  "observations": [
    {"unit": "q001", "metrics": {"resolved": 1, "latency_ms": 412, "cost_usd": 0.0004}}
  ]
}
```

A final `METRICS_JSON={...}` line or a flat metric map is also supported. See the [worked PEFT example](examples/peft-riemannian/) for a complete harness and declaration.

### What `plan` catches before anything runs

A first declaration usually fails on the same four things, and none of them is a spec violation, so `plan` reports each as a warning for you to read before approving:

- a `setup:` step that installs from, or runs out of, a path a later step clones or creates — setup runs top to bottom, once per arm, in a fresh checkout and an empty `{env}`;
- a `run:` command that writes results anywhere but `$VALIDATE_OUTPUT_DIR` (say `--out {env}/results.json`) — the comparison only reads `$VALIDATE_OUTPUT_DIR/results.json` or a final `METRICS_JSON=` line, and files written into `{env}` stay in the cached environment for later runs;
- a declared metric, control or witness named nowhere under `harness/` — the run would finish and only then report `missing_metric`;
- an arm variable that differs between the arms but nothing reads.

The last one is worth a second look, because nothing else catches it:

```yaml
# W#1: both arms run the same code, and the comparison reports it as a result
arms:
  baseline: {env: {MCBDSC_IMPL: fork}}
  candidate: {env: {MCBDSC_IMPL: torchuq}}
run:
  command: "{env}/venv/bin/python {harness}/eval.py --impl fork"   # decides what the arms were for
```

The two arms differ only by their variables. If a variable nothing reads is the only difference, the run measures the baseline against itself and reports it like any other outcome. Reference the variable in the command (`--impl "$MCBDSC_IMPL"`), read it in the harness, or drop it.

Two more things only show up when code runs, so the failure message says what to do: a missing dependency (`ModuleNotFoundError` — the runner installs only what `setup:` lists, and a package's own dependencies are not pulled in with it), and installing a cloned checkout without `-e`/`--editable`, which builds a one-time copy instead of the code you are comparing.

Dependencies that may not resolve at all — a CPU-only wheel index with no build for your Python, for instance — are cheapest to catch with a dry run as the first setup step, before anything is half-built:

```yaml
setup:
  - uv pip install --dry-run --python {env}/venv/bin/python torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
  - uv pip install --python {env}/venv/bin/python torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

Nothing is locked either way: pin versions in the setup commands or a lockfile for a repeatable environment. And if the two arms turn out to report different metrics, the run now stops after the first sequence instead of running every attempt and reporting `missing_metric` at the end.

### Review the plan, then run

```bash
remyx-validate validate
remyx-validate plan
```

Inspect the resolved commits, evaluation command, harness, criteria, resource budget and permissions. Copy the displayed plan digest into the next command in place of `YOUR_PLAN_DIGEST` after reviewing it.

```bash
remyx-validate approve YOUR_PLAN_DIGEST
remyx-validate run
remyx-validate report
remyx-validate verify
```

A change to the approved plan requires a new approval. The report includes the baseline and candidate measurements, uncertainty where supported by the sample, validity checks, execution details and the verdict. Run `remyx-validate status` for run history and `remyx-validate cancel` to stop a running evaluation.

### What you get

| Artifact | What it records |
| --- | --- |
| `report.md` | Results, tradeoffs, verdict and limitations for review |
| `evidence.json` | Structured comparison, criteria, identities and provenance |
| `manifest.json` and `declaration.json` | The approved plan and resolved evaluation declaration |
| `observations.jsonl` | The measurements used to compute the comparison |
| `checksums.json` | File digests for checking bundle consistency |
| `.validate/decisions.jsonl` | Your decision, reason and reference to the evidence |

`remyx-validate verify` checks the files, the identities that tie them together, and recomputes the comparison from the observations. A local bundle is self-reported evidence; consistency checks do not prove who ran the evaluation or that the workload measured honestly.

Keep a record of why you chose to ship, revise, hold or drop a change:

```bash
remyx-validate record --decision revise --reason "Improve retrieval within the latency limit"
remyx-validate decisions
```

To prepare a bundle for sharing:

```bash
remyx-validate export --public --output evidence.tar.gz
remyx-validate verify evidence.tar.gz
```

Public export keeps an allowlist of files, removes logs by default and attempts to redact common sensitive strings and local paths. If redaction would alter the declaration, the plan or the observations, the export is refused. Review every exported file before sharing. No upload is performed. Keep credentials out of declarations and results; use only the explicitly approved environment variables required by your evaluation.

## How to read a result

The execution status tells you whether the run finished. Validity checks tell you whether the comparison can support the claim. The verdict applies the criteria you declared. The decision is yours to record separately.

| Verdict | Meaning |
| --- | --- |
| `PASS` | Targets met and guardrails clear under the declared rule |
| `WARN` | A criterion remains uncertain |
| `FAIL` | A target is not met or a guardrail is breached |
| `NO_SIGNAL` | The comparison cannot distinguish a useful signal (for example, the candidate behavior was never activated or a control drifted) |
| `INCOMPLETE` | Execution or required measurement failed, or integrity checks failed |

For latency and throughput, the order the two versions run in matters: a warm cache can give whichever runs second a head start. So for any timing criterion Validate runs every seed in both orders by default, starts each timed attempt in a new process with empty cache directories, and reports the change measured in each order next to the list of attempts in the order they ran. If the two orders disagree by more than the tolerance you declared, that criterion is not assessed. This controls run order and the caches the runner owns. It does not clear the OS page cache or control other load on the machine, and every report lists what was not controlled. See [Comparing latency and throughput](docs/MEASUREMENT.md).

If the independent sampling unit is an example, results are paired by example ID. If it is a seed, results are paired by seed. With one paired unit there is no estimated interval. Cost and latency can be targets, guardrails or informational metrics. The offline result describes the chosen evaluation setup; measure the effect on live users separately.

## Advisories, blocking, and what an approval covers

A plan has three identities, and they change for different reasons:

| Identity | What it is | When it changes |
| --- | --- | --- |
| Build identity | Environment and execution caching (refs, harness tree, image id) | When the build inputs move |
| Plan identity | What was approved | Only on material changes to measurement, execution or decision criteria |
| Diagnostic identity | What the verifier noticed | Whenever the tool's checks change |

An approval binds the **plan identity**, expressed as the `plan_digest`. Advisory diagnostics — the `advisories.items` channel — live *next to* the plan, outside the digest:

- **A wording change or a new advisory check does not invalidate an approval** of an unchanged declaration. The advisories recorded on a plan carry `digest_covered: false` and the tool version that produced them, so a plan document states both what was approved and what the current tool would say about it.
- **The legacy `warnings` list stays inside the digest exactly as it always was.** Plans, approvals and evidence receipts produced before the advisories channel existed verify unchanged; the compat property is tested (`digest(plan minus advisories)` is byte-identical to what older code computed).
- **Blocking conditions are the deliberate exception.** `advisories.blocking` problems do not change the digest either — but the runner re-evaluates blocking rules from live code after the approval check and refuses to execute (`remyx-validate run` exits 3) even when the digest matches. A validity or safety problem discovered after an approval must not become executable just because the plan text did not change. There are currently no blocking rules in the tool; the channel is the extension point, and the discipline is that a rule moves from advisory to blocking only when running anyway would be worse than not running.

Plan identity and execution eligibility are related but distinct properties: the digest answers "is this what was approved?", the blocking check answers "should this execute now?".

One current advisory illustrates the distinction between declaring and observing: `SEED = 42` in a harness establishes that the harness declares a seed; it does not establish that either arm reported it, which is the only thing a comparison can observe. When a `held_constant` or `baseline_expect` name appears in the harness only as an assignment and never in a results-emission position (a quoted results key), the plan carries an advisory saying so. Static inspection cannot see dynamically built result keys, so this stays advisory — and the runtime comparability check that ends the run `INCOMPLETE` on a missing or non-scalar key is unchanged.

## Example: PEFT optimizer comparison

We used Validate to evaluate [huggingface/peft#3382](https://github.com/huggingface/peft/pull/3382), a contribution that adds a Riemannian-preconditioned LoRA optimizer. We wanted to see whether the proposed optimizer would reach a lower evaluation loss than AdamW at the same step budget.

Both versions train a LoRA adapter on a synthetic teacher-student task. We held the data, initialization, learning rate (2e-3) and training steps (400) constant across five paired seeds on CPU. An activation witness checks that the candidate arm used the preconditioned optimizer.

![Recorded PEFT comparison: mean evaluation loss 0.004214 versus 0.006574; throughput 829 versus 540 steps per second. The target was not met on this synthetic task.](docs/images/peft-comparison.png)

| Measure | AdamW | Riemannian | Paired difference (95% interval) |
| --- | ---: | ---: | --- |
| Final evaluation loss | 0.004214 | 0.006574 | +0.00236 [0.001489, 0.003230] |
| Training throughput (steps/s) | 828.9 | 539.9 | -289.0 [-289.9, -288.1] |

The candidate ended with a higher loss on every seed in this recorded run. The target was not met. Throughput was also lower. This is a small synthetic benchmark at one learning rate, not a reproduction of the paper's main results. The next comparison we'd run is a learning-rate sweep to examine stability across learning rates.

The recorded run above is from the first release, which ran each seed in one order. A second recorded run repeats it the way Validate now treats timing metrics by default, with every seed in both orders and empty cache directories before each attempt. Throughput is lower by 295.4 steps/s [-303.7, -287.0] whichever version runs first. The two orders differ by 4.1 steps/s [-6.9, 15.0], inside the 5% tolerance declared beforehand. A small order effect cannot be ruled out with five seeds, and the OS page cache and machine load were not controlled. [Read that report](examples/peft-riemannian/sample-evidence-crossover/report.md).

[Read the evidence report](examples/peft-riemannian/sample-evidence/report.md) · [Inspect the harness and reproduce the comparison](examples/peft-riemannian/)

From the repository root, verify the recorded bundle without installing PyTorch or running the benchmark again:

```bash
remyx-validate verify examples/peft-riemannian/sample-evidence
```

Verification checks the recorded evidence; reproduction runs the evaluation again. The committed result is recorded on one machine and has not been independently reproduced. The reproduction guide requires `uv`, Python 3.12 and network access for the initial PEFT and CPU PyTorch setup.

## The Change Evidence Spec

A result is easier to build on when it keeps its context: what changed, what the team wanted to measure, how it was measured, what happened and what the team decided.

We're publishing a draft, versioned [Change Evidence Spec](spec/v0.1/SPEC.md) and JSON schemas for that record. The local runner is one producer. We want other evaluation tools and coding agents to be able to produce and consume the same evidence without depending on a Remyx account. The deployment/outcome schema is a draft; this release does not collect production outcomes or recommend subsequent changes.

| Object | What it keeps |
| --- | --- |
| Change | Baseline, candidate and hypothesis |
| Declaration | Evaluation question, criteria, method and validity checks |
| Execution | Resolved plan, run and attempt identities |
| Observation / comparison | Measurements, paired differences, uncertainty and verdict |
| Decision | What a person chose and why |
| Deployment / outcome | A future link to a deployed change and observed outcomes (draft) |

Review [the spec's open questions](spec/v0.1/SPEC.md#open-questions-for-review), open an issue with an evaluation format or use case we should support, or contribute a fixture that exercises the contract. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Local execution and trust

Use the local subprocess backend only with code, setup commands and harnesses you trust. It runs with your user's file and network access. Docker support is experimental in this alpha; untrusted declarations get no network and no host variables by default. Container isolation is limited, setup can require network access, and the workload can influence its own measurements. Do not use this release as a security boundary for hostile PR code or on a machine containing sensitive credentials. Read the [threat model](docs/THREAT_MODEL.md) and [security reporting policy](SECURITY.md).

The tool does not send evidence to Remyx or collect telemetry. Git fetches, dependency installation, and any external model or data calls made by your evaluation are separate network activity. Reported-cost caps are checked against metrics emitted by the harness after attempts; they are not guaranteed spending limits. Set provider-side limits when making paid API calls.

## Where it fits

**Measure the impact of your next AI change.**

| Open source | Managed Validate |
| --- | --- |
| **Run your own evaluations.** Bring your evaluation scripts, define your criteria, run comparisons on your infrastructure and retain portable evidence. | **Automate your evaluations.** Validate prepares the evaluation for review, configures the environment, runs the comparison and returns evidence to your pull request. |
| Run locally without a Remyx account. | [Evaluate a PR](https://remyx.ai/validate). |

The [Change Evidence Spec](spec/v0.1/SPEC.md) is a proposed common format for recording evaluations and decisions. We're working toward interoperability between the standalone runner, managed Validate and other producers. The standalone and managed implementations are separate in this alpha. Shared-core parity and direct bundle import are planned, not available today.

[Outrider](https://github.com/remyxai/outrider) is available separately for finding and drafting promising changes.

## Contribute

Try the runner on a change you're already considering. Tell us what you measured, which tools you used, and what was missing from the evidence. You do not need to share your private data or results to report an issue.

- [Report a problem or suggest a spec change](https://github.com/remyxai/validate/issues)
- [Contribution guidelines](CONTRIBUTING.md)
- [Security policy](SECURITY.md)

## License

Apache 2.0. See [LICENSE](LICENSE).
