"""Checks for the ways a first declaration usually fails.

A declaration can be valid against the schema and still be wrong in ways only
a full round of execution reveals: a setup step that runs before the step that
creates what it installs, results written where the comparison cannot read
them, a metric name the harness never reports, an arm variable nothing reads.
Each costs one build-run-diagnose iteration to discover and none is a spec
violation, so they are warnings on the plan a person reviews, not errors on
the declaration. Only the comparability check in the runner stops anything,
and it stops a run that was already going to end INCOMPLETE.

Everything here is a heuristic over text: the setup commands, the run command,
the harness files and, for arm variables, the two checkouts. A warning that is
wrong is a nuisance; the failure it predicts is a wasted run, so the checks
stay narrow and say what they assumed.
"""
from __future__ import annotations

import os
import re
import shlex

from . import gitops

MAX_SCAN_BYTES = 4 * 1024 * 1024   # a harness file larger than this is data, not code
MAX_LOG_TAIL = 64 * 1024

# W#1 is the silent one: the arms differ only by a variable nothing reads, so
# both run the same code and the comparison measures baseline against baseline.
W1 = ("W#1: the two arms would run the same code, and a comparison of a change "
      "against itself is reported as a normal result")

# Variables a runtime or a library reads, not the workload's own code: they are
# consumed without ever being named in a command, a harness or a source file.
TOOL_CONSUMED = {
    "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_LAUNCH_BLOCKING",
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TOKENIZERS_PARALLELISM", "PYTHONHASHSEED",
    "PYTHONPATH", "PYTHONWARNINGS", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "TMPDIR",
    "XDG_CACHE_HOME", "XDG_DATA_HOME", "HF_HOME", "TORCH_HOME", "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE",
}

# A declared path root, however the command spells it: the placeholder the plan
# substitutes, or the variable the backend exports for the same directory.
PLACEHOLDER_ROOTS = {
    "{env}": "env", "$VALIDATE_ENV_DIR": "env", "${VALIDATE_ENV_DIR}": "env",
    "{repo}": "repo", "$VALIDATE_REPO_DIR": "repo", "${VALIDATE_REPO_DIR}": "repo",
    "{output}": "output", "$VALIDATE_OUTPUT_DIR": "output", "${VALIDATE_OUTPUT_DIR}": "output",
    "{harness}": "harness", "$VALIDATE_HARNESS_DIR": "harness", "${VALIDATE_HARNESS_DIR}": "harness",
}

# program (and subcommand words) -> (index of the first argument that can name
# what is created, only the last such argument is a path). Commands that do not
# create a directory are absent on purpose: a false creation is a missed warning.
_CREATORS = {
    ("git", "clone"): (2, True),
    ("hg", "clone"): (2, True),
    ("svn", "checkout"): (2, True),
    ("svn", "co"): (2, True),
    ("gh", "repo", "clone"): (3, True),
    ("mkdir",): (1, False),
    ("virtualenv",): (1, True),
    ("degit",): (1, True),
    ("cp",): (1, True),
    ("mv",): (1, True),
}

_INSTALLERS = ("pip", "pip3", "uv", "conda", "poetry")
_SEPARATORS = re.compile(r"&&|\|\||[;|\n]")
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PROGRAM = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_OUTPUT_FLAG = re.compile(r"^(?:-[oO](?=$|=)|--[A-Za-z0-9_-]*(?:out|result|save|dump)[A-Za-z0-9_-]*(?=$|=))")
_MISSING_MODULE = re.compile(r"No module named '([A-Za-z0-9_.]+)'")


# ── shared parsing ─────────────────────────────────────────────────────────

def _sub_commands(command: str) -> list:
    """The shell commands inside one setup or run line, in the order they run."""
    out = []
    for part in _SEPARATORS.split(command):
        try:
            tokens = shlex.split(part)
        except ValueError:      # an unbalanced quote is the declaration's problem, not ours
            tokens = part.split()
        if tokens:
            out.append(tokens)
    return out


def _head(tokens: list) -> str:
    for token in tokens:
        if not _ASSIGNMENT.match(token):
            return token
    return ""


def _program_name(tokens: list) -> str:
    """`git` from `git clone x`, `pip` from `{env}/venv/bin/pip install x`."""
    return os.path.basename(_head(tokens)) if _head(tokens) else ""


def _path_key(token: str, loose: bool = False):
    """A token as (root, subpath) when it names a place setup can create.

    Absolute paths, URLs and shell variables the runner does not define have no
    root to compare against and are ignored. `loose` also accepts a bare
    relative name, for the argument of a command that creates it.
    """
    if not token or token.startswith("-") or "://" in token:
        return None
    for marker, root in PLACEHOLDER_ROOTS.items():
        if token == marker:
            return (root, "")
        if token.startswith(marker + "/"):
            rest = os.path.normpath(token[len(marker) + 1:])
            return (root, "" if rest == "." else rest)
    if token.startswith(("/", "~")) or (token.startswith("$") and not token.startswith("${")):
        return None
    if token.startswith(("./", "../")) or "/" in token or (loose and _PROGRAM.match(token)):
        rest = os.path.normpath(token)
        return ("repo", "" if rest == "." else rest)
    return None


def _created_keys(tokens: list) -> list:
    """Paths this command brings into existence, as path keys."""
    name = _program_name(tokens)
    if name in ("python", "pypy", "pypy3") or name.startswith("python3."):
        module = tokens[tokens.index("-m") + 1:tokens.index("-m") + 2] if "-m" in tokens else []
        return _argument_keys(tokens, tokens.index("-m") + 2, last=True) if module == ["venv"] else []
    if name == "uv":
        return _argument_keys(tokens, 2, last=True) if tokens[1:2] == ["venv"] else []
    for words, (start, last) in _CREATORS.items():
        if tuple(tokens[:len(words)]) == words:
            return _argument_keys(tokens, start, last=last)
    return []


def _argument_keys(tokens: list, start: int, last: bool) -> list:
    args = [t for t in tokens[start:] if not t.startswith("-")]
    if last:
        args = args[-1:]
    return [key for key in (_path_key(t, loose=True) for t in args) if key]


def _is_installer(tokens: list) -> bool:
    name = _program_name(tokens)
    if name in _INSTALLERS:
        return True
    if name.startswith("python3.") or name in ("python", "pypy", "pypy3"):
        if "-m" in tokens:
            return tokens[tokens.index("-m") + 1:tokens.index("-m") + 2] == ["pip"]
    return False


def _used_keys(tokens: list) -> list:
    """(path key, as written) for what this command needs to already exist: the
    program it runs out of, and the local targets of a package install."""
    out = []
    key = _path_key(_head(tokens))
    if key:
        out.append((key, _head(tokens)))
    if "install" in tokens and _is_installer(tokens):
        for token in tokens[tokens.index("install") + 1:]:
            key = _path_key(token)
            if key:
                out.append((key, token))
    return out


def _show_command(command: str) -> str:
    return command if len(command) <= 60 else command[:57] + "…"


def harness_text(harness_dir) -> str:
    """Everything under the harness as one blob of text, for name lookups.

    Only names are looked for, so a data file in the harness costs a read and
    cannot change the answer. Files that are not text decode to garbage and
    simply match nothing.
    """
    if not harness_dir:
        return ""
    parts = []
    for base, dirs, names in os.walk(harness_dir):
        dirs.sort()
        for name in sorted(names):
            path = os.path.join(base, name)
            try:
                if os.path.getsize(path) > MAX_SCAN_BYTES:
                    continue
                with open(path, "rb") as fh:
                    parts.append(fh.read(MAX_SCAN_BYTES).decode("utf-8", errors="replace"))
            except OSError:
                continue
    return "\n".join(parts)


# ── setup ordering ─────────────────────────────────────────────────────────

def setup_order_warnings(setup: list) -> list:
    """A step that installs from, or runs out of, a path a later step creates.

    Setup runs once per arm, top to bottom, in a fresh checkout and an empty
    `{env}`. Nothing else orders it, so a clone below its install fails on both
    arms after whatever came before it has already run.
    """
    creations = {}
    for number, command in enumerate(setup, start=1):
        for tokens in _sub_commands(command):
            for key in _created_keys(tokens):
                creations.setdefault(key, number)
    out = []
    for number, command in enumerate(setup, start=1):
        seen = set()
        for tokens in _sub_commands(command):
            for key, shown in _used_keys(tokens):
                if key in seen:
                    continue
                seen.add(key)
                maker = _creator_of(key, creations)
                if maker and maker > number:
                    out.append(
                        f"setup step {number} uses `{shown}`, which step {maker} creates. Setup runs "
                        "top to bottom once per arm, so this step sees a path that is not there yet; "
                        f"move step {maker} above step {number}. (`{_show_command(command)}`)")
    return out


def _creator_of(key, creations) -> int:
    """The step that creates `key`, or a directory containing it. The checkout
    roots themselves exist before any step runs and never count."""
    if key in creations:
        return creations[key]
    root, sub = key
    if not sub:
        return 0
    for (croot, csub), number in creations.items():
        if croot == root and csub and (sub + "/").startswith(csub + "/"):
            return number
    return 0


# ── output contract ────────────────────────────────────────────────────────

def output_contract_warnings(command: str) -> list:
    """A run command that writes results anywhere but the output directory.

    The comparison reads `$VALIDATE_OUTPUT_DIR/results.json` or a final
    `METRICS_JSON=` line and nothing else. Results written elsewhere are
    invisible to it, and anything written into `{env}` survives in an
    environment the next run reuses. Only paths the command itself declares as
    output locations are considered: running the interpreter out of `{env}` is
    what `{env}` is for.
    """
    out = []
    for target in _output_targets(command):
        if "$VALIDATE_OUTPUT_DIR" in target or "{output}" in target:
            continue
        if "{env}/" in target or "$VALIDATE_ENV_DIR" in target:
            out.append(f"run/command writes results to `{target}`, inside `{{env}}`. Results there are "
                       "invisible to the comparison, which reads $VALIDATE_OUTPUT_DIR/results.json or "
                       "a final METRICS_JSON line, and they stay in the cached environment for later "
                       "runs; under the docker backend the environment is read-only while the command "
                       "runs. Write to $VALIDATE_OUTPUT_DIR instead.")
        else:
            out.append(f"run/command writes results to `{target}`. The comparison only reads "
                       "$VALIDATE_OUTPUT_DIR/results.json or a final METRICS_JSON line, so this run "
                       "would end INCOMPLETE with no results. Point the harness at "
                       "$VALIDATE_OUTPUT_DIR.")
    return out


def _output_targets(command: str) -> list:
    """Literal output paths in the command: the value of an output flag, or any
    argument naming results.json. Values that are not paths (`--json-format
    compact`) are not output locations."""
    tokens = command.split()
    out = []
    for i, token in enumerate(tokens):
        value = None
        if _OUTPUT_FLAG.match(token):
            value = token.split("=", 1)[1] if "=" in token else (tokens[i + 1] if i + 1 < len(tokens) else None)
        elif "results.json" in token:
            value = token
        if value and not value.startswith("-") and re.search(r"[/.{$]", value) and value not in out:
            out.append(value)
    return out


# ── declared metric names ──────────────────────────────────────────────────

def declared_metrics(d: dict, gating_only: bool = False) -> dict:
    """Every metric the declaration needs from the harness, and what needs it.

    With `gating_only`, only the ones whose absence already makes the run
    INCOMPLETE: a gating criterion, a control or a witness. An info criterion
    that one arm does not report is reported as such and never gated, so it
    must not stop a run either.
    """
    out = {}
    for c in d["criteria"]:
        if gating_only and c["role"] == "info":
            continue
        out.setdefault(c["metric"], f"criterion `{c['id']}`" if c["role"] != "info"
                       else f"info criterion `{c['id']}`")
    v = d["validity"]
    for item in v["activation"]:
        out.setdefault(item["metric"], "activation witness")
    for name in v["held_constant"]:
        out.setdefault(name, "held-constant control")
    for item in v["baseline_expect"]:
        out.setdefault(item["metric"], "baseline expectation")
    return out


def metric_name_warnings(d: dict, text: str) -> list:
    """A declared metric named nowhere under the harness.

    The harness is the thing that reports metrics, so a name it never mentions
    is a typo until proven otherwise. Only checked when a harness is declared;
    with none, the run command names whatever reports them.
    """
    if not text:
        return []
    out = []
    for metric, what in sorted(declared_metrics(d).items()):
        if any(re.search(r"\b" + re.escape(spelling) + r"\b", text)
               for spelling in _spellings(metric)):
            continue
        out.append(f"declared metric `{metric}` ({what}) is named nowhere under the harness. If the "
                   "harness reports it under another name, fix the declaration; if it builds the name "
                   "at runtime or reports it from the repository, ignore this. Otherwise every "
                   f"attempt runs and the comparison ends INCOMPLETE on `{metric}`.")
    return out


def _spellings(metric: str) -> list:
    """A fingerprint control is reported as `fingerprints: {name: ...}`, so the
    declared `fingerprint.name` is spelled `name` in the harness."""
    return [metric[11:]] if metric.startswith("fingerprint.") else [metric]


# ── arm environment variables ──────────────────────────────────────────────

def arm_env_warnings(d: dict, text: str, mirror=None, shas=None) -> list:
    """An arm variable that decides the change but nothing reads.

    The arms are the same checkout apart from their variables. If a variable
    that differs between them is read by no command, no harness file and no
    file in either checkout, both arms run identical code and the run produces
    a confident comparison of the baseline with itself.
    """
    base, cand = d["arms"]["baseline"]["env"], d["arms"]["candidate"]["env"]
    names = sorted(name for name in set(base) | set(cand)
                   if base.get(name) != cand.get(name) and name not in TOOL_CONSUMED)
    if not names:
        return []
    commands = list(d["setup"]) + [d["run"]["command"]]
    if d.get("preflight"):
        commands.append(d["preflight"]["command"])
    if d.get("measurement"):
        commands += [hook["command"] for hook in d["measurement"]["reset_hooks"]]
    out = []
    for name in names:
        if _var_is_read(name, commands, text, mirror, shas):
            continue
        shadow = _shadowed_by(name, d["run"]["command"])
        fix = (f"the command passes `{shadow}` itself, which decides what the arms were meant to "
               "decide" if shadow
               else "reference it in the command (`--impl \"$" + name + "\"`) or read it in the harness")
        out.append(
            f"`{name}` differs between the arms ({base.get(name)!r} and {cand.get(name)!r}) but "
            "nothing reads it: not the run command, not the harness, not either checkout. " + W1
            + f". Point the harness at it ({fix}), or drop it from `arms:` if it does nothing.")
    return out


def _var_is_read(name: str, commands: list, text: str, mirror, shas) -> bool:
    use = re.compile(r"\$\{?" + re.escape(name) + r"\}?(?![A-Za-z0-9_])")
    if any(use.search(command) for command in commands):
        return True
    if text and re.search(r"\b" + re.escape(name) + r"\b", text):
        return True
    if mirror and shas:
        # The repository the arms run is the other place a variable can be read.
        if gitops.git(["grep", "-I", "-l", "-w", "-F", "--", name, *shas.values()],
                      cwd=mirror, check=False):
            return True
    return False


def _shadowed_by(name: str, command: str) -> str:
    """`--impl fork` in the command when the arms were meant to decide
    `MCBDSC_IMPL`. Explains the warning instead of leaving it at "nothing
    reads it"."""
    words = [word for word in re.split(r"[^A-Za-z0-9]+", name.lower()) if len(word) > 2]
    for token in command.split():
        if not token.startswith("--"):
            continue
        flag = token[2:].split("=", 1)[0].lower()
        if any(flag == word or flag.endswith(word) for word in words):
            return token.split("=", 1)[0] if "=" in token else token
    return ""


# ── what a failed attempt's log says ───────────────────────────────────────

def failure_hint(command: str, log_path: str) -> str:
    """Notes to append to a setup or run failure, from the command and the tail
    of its log. Empty when there is nothing useful to add."""
    notes = []
    tail = _tail(log_path)
    if tail:
        for module in dict.fromkeys(_MISSING_MODULE.findall(tail)[:3]):
            notes.append(f"the log shows `No module named '{module}'`. The runner installs only what "
                         "`setup:` lists; a package's own dependencies are not pulled in with it. Add "
                         "the missing import to `setup:` (or to the package's own requirements)")
    if _installs_a_copy(command):
        notes.append("`" + _show_command(command) + "` installs a local source directory without "
                     "`-e`/`--editable`. pip and uv build a one-time copy, so the checkout is not "
                     "what gets imported, and uv refuses some directory targets outright. Use "
                     "`-e` if the checkout is meant to be the code that runs")
    return "".join("\n  hint: " + note for note in notes)


def _installs_a_copy(command: str) -> bool:
    for tokens in _sub_commands(command):
        if "install" not in tokens or not _is_installer(tokens):
            continue
        args = tokens[tokens.index("install") + 1:]
        if any(token.startswith(("-e", "--editable", "--config-setting")) for token in args):
            continue
        if any(_path_key(token) for token in args):
            return True
    return False


def _tail(log_path: str) -> str:
    try:
        with open(log_path, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            fh.seek(max(0, size - MAX_LOG_TAIL))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


# ── the plan's warning list ────────────────────────────────────────────────

def plan_warnings(d: dict, harness_dir=None, mirror=None, shas=None) -> list:
    """The first-declaration warnings for one resolved declaration, in a fixed
    order so the plan digest is stable."""
    text = harness_text(harness_dir)
    return (setup_order_warnings(d["setup"])
            + output_contract_warnings(d["run"]["command"])
            + metric_name_warnings(d, text)
            + arm_env_warnings(d, text, mirror, shas))


def plan_advisories(d: dict, harness_dir=None, mirror=None, shas=None) -> tuple:
    """(advisory items, blocking items) for one resolved declaration.

    Advisory items describe what the current tool version noticed about the
    declaration; they are recorded next to the plan but are NOT part of what
    the plan digest covers, so improving or rewording a check never silently
    invalidates an approval. Blocking items are conditions current rules
    refuse to execute under, re-evaluated from live code at run time for
    exactly that reason — a plan whose digest matches an approval can still
    be blocked by a diagnostic that did not exist when it was approved.
    """
    text = harness_text(harness_dir)
    return (plan_warnings(d, harness_dir=harness_dir, mirror=mirror, shas=shas)
            + held_constant_emission_warnings(d, text),
            blocking_problems(d, text, mirror, shas))


def blocking_problems(d: dict, text: str, mirror=None, shas=None) -> list:
    """Conditions the current rules refuse to execute under. None exist yet:
    this is the extension point that keeps blocking re-evaluable at run time
    instead of frozen into an approved digest."""
    return []


def _emitted_as_key(name: str, text: str) -> bool:
    """True when the harness text contains the name in a results-emission
    position: a quoted subscript (results["NAME"]), a dict key ("NAME":), or
    a .get("NAME") lookup. Anything else — a bare mention or an assignment —
    does not establish that the emitted results carry it."""
    n = re.escape(name)
    subscript = r"""\[\s*["']""" + n + r"""["']\s*\]"""
    dict_key = r"""["']""" + n + r"""["']\s*:"""
    get_lookup = r"""\.get\(\s*["']""" + n + r"""["']"""
    return bool(re.search(subscript, text) or re.search(dict_key, text)
                or re.search(get_lookup, text))


def held_constant_emission_warnings(d: dict, text: str) -> list:
    """A held-constant (or baseline expectation) named only as a source
    constant, never emitted as a results key.

    `SEED = 42` in the harness establishes that the harness DECLARES a seed;
    it does not establish that either measurement arm reported it, which is
    the only thing the comparison can observe. A held constant must appear as
    a scalar key in the emitted results or the run ends INCOMPLETE on it
    (list values cannot be compared across arms either). Static inspection
    cannot see dynamically built result keys, so this is advisory: if the
    harness emits the name at runtime, ignore it.
    """
    if not text:
        return []
    out = []
    v = d["validity"]
    names = sorted({name for name in v["held_constant"]}
                   | {item["metric"] for item in v["baseline_expect"]})
    for name in names:
        if any(re.search(r"\b" + re.escape(spelling) + r"\b", text)
               for spelling in _spellings(name)):
            if not _emitted_as_key(name, text):
                out.append(
                    f"held constant `{name}` is mentioned under the harness but never in "
                    f"an emission position (a quoted results key like results[\"{name}\"], "
                    f"{{\"{name}\": ...}} or .get(\"{name}\")). A module constant declares "
                    "configuration; the comparison can only observe an EMITTED scalar key, "
                    "equal across arms. If the harness builds result keys dynamically, "
                    "ignore this; otherwise the run ends INCOMPLETE on it.")
    return out
