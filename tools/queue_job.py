#!/usr/bin/env python3
"""Queue a script for the cluster (or the local watcher) with a request that is valid by construction.

    python3 tools/queue_job.py --name <name> <script.py> [arguments ...]
    python3 tools/queue_job.py --name sc8_new supercell.py --name sc8_new --library lut_h800 --levels 8
    python3 tools/queue_job.py --name v4_o15 validation/rcwa_reference.py --run runs/si1550_defl_v4_s2 --order 15 3 --out rcwa_ref_o15.json
    python3 tools/queue_job.py --name opt1 run_topopt.py --config configs/x.json --iters 300 --tag v1
    python3 tools/queue_job.py --dry-run ...                      # check only, write nothing

It checks the script exists, every option is declared by the script (its argparse lines) with the right number of
values, and that runs it reads are available on the target; then it writes sweeps/<name>.txt (one line) and
queue/<name>.req ("array sweeps/<name>.txt"). The watcher submits it; the outcome appears in
queue/done/<name>.req.state, and the log in logs/<name>/. Several lines that must run in sequence = several
requests, each submitted after the previous one is in queue/done/. Standard library only.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples" / "si1550_runs"
FORBIDDEN = set(";|&$`<>\"'")


def die(msg):
    print(f"[queue_job] ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def declared_options(script):
    """{option: (min_values, max_values)} and positional (min, max) from the script's add_argument lines."""
    src = script.read_text()
    opts, pos = {}, None
    for m in re.finditer(r"\.add_argument\((.*?)\)\s*$", src, flags=re.M | re.S):
        body = m.group(1)
        names = re.findall(r"""^\s*['"]([^'"]+)['"](?:\s*,\s*['"]([^'"]+)['"])?""", body)
        if not names:
            continue
        flags = [n for n in names[0] if n]
        nargs = re.search(r"nargs\s*=\s*(['\"]?)([^,'\"\)\s]+)\1", body)
        store = re.search(r"action\s*=\s*['\"](store_true|store_false|count)['\"]", body)
        if store:
            rng = (0, 0)
        elif nargs:
            v = nargs.group(2)
            rng = {"+": (1, 99), "*": (0, 99), "?": (0, 1)}.get(v, (int(v), int(v)) if v.isdigit() else (1, 99))
        else:
            rng = (1, 1)
        if flags[0].startswith("-"):
            for f in flags:
                opts[f] = rng
        else:
            pos = rng
    return opts, pos


def is_option(tok):
    return tok.startswith("--") or (tok.startswith("-") and len(tok) > 1 and tok[1].isalpha())


def main():
    argv = sys.argv[1:]
    dry = "--dry-run" in argv
    argv = [a for a in argv if a != "--dry-run"]
    if len(argv) < 3 or argv[0] != "--name":
        print(__doc__)
        sys.exit(1)
    name, script_arg, args = argv[1], argv[2], argv[3:]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}", name):
        die(f"bad request name '{name}': letters, digits, '_', '.', '-'")
    q = ROOT / "queue"
    for p in (q / f"{name}.req", q / "done" / f"{name}.req", q / "failed" / f"{name}.req", ROOT / "sweeps" / f"{name}.txt"):
        if p.exists():
            die(f"'{name}' is already used ({p.relative_to(ROOT)}): choose a new name")

    script = ROOT / script_arg
    if not script_arg.endswith(".py") or not script.is_file():
        die(f"script '{script_arg}' not found (path relative to the repository root, e.g. validation/rcwa_reference.py)")
    bad = [t for t in args if FORBIDDEN & set(t)]
    if bad:
        die(f"forbidden characters in {bad}: no quotes or shell symbols; JSON values go without spaces or quotes")

    opts, pos = declared_options(script)
    given, positional, i = [], [], 0
    while i < len(args):
        t = args[i]
        if is_option(t):
            key = t.split("=", 1)[0]
            if key not in opts:
                die(f"{script_arg} has no option {key}. Declared options: {', '.join(sorted(opts))}")
            lo, hi = opts[key]
            vals = []
            if "=" in t:
                vals = [t.split("=", 1)[1]]
            else:
                j = i + 1
                while j < len(args) and not is_option(args[j]) and len(vals) < hi:
                    vals.append(args[j])
                    j += 1
                i = j - 1
            if key != "--set" and any(v.startswith("[") for v in vals):
                die(f"option {key}: write the values separated by spaces (e.g. {key} 15 3), not as a JSON list")
            if not lo <= len(vals) <= hi:
                want = f"{lo}" if lo == hi else f"{lo}..{hi if hi < 99 else 'many'}"
                die(f"option {key} of {script_arg} takes {want} value(s), got {len(vals)}: {vals}")
            if key != "--set" and any(v.startswith("[") for v in vals):
                die(f"option {key}: write the values separated by spaces (e.g. {key} 15 3), not as a JSON list")
            given.append((key, vals))
        else:
            positional.append(t)
        i += 1
    if positional and pos is None:
        die(f"{script_arg} takes no positional arguments, got {positional}")
    if re.search(r"""add_argument\(\s*['"]prefixes['"]""", script.read_text()):
        paths = [t for t in positional if "/" in t]
        if paths:
            die(f"{script_arg} takes run NAMES (prefixes of folders in runs/), not paths: use "
                + " ".join(t.rstrip("/").split("/")[-1] for t in paths))
        for t in positional:
            if not any(d.name.startswith(t) for d in (ROOT / "runs").iterdir()) and \
               not any(d.name.startswith(t) for d in EXAMPLES.iterdir()):
                die(f"no run in runs/ starts with '{t}'")

    # runs read by the job must exist on the target: worked examples are installed there by setup/seed
    notes = []
    for key, vals in given:
        if key in ("--run", "--init", "--library"):
            v = vals[0]
            rel = v[len("runs/"):] if v.startswith("runs/") else v
            top = rel.split("/")[0]
            if key == "--run" and not v.startswith("runs/"):
                die(f"--run takes the run folder with its path, e.g. --run runs/{v}")
            if top.endswith(".json") or key == "--library":
                cand = top if top.endswith(".json") else f"{top}.json"
            else:
                cand = top
            if (EXAMPLES / cand).exists() or (EXAMPLES / top).exists():
                notes.append(f"{v}: worked example, installed on the target by setup/seed")
            elif v.startswith("examples/") or v.startswith("configs/"):
                notes.append(f"{v}: pushed with the code")
            elif (ROOT / "runs" / top).exists() or (ROOT / "runs" / cand).exists():
                notes.append(f"WARNING {v}: present here; on the cluster it exists only if it was produced there "
                             "(by an earlier job of this checkout)")
            else:
                notes.append(f"WARNING {v}: not found here; it must be produced on the target by an earlier request")

    # never overwrite a result file in an existing run: --out defaults (e.g. rcwa_ref.json) must not exist yet
    src = script.read_text()
    m = re.search(r"""add_argument\(\s*['"]--out['"][^)]*?default\s*=\s*['"]([^'"]+)['"]""", src, flags=re.S)
    run_dirs = [v[0] for k, v in given if k == "--run"]
    if m and run_dirs:
        out = dict(given).get("--out", [m.group(1)])[0]
        for rd in run_dirs:
            rel = rd[len("runs/"):] if rd.startswith("runs/") else rd
            for base in (ROOT / "runs" / rel, EXAMPLES / rel):
                if (base / out).exists():
                    die(f"{rd}/{out} already exists and would be overwritten: add --out <new file name>.json")

    # an optimization identical to an existing run (same config and overrides, apart from name/description/tag)
    if script_arg == "run_topopt.py":
        import json
        cfgp = ROOT / dict(given)["--config"][0]
        try:
            cfg = json.loads(cfgp.read_text())
        except (OSError, ValueError):
            die(f"config {cfgp.relative_to(ROOT)} not found or not valid JSON")
        opt = cfg.setdefault("optimizer", {})
        for k, v in given:
            if k == "--iters":
                opt["iters"] = int(v[0])
            elif k == "--seed":
                opt["seed"] = int(v[0])
            elif k in ("--order", "--grid"):
                cfg[k[2:]] = [int(x) for x in v]
            elif k == "--init":
                cfg["init_from"] = v[0]
            elif k == "--set" and "=" in v[0]:
                path, val = v[0].split("=", 1)
                try:
                    val = json.loads(val)
                except ValueError:
                    pass
                d = cfg
                keys = path.split(".")
                for kk in keys[:-1]:
                    d = d.setdefault(kk, {})
                d[keys[-1]] = val
        def init_key(v):
            # the starting design by content, not by path: a copy of the same supercell under another run name
            # (e.g. a rebuilt, pixel-identical rho_supercell.npy) is the same start
            if not isinstance(v, str):
                return v
            rel = v[len("runs/"):] if v.startswith("runs/") else v
            for f in (ROOT / v, ROOT / "runs" / rel, EXAMPLES / rel):
                if f.is_file():
                    import hashlib
                    return "sha256:" + hashlib.sha256(f.read_bytes()).hexdigest()
            return v

        def optimizer_defaults():
            # run_topopt.py saves the optimizer settings merged with its DEFAULT_OPT: compare on the same basis
            import ast
            m = re.search(r"DEFAULT_OPT\s*=\s*(dict\(.*?\))\s*\n", (ROOT / "run_topopt.py").read_text(), flags=re.S)
            if not m:
                return {}
            call = ast.parse(m.group(1), mode="eval").body
            return {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}

        opt_defaults = optimizer_defaults()

        def strip(c):
            c = {k: v for k, v in c.items() if k not in ("name", "description")}
            c["optimizer"] = {**opt_defaults, **c.get("optimizer", {})}
            if "init_from" in c:
                c["init_from"] = init_key(c["init_from"])
            return c

        for rc in list((ROOT / "runs").glob("*/config.json")) + list(EXAMPLES.glob("*/config.json")):
            try:
                if strip(json.loads(rc.read_text())) == strip(cfg):
                    die(f"this optimization is identical to {rc.parent.name} (config.json; same settings and the same "
                        "starting design, compared by content): that run already exists. "
                        "Change a setting, or ask the user whether a repeat is really wanted.")
            except ValueError:
                pass

    line = " ".join(args) if script_arg == "run_topopt.py" else " ".join([script_arg] + args)
    if script_arg == "run_topopt.py" and not any(k == "--config" for k, _ in given):
        die("run_topopt.py needs --config configs/<file>.json")
    print(f"list line : {line}")
    print(f"request   : queue/{name}.req -> array sweeps/{name}.txt")
    for n in notes:
        print(f"note      : {n}")
    if dry:
        print("dry run: nothing written")
        return
    (ROOT / "sweeps").mkdir(exist_ok=True)
    (ROOT / "sweeps" / f"{name}.txt").write_text(line + "\n")
    q.mkdir(exist_ok=True)
    (q / f"{name}.req").write_text(f"array sweeps/{name}.txt\n")
    print(f"queued. Outcome: queue/done/{name}.req.state (COMPLETED or FAILED); log: logs/{name}/")


if __name__ == "__main__":
    main()
