"""Load named top-level definitions from a pipeline script without running the script.

The trace scripts call the real functions (same source, same line numbers), not copies.
Imports are skipped: pass what the code needs (re, np, pd, torch, ...) in env.
"""
import ast
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE))
sys.stdout.reconfigure(encoding="utf-8")  # the Windows console default (cp950) cannot print every review
# local copy keeps data in handoff/ and results/, the server keeps it in processed/
SEARCH = ["handoff/absa", "handoff/eval", "results/absa", "results/recommendation", ".", "processed", "github_repo/results/absa"]


def find(name):
    """Path of a data file in whichever layout this machine has."""
    for s in SEARCH:
        p = ROOT / s / name
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} not found under {ROOT} in {SEARCH}")


def grab(script, names, env=None, show=True):
    env = {} if env is None else env
    src = (CODE / script).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            hit = node.name in names
        elif isinstance(node, ast.Assign):
            hit = any(isinstance(t, ast.Name) and t.id in names for t in node.targets)
        else:
            hit = False
        if hit:
            code = compile(ast.Module([node], []), f"{script}", "exec")
            exec(code, env)
            if show:
                label = node.name if hasattr(node, "name") else node.targets[0].id
                print(f"  [loaded {label} from {script}:{node.lineno}-{node.end_lineno}]")
    return env


def title(s):
    print("\n" + "=" * 100 + "\n" + s + "\n" + "=" * 100)


def step(script, argv, watch, env=None):
    """Run a top-level script statement by statement, like a debugger.

    watch: {line_number: callback(env)}; the callback runs right after the statement
    that ends on (or covers) that line. sys.argv is set to argv for the run.
    """
    env = {"__name__": "__main__"} if env is None else env
    src = (CODE / script).read_text(encoding="utf-8")
    tree = ast.parse(src)
    old = sys.argv
    sys.argv = [script, *map(str, argv)]
    try:
        for node in tree.body:
            exec(compile(ast.Module([node], []), str(CODE / script), "exec"), env)
            for ln in sorted(watch):
                if node.lineno <= ln <= node.end_lineno:
                    print(f"\n--- after {script}:{ln}")
                    watch[ln](env)
    finally:
        sys.argv = old
    return env
