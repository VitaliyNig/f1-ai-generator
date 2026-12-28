"""Trusted CI checker. Run in isolated mode from the pinned controls checkout.

Input from the candidate is bounded base64 data. No artifact extraction and no
imports, file names, executable paths, commands or markdown from the candidate.
"""

from pathlib import Path
import base64
import binascii
import json
import os
import re
import sys


HERE = Path(__file__).resolve().parents[1]
JOBS = (
    ("classic", None, 6),
    ("reference", "reference/1", 21),
    ("projected", "projected/1", 21),
    ("bounded", "bounded/1", 21),
)
MAX_BYTES = 80 << 10


def decode(text):
    if not isinstance(text, str) or not text.isascii() or not 1 <= len(text) <= 4 * ((MAX_BYTES + 2) // 3):
        raise ValueError("Missing or oversized candidate report")
    try:
        raw = base64.b64decode(text, validate=True)
    except binascii.Error:
        raise ValueError("Invalid candidate encoding") from None
    if not 0 < len(raw) <= MAX_BYTES or base64.b64encode(raw).decode("ascii") != text:
        raise ValueError("Invalid candidate size or encoding")
    return raw


def check_scope(data, sha, model):
    if not re.fullmatch("[0-9a-f]{40}", sha) or data["revision"] != sha:
        raise ValueError("Report revision mismatch")
    if data["game"] is not None or data["status"] != "Passed":
        raise ValueError("Incorrect benchmark status or scope")
    if model is not None:
        if (
            data["operation"] != "experiment"
            or data["repeats"] != 3
            or data["schema"] != "physics-experiment/1"
            or data["model"]["id"] != model
        ):
            raise ValueError("Wrong experimental model or protocol")
    elif data["operation"] != "benchmark" or data["schema"] != 1:
        raise ValueError("Wrong classic protocol")


def evaluate(folder, key, model, count, env):
    from f1_ai.benchmarks import compare
    from f1_ai.cli import load

    before = load(folder / (key + "-before.json"))
    candidate = folder / (key + "-after.json")
    with candidate.open("xb") as file:
        file.write(decode(env["AFTER_" + key.upper()]))
    after = load(candidate)
    base = env["REFERENCE" if model is None else "PHYSICS_REFERENCE"]
    check_scope(before, base, model)
    check_scope(after, env["GITHUB_SHA"], model)
    result = compare(before, after)
    if len(result["cases"]) != count:
        raise ValueError("Incorrect number of checks")
    with (folder / (key + "-comparison.json")).open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, indent=2)
    return result


def main():
    sys.path.insert(0, str(HERE / "src"))
    folder = Path("evidence")
    failure = False
    env = os.environ
    with Path(env["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:

        def line(s=""):
            print(s, file=summary)

        line("## Paired numerical evidence")
        line()
        line("Synthetic controls · Game and build **Not Applicable** · Full tracks and live driving **Not Tested**")
        line()
        line(
            "Every numerical regression requires review. Absolute and relative changes, thresholds, "
            "physical discrepancies and timing spreads are in the comparison files. "
            "Runtime and model promotion remain **Inconclusive**."
        )
        line()
        line(
            f'[Download numerical-evidence]({env["GITHUB_SERVER_URL"]}/{env["GITHUB_REPOSITORY"]}/actions/runs/{env["GITHUB_RUN_ID"]}#artifacts)'
        )
        line()
        for key, model, count in JOBS:
            line("### " + (model or "Classic"))
            try:
                result = evaluate(folder, key, model, count, env)
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                IndexError,
                RecursionError,
                OverflowError,
                OSError,
            ) as exc:
                # Avoid reflecting untrusted JSON strings in logs or in GitHub markup.
                line(f"**Failed** · Invalid evidence ({type(exc).__name__}).")
                failure = True
                continue
            if result["status"] != "Passed":
                failure = True
            base = env["REFERENCE" if model is None else "PHYSICS_REFERENCE"]
            line()
            line(f'Base `{base}` · Candidate `{env["GITHUB_SHA"]}`')
            line()
            line("| Scenario | Time before (s) | After (s) | Change (s) | Limit (s) | Numerical | Physical |")
            line("|---|---:|---:|---:|---:|---|---|")
            for name, row in result["cases"].items():
                m = row["metrics"]["lap_s"]
                line(
                    f'| {name} | {m["before"]:.9g} | {m["after"]:.9g} | {m["delta"]:.3g} | '
                    f'{m["threshold"]:.3g} | {row["status"]} | {row["physical_status"]} |'
                )
            line()
    return int(failure)


if __name__ == "__main__":
    raise SystemExit(main())
