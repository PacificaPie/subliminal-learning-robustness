"""Run all CPU analyses, compare against the release, and keep outputs in build/."""

from pathlib import Path
import subprocess
import sys
import tempfile

from analysis.reproduce import ROOT, compare, read, save


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    build = ROOT / "build"
    run("analysis/reproduce.py")
    # The locked expanded scorer requires a fresh destination on every run.
    with tempfile.TemporaryDirectory(dir=build) as temp:
        output = Path(temp) / "followup-analysis.json"
        run("-m", "followup.analyze", "followup/results/plain_v1", "--output", str(output))
        run("-m", "analysis.sensitivity")
        results = {}
        for key, reference, actual in (
            ("expanded", ROOT / "followup/results/plain_v1/analysis.json", output),
            ("post_hoc", ROOT / "reference/sensitivity.json", build / "sensitivity.json"),
        ):
            results[key] = compare(read(reference), read(actual))
        if (build / "sensitivity.tex").read_bytes() != (ROOT / "report/tables/sensitivity.tex").read_bytes():
            raise ValueError("Appendix scoring table differs from its source data")
        output.replace(build / output.name)
    save(build / "additional_verification.json", results)
    print("Expanded panel and post-hoc checks passed.", results)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification without -O so all assertions are enabled")
    main()
