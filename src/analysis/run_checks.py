import json, subprocess, sys
from src.config import ROOT, REPORTS, SAMPLE_APP

def run(command, name):
    try:
        p = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=90)
        return {"tool":name, "status":"passed" if p.returncode == 0 else "issues_found",
                "return_code":p.returncode, "stdout":p.stdout[-10000:], "stderr":p.stderr[-3000:]}
    except FileNotFoundError:
        return {"tool":name, "status":"not_installed"}
    except subprocess.TimeoutExpired:
        return {"tool":name, "status":"timeout"}

def main():
    results = [
        run([sys.executable, "-m", "pytest", "-q"], "pytest"),
        run([sys.executable, "-m", "bandit", "-r", str(SAMPLE_APP)], "bandit"),
        run([sys.executable, "-m", "pylint", str(SAMPLE_APP)], "pylint")
    ]
    (REPORTS / "bug_detection_report.json").write_text(json.dumps(results, indent=2))
    for r in results: print(r["tool"], r["status"])
    return results

if __name__ == "__main__":
    main()
