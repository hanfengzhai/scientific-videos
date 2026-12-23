from pathlib import Path
import subprocess, sys


ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "tests/test_manifest_and_linter.py",
    "tests/test_normalizer_and_sync.py",
    "tests/test_deck_builder.py",
    "tests/test_studio_server.py",
    "tests/test_repo_hygiene.py")
GREEN = "\033[32m"
RED = "\033[31m"
RESET = "\033[0m"


if __name__ == "__main__":
    failed = 0
    passed = 0
    total_tests = 0
    for module in MODULES:
        cmd = [sys.executable, "-m", "pytest", module, "-q", "--tb=short"]
        result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        text = (result.stdout or "") + (result.stderr or "")
        count = 0
        for line in text.splitlines():
            if " passed" in line or " failed" in line or " skipped" in line:
                parts = line.replace(",", " ").split()
                for index, part in enumerate(parts):
                    if part in ("passed", "failed", "skipped", "error", "errors") and index:
                        try:
                            count += int(parts[index - 1])
                        except ValueError:
                            pass
        total_tests += count
        name = Path(module).name
        if result.returncode == 0:
            passed += 1
            print(f"{GREEN}PASS{RESET} {name}")
        else:
            failed += 1
            print(f"{RED}FAIL{RESET} {name}")
            if text.strip():
                print(text.rstrip())
    color = GREEN if failed == 0 else RED
    label = "PASS" if failed == 0 else "FAIL"
    print(f"{color}{label}{RESET} {passed} modules, {failed} failed, {total_tests} tests")
    sys.exit(0 if failed == 0 else 1)
