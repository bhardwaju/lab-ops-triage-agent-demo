"""Repository hygiene checks: no bare ``print()`` calls and no hardcoded secrets.

Run from the repository root::

    python scripts/ci_checks.py

Exits with status 1 and lists every finding when a check fails. This runs in
CI alongside ruff's ``T20`` rule, and it also scans non-Python files (YAML,
Terraform, Markdown, env templates) that ruff does not look at.
"""

import ast
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".terraform",
        ".data",
        "build",
        "dist",
        "node_modules",
    }
)
SCANNED_SUFFIXES = frozenset(
    {
        ".py",
        ".md",
        ".toml",
        ".json",
        ".yml",
        ".yaml",
        ".tf",
        ".tfvars",
        ".example",
        ".txt",
        ".cfg",
        ".ini",
        ".sh",
        ".hcl",
    }
)
SCANNED_NAMES = frozenset({"Dockerfile", "Makefile", ".env", ".dockerignore", ".gitignore"})
ALLOW_MARKER = "pragma: allowlist secret"
PLACEHOLDER_MARKERS = (
    "example",
    "changeme",
    "change-me",
    "placeholder",
    "your-",
    "your_",
    "redacted",
    "dummy",
    "<",
    "${",
    "{{",
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_\-]{35}")),
    ("google_oauth_token", re.compile(r"ya29\.[0-9A-Za-z_\-]{20,}")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("service_account_key", re.compile(r"\"private_key_id\"\s*:\s*\"[0-9a-f]{20,}\"")),
    ("aws_access_key_id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    (
        "hardcoded_credential_assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret|passwd|password|token)\b\s*[:=]\s*"
            r"[\"']([^\"'\s]{16,})[\"']"
        ),
    ),
)


@dataclass(frozen=True)
class Finding:
    """A single hygiene violation.

    Attributes:
        path: File containing the violation.
        line: One-based line number.
        check: Name of the check that failed.
        detail: Short description. Never contains the matched secret itself.
    """

    path: Path
    line: int
    check: str
    detail: str

    def render(self, root: Path) -> str:
        """Format the finding for terminal output.

        Args:
            root: Repository root, used to shorten the path.

        Returns:
            A ``path:line: [check] detail`` string.
        """
        try:
            shown = self.path.relative_to(root)
        except ValueError:
            shown = self.path
        return f"{shown}:{self.line}: [{self.check}] {self.detail}"


def iter_files(root: Path) -> Iterator[Path]:
    """Yield the files under a directory that should be scanned.

    Args:
        root: Directory to walk.

    Yields:
        Paths of text files, skipping virtual environments, caches and VCS data.
    """
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in EXCLUDED_DIRS for part in path.relative_to(root).parts):
            continue
        if path.suffix in SCANNED_SUFFIXES or path.name in SCANNED_NAMES:
            yield path


def find_print_calls(path: Path) -> list[Finding]:
    """Find bare ``print()`` and ``pprint()`` calls in a Python file.

    The file is parsed, so the word "print" in comments, strings and
    docstrings is not flagged.

    Args:
        path: Python source file.

    Returns:
        One finding per call. A file that does not parse yields one finding.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        return [Finding(path, exc.lineno or 1, "syntax", "file does not parse")]
    return [
        Finding(path, node.lineno, "no-print", f"bare {node.func.id}() call; use the logger")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"print", "pprint"}
    ]


def find_secrets(path: Path) -> list[Finding]:
    """Find strings in a file that look like hardcoded credentials.

    Args:
        path: Text file to scan.

    Returns:
        One finding per suspicious line. Lines carrying the allow marker and
        obvious placeholders are skipped.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return []
    findings: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if ALLOW_MARKER in line:
            continue
        for name, pattern in SECRET_PATTERNS:
            match = pattern.search(line)
            if match is None:
                continue
            candidate = (match.group(1) if match.groups() else match.group(0)).lower()
            if any(marker in candidate for marker in PLACEHOLDER_MARKERS):
                continue
            findings.append(Finding(path, number, "no-secrets", f"looks like a {name}"))
            break
    return findings


def check_repository(root: Path) -> list[Finding]:
    """Run every hygiene check over a directory tree.

    Args:
        root: Repository root.

    Returns:
        All findings, in path order.
    """
    findings: list[Finding] = []
    for path in iter_files(root):
        if path.suffix == ".py":
            findings.extend(find_print_calls(path))
        findings.extend(find_secrets(path))
    return findings


def main(argv: list[str] | None = None) -> int:
    """Run the checks and report the result.

    Args:
        argv: Optional arguments; the first is the directory to scan.

    Returns:
        0 when the tree is clean, 1 when there are findings.
    """
    arguments = sys.argv[1:] if argv is None else argv
    root = Path(arguments[0]).resolve() if arguments else Path(__file__).resolve().parents[1]
    findings = check_repository(root)
    for finding in findings:
        sys.stdout.write(finding.render(root) + "\n")
    if findings:
        sys.stdout.write(f"\n{len(findings)} hygiene finding(s).\n")
        return 1
    sys.stdout.write("Hygiene checks passed: no bare print() calls, no hardcoded secrets.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
