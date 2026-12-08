"""Dependency-free checks for the files that can go into the repository."""

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
MEDIA_SUFFIXES = {".onnx", ".gif", ".png", ".jpg", ".jpeg"}
RESTRICTED_SUFFIXES = {".pt", ".pth", ".h5", ".hdf5", ".npz", ".pkl", ".zip", ".docx", ".mp4"}
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", re.I)
ALLOWED_EMAILS = {
    "1835969208@users.noreply.github.com",
    "19198259867@163.com",
}
PRIVACY_RULES = {
    "local path": (
        r"(?<![\w/:])/(?:d[a]ta\d+|U[s]ers|h[o]me|Volumes|mnt|scratch|srv|root)/"
        r"|D[e]sktop/|f[i]le:/{3}|[A-Z]:\\(?:Users|Desktop)\\"
    ),
    "internal host": r"\b[a-z0-9-]*\d[a-z0-9-]*s[e]rver\b|\b[\w-]+\.(?:local|internal|lan)\b",
    "private IPv6": r"\b(?:fc|fd|fe[89ab])[0-9a-f]{1,2}:[0-9a-f:]+",
    "credential": r"g[i]thub_pat_|g[h][oprsu]_|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "team or replay identifier": r"\bteam[\s_#-]*[0-9]+\b|(?:队伍|战队|队号)[ #]*[0-9]{2,}|\b0[1]M8[0-9A-Z]{4}\b",
    "device identifier": r"\bGPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b",
}
PRIVATE_IPV4 = re.compile(
    r"(?<![\d.])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168|169\.254)"
    r"(?:\.\d{1,3}){2}(?![\d.])"
)


def git_paths(*args):
    output = subprocess.check_output(["git", "-C", ROOT, *args, "-z"])
    return {Path(os.fsdecode(name)) for name in output.split(b"\0") if name}


def privacy_findings(value):
    findings = {kind for kind, pattern in PRIVACY_RULES.items() if re.search(pattern, value, re.I)}
    extra_pattern = os.environ.get("HOLOBOXING_PRIVACY_PATTERN")
    if extra_pattern and re.search(extra_pattern, value, re.I):
        findings.add("local privacy rule")
    if PRIVATE_IPV4.search(value):
        findings.add("private IP")
    if any(match.group().casefold() not in ALLOWED_EMAILS for match in EMAIL.finditer(value)):
        findings.add("email")
    return findings


class RepoSanityTests(unittest.TestCase):
    def test_python_syntax(self):
        errors = []
        for folder in ("src", "scripts"):
            files = sorted((ROOT / folder).rglob("*.py"))
            self.assertTrue(files, f"No Python sources in {folder}")
            for path in files:
                try:
                    compile(path.read_bytes(), path.name, "exec")
                except SyntaxError as error:
                    errors.append(f"{path.relative_to(ROOT)}:{error.lineno}: {error.msg}")
        self.assertEqual(errors, [])

    def test_data_pipeline_is_versionable(self):
        expected = {
            Path("scripts/data/harvest_4modal_data.py"),
            Path("scripts/data/build_and_train_unified_prior.py"),
            Path("scripts/data/verify_prior_gate3.py"),
        }
        visible = git_paths("ls-files", "--cached", "--others", "--exclude-standard")
        self.assertEqual(expected - visible, set())
        self.assertTrue(all((ROOT / path).is_file() for path in expected))

    def test_core_imports(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        subprocess.run(
            [sys.executable, "-B", "-c", "import turtle_boxing; import turtle_boxing.paths"],
            cwd=ROOT,
            env=env,
            check=True,
        )

    def test_checkpoint_checksums(self):
        entries = {}
        for line in (CHECKPOINTS / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            match = re.fullmatch(r"([0-9a-f]{64}) [ *](v[1-6]_[a-z0-9_]+\.onnx)", line)
            self.assertIsNotNone(match, "Invalid entry in SHA256SUMS.txt")
            digest, name = match.groups()
            self.assertNotIn(name, entries)
            entries[name] = digest

        self.assertEqual(sorted(name[:2] for name in entries), [f"v{i}" for i in range(1, 7)])
        self.assertEqual(set(entries), {path.name for path in CHECKPOINTS.glob("*.onnx")})
        for name, expected in entries.items():
            with self.subTest(model=name), (CHECKPOINTS / name).open("rb") as model:
                digest = hashlib.sha256()
                for block in iter(lambda: model.read(1024 * 1024), b""):
                    digest.update(block)
                self.assertEqual(digest.hexdigest(), expected)

    def test_privacy_and_assets(self):
        problems = set()
        staged = git_paths("diff", "--cached", "--name-only", "--diff-filter=ACMR")
        for relative in sorted(staged | git_paths("ls-files", "--cached", "--others", "--exclude-standard")):
            path = ROOT / relative
            name_findings = privacy_findings(relative.as_posix())
            if name_findings:
                problems.add(f"filename ({', '.join(sorted(name_findings))})")
                continue

            suffix = path.suffix.casefold()
            if suffix in RESTRICTED_SUFFIXES or (
                suffix == ".onnx" and relative.parent != Path("checkpoints")
            ):
                problems.add(f"{relative}: restricted asset")
            if suffix in MEDIA_SUFFIXES or suffix in RESTRICTED_SUFFIXES:
                continue

            versions = []
            if path.is_file() and not path.is_symlink():
                versions.append(path.read_bytes())
            if relative in staged:
                versions.append(subprocess.check_output(["git", "-C", ROOT, "show", f":{relative}"]))
            for version in versions:
                findings = privacy_findings(version.decode("utf-8", errors="ignore"))
                if findings:
                    problems.add(f"{relative}: {', '.join(sorted(findings))}")

        print(f"Privacy audit hits: {len(problems)}")
        self.assertEqual(sorted(problems), [])


if __name__ == "__main__":
    unittest.main()
