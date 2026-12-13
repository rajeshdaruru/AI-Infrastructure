#!/usr/bin/env python3
"""Scan files for personal info and secrets before they reach git.

Usage:
    scan.py FILE [FILE ...]   scan these files
    scan.py --staged          scan what is staged for the next commit (git pre-commit hook)
    scan.py --all             scan every tracked and untracked-but-not-ignored file
    scan.py --hook            Claude Code PostToolUse hook: reads the tool JSON on stdin

Exit code: 0 = clean, 1 = findings (except --hook, which always exits 0 and reports as JSON).

No personal values live in this file. They are read at run time from:
  - `git config user.email` and `git config user.name`'s email (your email)
  - your home folder name (your macOS/Linux username)
  - .claude/privacy-patterns.local (gitignored): one extra term or regex per line,
    e.g. an employer name, a phone number, a pod IP. Lines starting with # are comments;
    lines starting with re: are regexes, everything else is matched case-insensitively.

A line that contains `privacy-scan: allow` is skipped.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                           cwd=Path(__file__).resolve().parent).stdout.strip() or ".").resolve()
LOCAL_PATTERNS = ROOT / ".claude" / "privacy-patterns.local"
ALLOW_MARK = "privacy-scan: allow"
MAX_BYTES = 5_000_000
SKIP_FILES = {"LICENSE"}                       # copyright line names the author on purpose
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".pt", ".pth", ".bin", ".safetensors", ".zip", ".gz", ".pdf"}

ALLOWED_EMAILS = re.compile(
    r"(noreply@anthropic\.com|@users\.noreply\.github\.com|@example\.(com|org)|@localhost|"
    r"git@github\.com|root@<)", re.I)

NET_CONTEXT = re.compile(r"@|://|\bssh\b|\bscp\b|\bip\b|\bhost|\d+\.\d+\.\d+\.\d+:\d+", re.I)
PUBLIC_PROFILE =re.compile(r"(github\.com|kaggle\.com(/code)?|huggingface\.co)/$", re.I)

# (label, regex) — generic leaks that matter in any repo
GENERIC = [
    ("email address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("home folder path", re.compile(r"(/Users/|/home/)(?!runner/|user/|ubuntu/|<)[A-Za-z0-9._-]+")),
    ("Windows user path", re.compile(r"C:\\Users\\[A-Za-z0-9._-]+", re.I)),
    ("public IPv4 address", re.compile(r"\b(?!(?:10|127|0)\.)(?!192\.168\.)(?!172\.(?:1[6-9]|2\d|3[01])\.)"
                                       r"(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}\b")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("OpenAI/Anthropic-style API key", re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("W&B API key", re.compile(r"WANDB_API_KEY\s*=\s*['\"]?[0-9a-f]{40}")),
    ("RunPod API key", re.compile(r"\brpa_[A-Za-z0-9]{20,}\b")),
    ("private key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("password assignment", re.compile(r"(?i)\b(password|passwd|secret)\s*[:=]\s*['\"][^'\"\s]{6,}['\"]")),
]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout


def personal_patterns():
    """Exact personal values, read at run time so they never get written into the repo."""
    pats = []
    email = git("config", "user.email").strip()
    if email:
        pats.append(("your git email", re.compile(re.escape(email), re.I)))
    user = Path.home().name
    if user and len(user) >= 4:
        pats.append(("your username", re.compile(rf"(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])", re.I)))
    if LOCAL_PATTERNS.exists():
        for line in LOCAL_PATTERNS.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("re:"):
                pats.append(("local pattern", re.compile(line[3:])))
            else:
                pats.append(("local term", re.compile(re.escape(line), re.I)))
    return pats


def mask(s):
    s = s.strip()
    return s if len(s) <= 8 else s[:4] + "…" + s[-2:]


def scan_text(name, text, patterns):
    findings = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if ALLOW_MARK in line:
            continue
        for label, rx in patterns:
            for m in rx.finditer(line):
                hit = m.group(0)
                if label == "email address" and ALLOWED_EMAILS.search(hit):
                    continue
                if label == "your username" and PUBLIC_PROFILE.search(line[max(0, m.start() - 40):m.start()]):
                    continue                                       # public profile link, shared on purpose
                if label == "public IPv4 address" and re.search(r"\d\.\d+\.\d+\.\d+\.\d", line[max(0, m.start() - 2):m.end() + 2]):
                    continue                                       # part of a longer dotted number
                if label == "public IPv4 address" and len(hit.split(".")[0]) == 1 and not NET_CONTEXT.search(line):
                    continue                                       # looks like a version (2.15.0.1), not an address
                findings.append((name, lineno, label, mask(hit)))
    # same text can match "your git email" and "email address": keep one per (line, hit)
    seen, unique = set(), []
    for f in findings:
        key = (f[0], f[1], f[3])
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def should_skip(rel):
    p = Path(rel)
    return p.name in SKIP_FILES or p.suffix.lower() in SKIP_SUFFIXES or p.parts[:2] == (".claude", "skills") and p.name == "scan.py"


def read_worktree(rel):
    path = ROOT / rel
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        return None
    data = path.read_bytes()
    if b"\0" in data[:8000]:
        return None
    return data.decode("utf-8", errors="replace")


def read_staged(rel):
    out = subprocess.run(["git", "show", f":{rel}"], capture_output=True, cwd=ROOT).stdout
    if b"\0" in out[:8000] or len(out) > MAX_BYTES:
        return None
    return out.decode("utf-8", errors="replace")


def scan_files(rels, reader):
    patterns = GENERIC + personal_patterns()
    findings = []
    for rel in rels:
        if should_skip(rel):
            continue
        text = reader(rel)
        if text:
            findings += scan_text(rel, text, patterns)
    return findings


def report(findings):
    return "\n".join(f"  {f}:{n}  {label}: {hit}" for f, n, label, hit in findings)


def hook_mode():
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    ti = payload.get("tool_input", {}) or {}
    tr = payload.get("tool_response", {}) or {}
    fp = ti.get("file_path") or ti.get("notebook_path") or (tr.get("filePath") if isinstance(tr, dict) else None)
    if not fp:
        return 0
    path = Path(fp).resolve()
    try:
        rel = path.relative_to(ROOT).as_posix()
    except ValueError:
        return 0                                    # outside this repo (scratchpad, memory): not our concern
    if subprocess.run(["git", "check-ignore", "-q", rel], cwd=ROOT).returncode == 0:
        return 0                                    # gitignored: never published
    findings = scan_files([rel], read_worktree)
    if findings:
        msg = (f"Privacy scan found {len(findings)} possible personal-info leak(s) in {rel}:\n"
               f"{report(findings)}\n"
               "Remove or replace them with placeholders (e.g. <POD_IP>, <PORT>, ~/...) before this is committed. "
               f"If a hit is intentional, add `{ALLOW_MARK}` in a comment on that line.")
        print(json.dumps({
            "systemMessage": f"⚠ privacy scan: {len(findings)} possible leak(s) in {rel}",
            "hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": msg},
        }))
    return 0


def main(argv):
    if "--hook" in argv:
        return hook_mode()
    if "--staged" in argv:
        rels = [r for r in git("diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines() if r]
        findings = scan_files(rels, read_staged)
    elif "--all" in argv:
        rels = [r for r in git("ls-files", "--cached", "--others", "--exclude-standard").splitlines() if r]
        findings = scan_files(rels, read_worktree)
    else:
        rels = []
        for a in argv:
            try:
                rels.append(Path(a).resolve().relative_to(ROOT).as_posix())
            except ValueError:
                rels.append(a)
        findings = scan_files(rels, read_worktree)

    if findings:
        print(f"privacy scan: {len(findings)} possible leak(s)\n{report(findings)}")
        print(f"\nFix them, or add `{ALLOW_MARK}` on a line that is intentional.")
        return 1
    print("privacy scan: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
