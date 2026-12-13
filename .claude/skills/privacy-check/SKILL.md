---
name: privacy-check
description: Scan this repo for personal info and secrets before anything is committed or published (emails, home-folder paths with a username, public IPs such as RunPod pod addresses, API tokens, private keys, plus personal terms from a local gitignored list). Use before every commit, before pushing or opening a PR, after pasting logs or command output into a file, and whenever the user asks whether something is safe to publish.
---

# Privacy check

This repo is a public GitHub learning record. Nothing personal may reach it: no email address, no `/Users/<name>` paths, no pod IPs or SSH ports, no tokens, and nothing about the user's employer.

## What runs automatically

- **After every Edit/Write/NotebookEdit in this repo**, a project hook (`.claude/settings.json`) runs `scan.py --hook` on that file. If it finds anything, the findings come back as context. Fix them before moving on.
- **On every `git commit`**, `.githooks/pre-commit` runs `scan.py --staged` and blocks the commit if anything is found. This needs `git config core.hooksPath .githooks` (already set in this clone; set it again after a fresh clone).

## Running it by hand

```bash
python3 .claude/skills/privacy-check/scan.py --all       # whole repo (tracked + new, not ignored)
python3 .claude/skills/privacy-check/scan.py --staged    # exactly what the next commit contains
python3 .claude/skills/privacy-check/scan.py FILE ...    # specific files
```

Run `--all` before a push or PR, and `--staged` right before committing.

## What it looks for

| Kind | Examples |
|------|----------|
| Your own details, read at run time (never stored in the repo) | your `git config user.email`, your macOS username |
| Extra personal terms | each line of `.claude/privacy-patterns.local` (gitignored): employer name, phone number, pod IPs. Plain lines match case-insensitively; `re:` lines are regexes |
| Generic leaks | any email address, `/Users/<name>` or `/home/<name>` paths, public IPv4 addresses, Hugging Face / OpenAI / Anthropic / GitHub / AWS / Slack / W&B / RunPod tokens, private keys, `password = "..."` |

Not flagged: `noreply@` addresses, `@example.com`, `<PLACEHOLDER>` values, private IPs (10.x, 192.168.x, 127.x), version numbers, public profile links (github.com, kaggle.com, huggingface.co), `LICENSE`, binary files and gitignored files.

## When it finds something

1. Replace the value with a placeholder: `<POD_IP>`, `<PORT>`, `~/...` instead of `/Users/<name>/...`, `<HF_TOKEN>`.
2. For logs pasted from the pod or the Mac, strip hostnames, IPs and home paths. Keep the numbers that matter (throughput, memory, timings).
3. If a hit is intentional and public, add `privacy-scan: allow` on that line (in a comment for code, or an HTML comment `<!-- privacy-scan: allow -->` in Markdown).
4. If it was already committed, tell the user: removing it from the latest file doesn't remove it from git history, and a pushed secret token must be revoked.
5. Rerun the scan until it prints `privacy scan: clean`.
