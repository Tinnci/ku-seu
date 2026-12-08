#!/usr/bin/env python3
"""Unified SemVer, Tagging & Conventional-Changelog engine for ku-seu.
Used identically by .github/workflows/cut-release.yml, release.yml, and scripts/cut_release.sh.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<pre>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
REPO_URL = "https://github.com/Tinnci/ku-seu"


def run_git(*args: str) -> str:
    res = subprocess.run(["git", *args], capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else ""


def parse_semver(ver: str) -> tuple[int, int, int, str]:
    m = SEMVER_RE.match(ver.strip())
    if not m:
        raise ValueError(f"Invalid SemVer '{ver}' (expected MAJOR.MINOR.PATCH[-prerelease])")
    return int(m["major"]), int(m["minor"]), int(m["patch"]), m["pre"] or ""


def read_version_file(root: Path) -> str:
    return (root / "VERSION").read_text(encoding="utf-8").strip()


def infer_channel(ver: str) -> tuple[str, bool]:
    _, _, _, pre = parse_semver(ver)
    if not pre:
        return "stable", False
    if pre.startswith("dev"):
        return "dev", True
    return "stable", True  # rc/beta/alpha are prereleases on stable bundle


def compute_next_version(current: str, bump: str, custom: str = "") -> str:
    if bump == "custom":
        if not custom:
            raise ValueError("--custom-version is required when bump=custom")
        parse_semver(custom)
        return custom.strip()

    maj, min_, pat, pre = parse_semver(current)
    existing_tags = set(run_git("tag", "--list").splitlines())

    if bump == "release":
        # Graduate current prerelease (e.g. 0.2.0-rc.1 -> 0.2.0) or keep current if untagged
        cand = f"{maj}.{min_}.{pat}"
        if f"v{cand}" not in existing_tags:
            return cand
        return f"{maj}.{min_}.{pat + 1}"
    if bump == "major":
        return f"{maj + 1}.0.0"
    if bump == "minor":
        return f"{maj}.{min_ + 1}.0"
    if bump == "patch":
        return f"{maj}.{min_}.{pat + 1}" if not pre else f"{maj}.{min_}.{pat}"
    if bump in ("rc", "dev"):
        # If current is already a matching prerelease on same core, increment N;
        # if current is a tagged stable release, bump patch first.
        base = f"{maj}.{min_}.{pat}"
        if not pre and f"v{base}" in existing_tags:
            base = f"{maj}.{min_}.{pat + 1}"
        n = 1
        while f"v{base}-{bump}.{n}" in existing_tags:
            n += 1
        return f"{base}-{bump}.{n}"

    raise ValueError(f"Unknown bump mode: {bump}")


def generate_changelog_section(version: str, prev_tag: str) -> str:
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    rev_range = f"{prev_tag}..HEAD" if prev_tag else "HEAD"
    raw = run_git("log", rev_range, "--no-merges", "--pretty=format:%s (%h)")

    groups: dict[str, list[str]] = {
        "Features": [],
        "Bug Fixes": [],
        "Performance & DSP": [],
        "Build, CI & Docs": [],
        "Other Changes": [],
    }
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("chore(release):"):
            continue
        low = line.lower()
        if low.startswith("feat"):
            groups["Features"].append(f"- {line}")
        elif low.startswith("fix"):
            groups["Bug Fixes"].append(f"- {line}")
        elif low.startswith("perf"):
            groups["Performance & DSP"].append(f"- {line}")
        elif low.startswith(("ci", "build", "docs", "chore", "refactor")):
            groups["Build, CI & Docs"].append(f"- {line}")
        else:
            groups["Other Changes"].append(f"- {line}")

    lines = [f"## [{version}] - {today}"]
    if prev_tag:
        lines.append(f"_Full Changelog: [{prev_tag}...v{version}]({REPO_URL}/compare/{prev_tag}...v{version})_")
        lines.append("")
    for heading, items in groups.items():
        if items:
            lines.append(f"### {heading}")
            lines.extend(items)
            lines.append("")
    if len(lines) <= 3:
        lines.append("- Maintenance release.")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def update_changelog(root: Path, version: str, prev_tag: str) -> str:
    section = generate_changelog_section(version, prev_tag)
    p = root / "CHANGELOG.md"
    text = p.read_text(encoding="utf-8") if p.exists() else "# Changelog\n\n## [Unreleased]\n"
    if re.search(rf"^## \[{re.escape(version)}\]", text, re.M):
        return section
    marker = "## [Unreleased]\n"
    if marker in text:
        text = text.replace(marker, marker + "\n" + section + "\n", 1)
    else:
        text = section + "\n" + text
    p.write_text(text, encoding="utf-8")
    return section


def main() -> int:
    ap = argparse.ArgumentParser(description="ku-seu unified versioning & tagging tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bump = sub.add_parser("bump", help="Compute next SemVer & channel metadata (JSON)")
    p_bump.add_argument("mode", choices=["release", "patch", "minor", "major", "rc", "dev", "custom"])
    p_bump.add_argument("--custom", default="")

    p_cl = sub.add_parser("changelog", help="Update CHANGELOG.md for version")
    p_cl.add_argument("version")
    p_cl.add_argument("--dry-run", action="store_true")

    p_val = sub.add_parser("validate", help="Validate tag against VERSION file")
    p_val.add_argument("tag")

    args = ap.parse_args()
    root = Path(run_git("rev-parse", "--show-toplevel") or ".")

    if args.cmd == "bump":
        cur = read_version_file(root)
        nxt = compute_next_version(cur, args.mode, args.custom)
        channel, prerelease = infer_channel(nxt)
        prev_tag = run_git("describe", "--tags", "--abbrev=0")
        print(json.dumps({
            "current": cur,
            "version": nxt,
            "tag": f"v{nxt}",
            "channel": channel,
            "prerelease": prerelease,
            "prev_tag": prev_tag,
        }))
        return 0

    if args.cmd == "changelog":
        parse_semver(args.version)
        prev_tag = run_git("describe", "--tags", "--abbrev=0")
        if args.dry_run:
            print(generate_changelog_section(args.version, prev_tag))
        else:
            sec = update_changelog(root, args.version, prev_tag)
            print(sec)
        return 0

    if args.cmd == "validate":
        tag = args.tag.strip()
        if not tag.startswith("v"):
            print(f"ERROR: Tag '{tag}' must start with 'v'", file=sys.stderr)
            return 1
        ver = tag[1:]
        parse_semver(ver)
        file_ver = read_version_file(root)
        if ver != file_ver:
            print(f"ERROR: Tag '{tag}' != VERSION file ('v{file_ver}')", file=sys.stderr)
            return 1
        channel, prerelease = infer_channel(ver)
        print(json.dumps({"tag": tag, "version": ver, "channel": channel, "prerelease": prerelease}))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
