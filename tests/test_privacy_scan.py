"""Check filenames and text in the code repository and configured dataset."""

import os
from pathlib import Path
import re

from mcs_bench.paths import DEFAULT_ANNOTATIONS_DIR, DEFAULT_IMAGES_DIR, DEFAULT_SUBSETS_DIR


ROOT = Path(__file__).resolve().parents[1]
# Exclude installed dependencies and tool metadata from the release inventory.
TOOL_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
PRIVATE_NAMES = [
    "in" + "school", "in" + "school_" + "A800", "4090" + "X8", "root_" + "4090",
    "Ever" + "glow", "shop" + "bench", "ACL" + "2026/", "A100_4/" + "backup_data/",
]
PRIVATE_ADDRESS = ".".join(["121", "41", "225", "141"])
TERMS = ["proto" + "col", "controlled" + " test"]


def literal_pattern(values):
    return re.compile("|".join(map(re.escape, values)), re.IGNORECASE)


RULES = {
    "timestamped screenshot name": re.compile(r"Screenshot_20\d{2}", re.IGNORECASE),
    "internal identifier": literal_pattern(PRIVATE_NAMES),
    "internal endpoint": re.compile(
        re.escape(PRIVATE_ADDRESS)
        + r"|(?<!\d)(?:" + "|".join(map(str, (6000 + 8, 8700 + 88))) + r")(?!\d)"
        + r"|(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))"
          r"(?:\.\d{1,3}){2}(?![\d.])"
    ),
    "developer path": re.compile(r"/(?:data\d+|home|Users)/[\w.-]+"),
    "private key": re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
    "SSH configuration": re.compile(r"^\s*(?:HostName|IdentityFile)\s+\S", re.MULTILINE | re.I),
    "credential token": re.compile(
        r"(?:\bsk-(?:proj-|ant-)?[a-zA-Z0-9_-]{16,}|\bgh[pousr]_[a-zA-Z0-9]{20,}|"
        r"\bgithub_pat_[a-zA-Z0-9_]{30,}|\bAIza[a-zA-Z0-9_-]{35}|"
        r"\bxox[baprs]-[a-zA-Z0-9-]{12,}|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|"
        r"https?://[^\s/@]+:[^\s/@]+@)"
    ),
    "literal credential": re.compile(
        r"""(?ix)["']?\b(?:[a-z][a-z0-9_]*_)?(?:api[_-]?key|password|passwd|secret|token)\b["']?
        \s*[:=]\s*["'](?!(?:\$|\{|<))[\w./+=:@-]+["']"""
    ),
    "plaintext configuration credential": re.compile(
        r"(?im)^\s*(?:export\s+)?(?:[A-Z][A-Z0-9_]*_)?(?:API_KEY|PASSWORD|SECRET|TOKEN)"
        r"\s*[:=]\s*(?!(?:None|null|true|false)\s*$)[\w+./=-]+\s*$"
    ),
    "documentation terminology": literal_pattern(TERMS),
}


def read_text_if_present(path):
    with path.open("rb") as stream:
        prefix = stream.read(512)
        if prefix.startswith((b"\xff\xfe", b"\xfe\xff")):
            return (prefix + stream.read()).decode("utf-16")
        if b"\0" in prefix or prefix.startswith((b"%PDF-", b"\xff\xd8", b"\x89PNG", b"wOF2")):
            return None
        data = prefix + stream.read()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        # Plain text with a legacy encoding may still contain an ASCII credential.
        return data.decode("latin-1")


def release_files():
    dataset_dirs = (DEFAULT_ANNOTATIONS_DIR, DEFAULT_IMAGES_DIR, DEFAULT_SUBSETS_DIR)
    parent = DEFAULT_ANNOTATIONS_DIR.parent
    if dataset_dirs == tuple(parent / name for name in ("annotations", "images", "subsets")):
        # A standard dataset checkout also contains top-level text such as its card.
        dataset_dirs = (parent,)
    roots = {ROOT, *dataset_dirs}
    for root in sorted(roots):
        if roots.intersection(root.parents):
            continue
        for base, directories, files in os.walk(root):
            directories[:] = [name for name in directories if name not in TOOL_DIRS]
            for name in files:
                path = Path(base, name)
                yield path, path.relative_to(root)


def test_release_text_privacy():
    issues = []
    for path, relative_path in release_files():
        contents = read_text_if_present(path)
        for label, pattern in RULES.items():
            if pattern.search(relative_path.as_posix()):
                issues.append(f"{path} ({label} in filename)")
            if contents is not None:
                match = pattern.search(contents)
                if match:
                    line = contents.count("\n", 0, match.start()) + 1
                    issues.append(f"{path}:{line} ({label})")
    assert not issues, "\n".join(issues)
