#!/usr/bin/env python3
"""Write the released sections of docs/orgmode/changelog.org from CHANGELOG.md.

towncrier writes the release notes into CHANGELOG.md from
docs/newsfragments. This renders every released section below the
towncrier marker as Org, so the Org changelog (and the rst that
docs/export.el writes from it) never drifts from the Markdown one.
Everything in changelog.org above the first release heading, the title
block and the empty Unreleased stub, is kept as it stands.

Markdown inline code becomes Org code (~x~, or =x= when the text holds
a tilde), links become Org links, *emphasis* becomes /emphasis/ and
**strong** becomes *strong*. A code span that Org cannot mark up where
it stands is an error that names the CHANGELOG.md line, rather than a
broken page.

`--check` fails when changelog.org differs from the render.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "CHANGELOG.md"
ORG = ROOT / "docs" / "orgmode" / "changelog.org"
MARKER = "<!-- towncrier release notes start -->"

RELEASE_MD = re.compile(r"^## \[(\d+\.\d+\.\d+)\](?: - (\d{4}-\d{2}-\d{2}))?\s*$")
SECTION_MD = re.compile(r"^### (.+?)\s*$")
RELEASE_ORG = re.compile(r"^\*\* \d+\.\d+\.\d+(?: \(\d{4}-\d{2}-\d{2}\))?\s*$", re.MULTILINE)
CODE = re.compile(r"`([^`]+)`")
LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
EMPHASIS = re.compile(r"(?<![\w*])\*([^*\s](?:[^*]*[^*\s])?)\*(?![\w*])")
STRONG = re.compile(r"(?<![\w*])\*\*([^*\s](?:[^*]*[^*\s])?)\*\*(?![\w*])")

# Org's default emphasis borders (org-emphasis-regexp-components).
PRE = set("-('\"{ \t\n")
POST = set("-.,:!?;'\")}\\[ \t\n")


class RenderError(ValueError):
    pass


def code(text: str, before: str, after: str, line: int) -> str:
    if text != text.strip():
        raise RenderError(f"CHANGELOG.md:{line}: code `{text}` starts or ends with a space")
    if before not in PRE or after not in POST:
        raise RenderError(
            f"CHANGELOG.md:{line}: code `{text}` touches {before!r} or {after!r};"
            " Org needs a space or punctuation around it"
        )
    for mark in "~=":
        if mark not in text:
            return f"{mark}{text}{mark}"
    raise RenderError(f"CHANGELOG.md:{line}: code `{text}` holds both ~ and =")


def prose(text: str) -> str:
    text = LINK.sub(lambda m: f"[[{m.group(2)}][{m.group(1)}]]", text)
    text = EMPHASIS.sub(lambda m: f"/{m.group(1)}/", text)
    # After the emphasis, because Org's *strong* is Markdown's *emphasis*.
    return STRONG.sub(lambda m: f"*{m.group(1)}*", text)


def inline(body: str, first_line: int) -> str:
    out = []
    last = 0
    for found in CODE.finditer(body):
        out.append(prose(body[last : found.start()]))
        before = body[found.start() - 1] if found.start() else "\n"
        after = body[found.end()] if found.end() < len(body) else "\n"
        line = first_line + body.count("\n", 0, found.start())
        out.append(code(found.group(1), before, after, line))
        last = found.end()
    out.append(prose(body[last:]))
    return "".join(out)


def render_releases(md: str) -> str:
    if MARKER not in md:
        raise RenderError(f"CHANGELOG.md has no '{MARKER}' line")
    head, body = md.split(MARKER, 1)
    first_line = head.count("\n") + 1
    lines = body.split("\n")
    out: list[str] = []
    prose_lines: list[str] = []
    prose_start = first_line

    def flush() -> None:
        if prose_lines:
            out.append(inline("\n".join(prose_lines), prose_start))
            prose_lines.clear()

    for offset, line in enumerate(lines):
        number = first_line + offset
        release = RELEASE_MD.match(line)
        section = SECTION_MD.match(line)
        if release or section:
            flush()
            if release:
                version, date = release.groups()
                out.append(f"** {version}" + (f" ({date})" if date else ""))
            else:
                out.append(f"*** {section.group(1)}")
            continue
        if line.startswith("#"):
            raise RenderError(f"CHANGELOG.md:{number}: unexpected heading {line!r}")
        if line.startswith("*") or re.match(r"^\s*(#(\s|\+|$)|\||:(\s|$))", line):
            # A heading, comment, keyword, table or fixed-width line in Org.
            raise RenderError(f"CHANGELOG.md:{number}: line would be Org markup: {line!r}")
        if not prose_lines:
            prose_start = number
        prose_lines.append(line)
    flush()
    text = "\n".join(out).strip("\n")
    return re.sub(r"\n{3,}", "\n\n", text) + "\n"


def render(md: str, org: str) -> str:
    first = RELEASE_ORG.search(org)
    preamble = org[: first.start()] if first else org
    if not re.search(r"^\*\* Unreleased\s*$", preamble, re.MULTILINE):
        raise RenderError("changelog.org has no '** Unreleased' heading above the releases")
    return preamble.rstrip("\n") + "\n\n" + render_releases(md)


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: render_changelog_org.py [--check]", file=sys.stderr)
        return 2
    try:
        rendered = render(MD.read_text(encoding="utf-8"), ORG.read_text(encoding="utf-8"))
    except RenderError as err:
        print(err, file=sys.stderr)
        return 1
    if argv == ["--check"]:
        if ORG.read_text(encoding="utf-8") != rendered:
            print("docs/orgmode/changelog.org differs from the render of CHANGELOG.md", file=sys.stderr)
            print("run: python3 scripts/render_changelog_org.py", file=sys.stderr)
            return 1
        print("docs/orgmode/changelog.org matches CHANGELOG.md")
        return 0
    ORG.write_text(rendered, encoding="utf-8")
    print("wrote docs/orgmode/changelog.org")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
