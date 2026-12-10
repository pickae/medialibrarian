"""The agent skills in .agents/skills point at things that still exist.

A skill says when to use which command and in what order; the facts it points
to live elsewhere - flags in each command's recorded `-h` page
(tests/data/cliContract), behaviour in docs/. A skill drifts silently when a
flag is renamed, a doc section is retitled or a command is added, so each of
those is checked here:

- every flag a skill mentions is on the `-h` page of the command it is said of;
- every command is in exactly one skill's table, and a table names no command
  that is not one;
- every doc path and anchor a skill names exists;
- every skill is reachable from .claude/skills, which is where Claude Code
  looks, as a link to the one copy in .agents/skills.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from medialib import commands
from tests import blackbox

pytestmark = pytest.mark.fs

_SKILLS = blackbox.REPO / ".agents" / "skills"
_CLAUDE_SKILLS = blackbox.REPO / ".claude" / "skills"
_PAGES = blackbox.DATA / "cliContract"

_NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_SPAN = re.compile(r"`([^`]+)`")
_FLAG = re.compile(r"^-([A-Za-z])\b")
_DOC = re.compile(r"\b(docs/[\w./-]+?\.md)(?:#([\w-]+))?")
_TABLE_COMMAND = re.compile(r"^\|\s*`([a-z0-9-]+)`\s*\|", re.M)


def _skills() -> dict[str, Path]:
    return {path.parent.name: path
            for path in sorted(_SKILLS.glob("*/SKILL.md"))}


def _split(path: Path) -> tuple[dict[str, str], str]:
    """The frontmatter's fields and the body of a SKILL.md."""
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), "%s has no frontmatter" % path
    head, body = text[4:].split("\n---\n", 1)
    fields = {}
    for line in head.splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields, body


def _table_commands(body: str) -> list[str]:
    return _TABLE_COMMAND.findall(body)


def _commands_named(text: str) -> set[str]:
    """The commands a piece of text is about: named in backticks, or by their
    doc page."""
    named = {span for span in _SPAN.findall(text) if span in commands.COMMANDS}
    named |= {Path(doc).stem for doc, _ in _DOC.findall(text)
              if doc.startswith("docs/commands/")}
    return named


def _blocks(body: str):
    """(heading, block) for each paragraph, list item and table row, with the
    heading of the section it is in."""
    heading = ""
    for chunk in re.split(r"\n\s*\n|\n(?=\d+\. |- |\|)", body):
        stripped = chunk.strip()
        if stripped.startswith("#"):
            heading = stripped
            continue
        yield heading, stripped


def _flags_on_page(command: str) -> set[str] | None:
    """The option letters `command -h` lists, or None for a command with no
    help page (it takes no options)."""
    page = _PAGES / command / "h.out"
    if not page.is_file():
        return None
    return set(re.findall(r"^\s+-([A-Za-z])\b", page.read_text(encoding="utf-8"),
                          re.M))


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading."""
    text = heading.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _anchors(doc: Path) -> set[str]:
    seen: dict[str, int] = {}
    anchors = set()
    in_fence = False
    for line in doc.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_fence = not in_fence
        match = re.match(r"^#{1,6}\s+(.*)$", line)
        if match and not in_fence:
            slug = _slug(match.group(1))
            count = seen.get(slug, 0)
            seen[slug] = count + 1
            anchors.add(slug if count == 0 else "%s-%d" % (slug, count))
    return anchors


def test_there_are_skills_to_check():
    """An empty glob would pass every check below by checking nothing."""
    assert len(_skills()) >= 3


@pytest.mark.parametrize("name", sorted(_skills()))
def test_the_frontmatter_names_the_folder_and_says_when(name):
    fields, _ = _split(_skills()[name])
    assert fields.get("name") == name
    assert _NAME.match(name), "%s is not lowercase kebab-case" % name
    description = fields.get("description", "")
    assert description.lower().startswith("use when the user asks"), description
    assert len(description) <= 1024


def test_every_command_is_in_exactly_one_skill():
    owners: dict[str, list[str]] = {}
    for name, path in _skills().items():
        for command in _table_commands(_split(path)[1]):
            owners.setdefault(command, []).append(name)
    unknown = sorted(set(owners) - set(commands.COMMANDS))
    assert not unknown, "skills list commands that do not exist: %s" % unknown
    missing = sorted(set(commands.COMMANDS) - set(owners))
    assert not missing, "commands no skill covers: %s" % missing
    twice = {command: names for command, names in owners.items()
             if len(names) > 1}
    assert not twice, "commands in more than one skill: %s" % twice


@pytest.mark.parametrize("name", sorted(_skills()))
def test_every_command_a_skill_names_exists(name):
    """A backticked word shaped like a command - kebab-case, and in the
    skill's own table or starting like one - is one."""
    body = _split(_skills()[name])[1]
    prefixes = {command.split("-")[0] for command in commands.COMMANDS}
    for span in _SPAN.findall(body):
        word = span.split()[0]
        if (_NAME.match(word) and "-" in word
                and word.split("-")[0] in prefixes
                and not word.startswith("-")):
            assert word in commands.COMMANDS, (
                "%s names %r, which is no command" % (name, word))


@pytest.mark.parametrize("name", sorted(_skills()))
def test_every_flag_a_skill_mentions_is_on_that_commands_help_page(name):
    """A flag is said of the commands its paragraph names, else those its
    section heading names, else every command in the skill's table that takes
    options."""
    body = _split(_skills()[name])[1]
    in_table = _table_commands(body)
    for heading, block in _blocks(body):
        flags = {match.group(1) for span in _SPAN.findall(block)
                 for match in [_FLAG.match(span)] if match}
        flags.discard("h")
        if not flags:
            continue
        about = (_commands_named(block) - {""}
                 or _commands_named(heading)
                 or {c for c in in_table if _flags_on_page(c) is not None})
        for command in sorted(about):
            on_page = _flags_on_page(command)
            assert on_page is not None, (
                "%s gives %s a flag, but it takes no options" % (name, command))
            for flag in sorted(flags):
                assert flag in on_page, (
                    "%s mentions -%s for %s, which its -h does not list:\n%s"
                    % (name, flag, command, block))


@pytest.mark.parametrize("name", sorted(_skills()))
def test_every_doc_and_anchor_a_skill_names_exists(name):
    body = _split(_skills()[name])[1]
    pointers = _DOC.findall(body)
    assert pointers, "%s points at no doc at all" % name
    for doc, anchor in pointers:
        path = blackbox.REPO / doc
        assert path.is_file(), "%s points at %s, which is not there" % (name, doc)
        if anchor:
            assert anchor in _anchors(path), (
                "%s points at %s#%s; that section is not there" % (name, doc,
                                                                  anchor))


def test_the_anchor_rule_matches_github():
    """The slug rule the anchor check relies on, on headings shaped like the
    docs' own."""
    assert _slug("Asking for it (`-A`)") == "asking-for-it--a"
    assert _slug("Single-task sweeps (`-O`)") == "single-task-sweeps--o"
    assert _slug("Phones over MTP") == "phones-over-mtp"


@pytest.mark.parametrize("name", sorted(_skills()))
def test_claude_code_reaches_every_skill_through_a_link(name):
    """Claude Code reads .claude/skills and not .agents/skills, so each skill
    has a link there to the one copy. A checkout without symlink support
    holds the link as a file naming its target, which is what git writes."""
    link = _CLAUDE_SKILLS / name
    target = "../../.agents/skills/%s" % name
    if link.is_symlink():
        assert os.readlink(link).replace("\\", "/") == target
        assert (link / "SKILL.md").is_file()
    else:
        assert link.is_file(), "no .claude/skills/%s link" % name
        assert link.read_text(encoding="utf-8").strip() == target


def test_claude_skills_holds_only_links_to_skills():
    """A skill copied into .claude/skills rather than linked would drift from
    the one in .agents/skills."""
    if not _CLAUDE_SKILLS.exists():
        pytest.fail("no .claude/skills")
    assert sorted(path.name for path in _CLAUDE_SKILLS.iterdir()) == sorted(
        _skills())
