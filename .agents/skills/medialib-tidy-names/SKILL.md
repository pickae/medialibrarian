---
name: medialib-tidy-names
description: Use when the user asks to untangle, tidy, clean up or fix the file and folder names in a directory or on an Android phone (release tags, junk prefixes, messy separators, mixed date styles, sorting dated files into year folders, numbering files), or asks which junk fragments their names still carry. These commands rename in place.
---

# Tidying names with medialib

Doc paths are relative to the medialib repository root. Flags and defaults come
from the command's `-h`; read it before choosing options.

| Command | Use when | Read |
| --- | --- | --- |
| `clean-folder-structure` | the names in a local folder tree, or a phone's MTP mount, need cleaning | docs/commands/clean-folder-structure.md, `-h` |
| `clean-folder-structure-adb` | the phone folder is given by its on-device path (`/sdcard/…`); otherwise the command above hands over by itself | docs/commands/clean-folder-structure-adb.md, `-h` |
| `find-fragment-candidates` | cleaned names still carry the same tags; reports candidates for the fragments list and renames nothing | docs/commands/find-fragment-candidates.md, `-h` |

Intent to option, for `clean-folder-structure` (confirm in `-h`): dates in mixed
forms → `-d`; dated files into year folders → `-y`; number the files instead of
cleaning their names → `-n`; another fragments list → `-f`.

## Workflow for a `clean-folder-structure` run

1. **Agree on the scope**: one exact folder. Refuse a home directory, a drive or
   filesystem root, and a git repository or any folder inside one; ask for a
   narrower folder instead.
2. **Copy first** (`cp -a <dir> <copy>`) when the user asks, or when the data
   cannot be replaced. Renames are not undone (docs/file-safety.md).
3. **Preview** with `-p` plus the agreed options. Read the `before.tree` and
   `after.tree` it leaves in the folder
   (docs/commands/clean-folder-structure.md#optional-passes) and summarise the
   difference for the user: what kinds of names change, a few examples, folders
   that merge or disappear, anything surprising.
4. **Delete `before.tree` and `after.tree`** from the folder before the real
   run, so they are not cleaned as part of the library.
5. **Apply only after the user approves**, with the same options minus `-p`.
6. **Report the end-of-run safety recap**: the renames skipped for safety, with
   their paths (docs/file-safety.md), or that there were none.
7. **Only some subfolders?** Run once per subfolder, never on their parent: a
   run on the parent cleans every sibling and strips the affixes the siblings
   share (docs/commands/clean-folder-structure.md#how-names-are-cleaned).

**A phone**: read docs/commands/clean-folder-structure.md#phones-over-mtp (and,
for an on-device path, docs/commands/clean-folder-structure-adb.md) first, then
tell the user what their setup needs before you run anything.

**Junk the cleaner misses**: run `find-fragment-candidates`, show the user the
candidates, and add only the ones they approve to the fragments list
(docs/commands/clean-folder-structure.md#fragments). Then preview again.

## Running commands

- Pass `-A` only when the user asks for language-model help
  (docs/models.md#asking-for-it--a).
- A run can take minutes to hours, longer with `-A` or on a large tree. Start
  long runs in the background, or with the shell tool's longest timeout, and
  check on their output instead of waiting in one blocking call that times out
  (stopping one: docs/file-safety.md#stopping-a-run).
- When you run on the same local model server medialib's `-A` uses, you share
  its slots: docs/models.md#sharing-a-server-with-an-agent-session.
