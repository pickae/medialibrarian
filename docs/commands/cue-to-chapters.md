# `cue-to-chapters`

Converts a `.cue` sheet into an OGM chapter file (`CHAPTERNN=` /
`CHAPTERNNNAME=`), the form `mkvmerge` reads.

    cue-to-chapters <input.cue> <output.chapters>

| At a glance | |
| --- | --- |
| **Takes** | one `.cue` sheet |
| **Writes** | one chapter file |
| **Network** | none |

It takes those two file names and no options, so any other argument list prints
its usage and fails.

The first chapter starts at 0 even where the first track's `INDEX 01` is later,
so the chapters cover the file from its start. A sheet whose audio tracks are
spread over several `FILE`s gives an empty chapter file: its times count from the
start of each file, and it does not say how long the files are.
