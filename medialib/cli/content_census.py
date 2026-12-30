"""content-census: what a media library HOLDS, as five reports.

With -p they are counted off a media server instead of off a walk of the
disks - Plex, or Jellyfin where the mediaServer setting says so - and three
more come with them: the unique films or shows the server recognises, and
its extras by type.

The spec below is data, rendered and parsed by medialib.lib.clioptions, so the
help page and every refusal come out of the one renderer every command shares.
What reaches a terminal is pinned byte for byte by the recorded contract under
tests/data/cliContract rather than described here.
"""

import sys

from medialib import commands
from medialib.cli import census_run, census_server
from medialib.launch import launch
from medialib.lib import clioptions

# The name is the caller's to supply: a command started by another one prints the
# name that command was told, not its own.
USAGE_HEAD = """Usage:
    {program} [options] <inputPath>...
Argument:
    <inputPath>     The folder to census, recursively. The reports are written
                    into it, named after it. Several may be given: each is
                    censused as its own library, which is what lets
                    content-census-bi tell them apart afterwards - and each is
                    read by a worker of its own, since several paths means
                    several disks. With -p each is instead the title of a
                    library on the media server.
Options:"""

OPT_SPEC = """
p |  | Count the libraries of your media server instead of folders: each
                    <inputPath> is then the title of a library on the server
                    the mediaServer setting names (Plex by default), and the
                    census counts what the server HOLDS - unique films rather
                    than only files, with editions, duplicates and the extras
                    of each counted beside them, and the facets the server
                    filters on with them. One title is one library however
                    many drives its files sit on. Needs that server's settings
                    (plexUrl and plexToken, or jellyfinUrl, jellyfinApiKey and
                    jellyfinUser); -d and -u have no meaning here and are
                    refused.
d | <levels> | Take the libraries <levels> level(s) BELOW each <inputPath>
                    instead of the paths themselves: -d 1 makes every subfolder
                    of a given path a library of its own, -d 2 every grandchild,
                    and so on. Files sitting beside those folders, or above them
                    next to the path given, belong to no library and are not
                    censused. Each such library gets its own reports, named after
                    the way down to it (-d 1 over /media/Films writes
                    videoFilmsMarvel.csv for its Marvel subfolder), so the cube's
                    library axis gets a level to drill down into. The libraries
                    under one given path are censused one after the other - they
                    share that path's disk. Default 0: the paths given are the
                    libraries.
o | <dir> | Write the reports into <dir> instead of into the library, for
                    censusing a read-only or a shared library. With several
                    libraries this is what puts all their reports in one place.
                    Made if it is not there yet, so a run can be pointed at a
                    fresh folder without creating it first.
a |  | Also judge each file's size: the audio, video and images
                    reports get a "starved" / "adequate" / "generous" verdict on
                    every row, saying whether the bytes it was given are enough
                    for what it is - so a library can be counted by how much of
                    it is worth re-encoding. Off by default because the reading
                    behind it costs a decode of every picture, which over a
                    library of scans is a run of its own. Under -p the verdicts
                    are made from what the server states of each file, and cost
                    no reading at all.
u |  | Update the last census instead of repeating it: a file whose
                    path and size are the ones in the reports this run is about
                    to replace keeps its row, and only the others are read. Files
                    that are gone lose theirs. A row with an empty column is read
                    again, in case a tool that was missing then is here now.
                    Point -o at the folder the last reports went to. With no
                    report there, everything is read.
b |  | Also build the DuckDB hypercubes from the reports this run
                    writes, by handing them to content-census-bi. Only a
                    shorthand: that command can always be run on its own over
                    reports that already exist, which is the thing to do when the
                    census itself does not need repeating.
t |  | Write tab-separated .tsv files instead of comma-separated
                    .csv ones.
h |  | Print this help page.
"""

# -d is a number of levels, so anything else is a typo rather than a depth of
# zero: "-d one" silently censusing the paths themselves would look like the flag
# simply doing nothing.
OPT_CHECKS = """
d | nonNegInt | depth in levels
"""

OPT_VARS = "p d:depth o:outDir a:judgeSize u:updateLast b:runBI"
OPT_COLUMN = 20
OPT_LONG = ("p:server d:depth o:output-dir a:adequacy u:update "
            "b:build-cubes t:tsv h:help")


def spec(program: str) -> clioptions.Spec:
    """The script's declaration, with the program name it is started under."""
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        checks=OPT_CHECKS,
        column=OPT_COLUMN,
    ))


def cli(argv: list[str] | None = None) -> int:
    """The module's own entry point, and the console script's."""
    return launch(main, __spec__.name, argv)


def main(argv: list[str], program: str = "content-census",
         script_dir: str = "") -> int:
    """The command line, then the census. Returns the process status.

    -h prints the page and exits 0; an unusable command line prints the refusal
    and exits 1, which is what the CLI contract fixtures pin. An interrupted run
    exits 130, the repo's interrupt convention.
    """
    declaration = spec(program)
    result, status = clioptions.read_command_line(declaration, argv, 1)
    if result is None:
        return status

    # -t is a flag the script acts on itself rather than a value, so it is read
    # from what the parse recorded as given. As is -p: it changes what the
    # arguments NAME, which is the whole of the run below.
    tab = "t" in result.given
    via_server = "p" in result.given
    script_dir = script_dir or commands.script_dir()
    try:
        if via_server:
            return census_server.run(
                arguments=result.positionals,
                depth=int(result.values["depth"] or 0),
                update=bool(result.values["updateLast"]),
                out_dir=result.values["outDir"],
                run_bi=bool(result.values["runBI"]),
                separator="\t" if tab else ",",
                extension="tsv" if tab else "csv",
                script_dir=script_dir,
                program=program,
                adequacy=bool(result.values["judgeSize"]),
            )
        return census_run.run(
            arguments=result.positionals,
            depth=int(result.values["depth"] or 0),
            out_dir=result.values["outDir"],
            run_bi=bool(result.values["runBI"]),
            separator="\t" if tab else ",",
            extension="tsv" if tab else "csv",
            script_dir=script_dir,
            program=program,
            adequacy=bool(result.values["judgeSize"]),
            update=bool(result.values["updateLast"]),
        )
    except census_run.Refusal as refusal:
        sys.stderr.write(refusal.text)
        return refusal.status


if __name__ == "__main__":
    sys.exit(cli())
