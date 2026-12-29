"""videoserver-sync: what was watched, when, how it was rated and what is still
wanted, carried from one provider to another - a media server, or a site that
keeps a diary.

A run reads both sides, works out what the target lacks of the source and says
it. Only with -w is any of it written. Nothing is ever removed: nothing is marked
unwatched, no rating is replaced, and nothing leaves a watchlist.

With -r it also renames the files of a library both servers have, so that the
target reads them. A server may take a renamed file for one it has never seen,
and forget what was watched. So what both said of such a file is kept before it
is renamed, and stands in for what they say of it until the target has it.

Who the providers are and what each can take is `medialib/lib/syncproviders.py`;
what the target lacks is `medialib/lib/watchsync.py`. Neither they nor this
command know one provider from another.
"""

import collections
import datetime
import os
import sys
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple, cast

from medialib import commands
from medialib.launch import launch
from medialib.lib import (
    ailetterboxd,
    clioptions,
    filmids,
    keepparts,
    mediaserver,
    runlog,
    servernames,
    serverrename,
    syncproviders,
    syncstate,
    tooldeps,
    watchsync,
)
from medialib.lib.filmmatch import Found
from medialib.lib.syncproviders import (
    FileProvider,
    Outcome,
    Provider,
    ProviderError,
    Side,
    SyncProvider,
)
from medialib.lib.watchsync import Can, Change, State

PARTS = ("watched", "ratings", "progress", "watchlist")

USAGE_HEAD = """Usage:
    {program} [options] --from <provider>[=<which>]
                     --to <provider>[=<which>] [<path>...]
Between two media servers, a <path>, a file or a folder, limits the run to the
films and episodes in it. With -r it says what is renamed.
Providers:
    plex[=<number>]     The Plex server plexUrl and plexToken name. <number> is
                        another account's on it, listed at <plexUrl>/accounts,
                        which can only be the source.
    jellyfin[=<user>]   The Jellyfin server jellyfinUrl and jellyfinApiKey name,
                        for jellyfinUser or the user named here.
    letterboxd[=<export.zip|account>]
                        A Letterboxd account. As the source, give its data
                        export (Settings > Data > Export), or its name, whose
                        public feed holds the fifty or so latest diary entries.
                        The first run needs an export. As the target, it gets a
                        file to upload.
    trakt[=<account>]   A Trakt account: the one signed in, or the one named. The
                        first run, in a terminal, gives a code to enter on
                        Trakt's site.
Environment:
    plexUrl             The Plex server, e.g. http://192.168.1.10:32400
    plexToken           Its X-Plex-Token.
    jellyfinUrl         The Jellyfin server, e.g. http://192.168.1.10:8096
    jellyfinApiKey      An API key it made (Dashboard > API Keys).
    jellyfinUser        The user whose library this is.
    traktClientId       The client id of an application made at
                        https://app.trakt.tv/settings/apps/api/new
    tmdbApiKey          Finds films the two sides have under other titles.
Options:"""

OPT_SPEC = """
f | <provider> | Read what was watched from this one. Required.
t | <provider> | Bring this one up to date with it. Required.
w |  | Write it. Without this, a run only says what it would
                    change.
b |  | Both ways: also bring --from up to date with --to.
O | <parts> | Only these, comma-separated: watched, ratings,
                    progress (how far something begun was played),
                    watchlist. Default: all of them.
s | <names> | Only the servers' libraries with these titles,
                    comma-separated. Default: every one. A watchlist belongs to
                    the account, and is not limited by it, nor by a <path>.
r |  | Also rename the films and shows in each <path>, where
                    they are named in a way --to would misread. With -w; without
                    it the new names are only listed.
E |  | With -r and --to plex: write the version labels of a
                    film kept in several cuts as Plex's {edition-...}.
k |  | With -r: write names that Plex and Jellyfin both read,
                    ' - {edition-...}' for a cut. For a library that both
                    serve. Jellyfin shows the braces.
o | <file> | Where a provider that takes a file gets it. Default:
                    logs/<provider>-import-<date>.csv in the medialib data
                    directory. A file already there is kept, and the new one
                    gets a number.
F |  | Read everything rather than what changed since the last
                    run - which a run also does by itself once a week, to see
                    what was removed or marked unplayed.
S | <dir> | Remember what each provider had, and what it was told,
                    in <dir>. Default: data/videoserver-sync in the medialib
                    data directory.
h |  | Print this help page.
"""

OPT_VARS = ("f:source t:target w:write b:both O:parts s:sections r:rename "
            "E:editions k:bothNames o:out F:whole S:stateDir")
OPT_COLUMN = 20
OPT_LONG = ("f:from t:to w:write b:both O:only s:sections r:rename "
            "E:editions k:both-names o:output F:full S:state h:help")


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        checks="",
        column=OPT_COLUMN,
    ))


class End(NamedTuple):
    """One of the two providers of a run, as it was read."""

    name: str
    provider: Provider
    sync: SyncProvider
    kept: syncstate.Kept
    side: Side


class Plan(NamedTuple):
    """What one direction of a run would change."""

    source: End
    target: End
    changes: Sequence[Change]
    wanted: Sequence[State]
    unlisted: Sequence[State]           # wanted, and not in the target's library
    unwanted: Sequence[State]           # of a kind its watchlist does not take
    disagree: Sequence[tuple]           # (source State, target State)
    refused: Sequence[State]
    absent: Sequence[State]
    ambiguous: Sequence[tuple]          # (Film, Found)


# --- the command line -----------------------------------------------------------

def _ends(source: str | None, target: str | None) -> tuple:
    """The two providers named, each with its ``which``, or a UsageError."""
    if not (source and target):
        raise clioptions.UsageError(
            "--from and --to are both needed. The providers are %s."
            % ", ".join(syncproviders.PROVIDERS))
    one, other = syncproviders.named(source), syncproviders.named(target)
    if one[0] is other[0] and not one[0].twice:
        raise clioptions.UsageError("%s cannot be synced with itself."
                                    % one[0].display)
    if not (one[0].accounts or one[1]):
        raise clioptions.UsageError("--from %s needs %s: %s=<which>." % (
            one[0].name, one[0].which, one[0].name))
    return one, other


def _check_paths(paths: Sequence[str], providers: Sequence[Provider]) -> None:
    """Paths a run can be limited to, or a UsageError."""
    for provider in providers if paths else ():
        if not provider.files:
            raise clioptions.UsageError(
                "A path limits a run between two media servers, and %s keeps no "
                "files." % provider.display)
    for path in paths:
        if not os.path.exists(path):
            raise clioptions.UsageError('"%s" does not exist.' % path)


def _check_renaming(target: Provider, paths: Sequence[str], editions: bool) -> None:
    """That -r has something to rename, and -E a server to do it for, or a
    UsageError."""
    if target.layout is None:
        raise clioptions.UsageError("-r renames files so that --to reads them, and "
                                    "%s keeps none." % target.display)
    if not paths:
        raise clioptions.UsageError("-r needs the <path> of what is to be renamed.")
    if editions and not target.layout.editions:
        raise clioptions.UsageError("-E writes editions, which %s does not have."
                                    % target.display)


def _named_list(value: str | None) -> tuple:
    return tuple(filter(None, (name.strip() for name in (value or "").split(","))))


# --- reading --------------------------------------------------------------------

def _opened(named: Sequence, outs: Sequence[str], directory: str) -> list:
    """Each provider as (name, provider, sync, what is remembered of it)."""
    found = []
    for (provider, which), out in zip(named, outs, strict=True):
        sync = provider.open(which, out)
        name = provider.display
        if named[0][0] is named[1][0]:
            name += " (%s)" % (which or "the user the settings name")
        found.append((name, provider, sync, syncstate.load(syncstate.path_for(
            directory, provider.name, sync.account()))))
    if found[0][3].path == found[1][3].path:
        raise ProviderError("--from and --to name the same account")
    return found


def _read(opened: tuple, whole: bool) -> End:
    name, provider, sync, kept = opened
    side = sync.read(kept.read, whole)
    runlog.log("%s: %s, %s" % (name, _counted(side.items), "read whole"
               if side.whole else "what changed since the last run read"))
    return End(name, provider, sync, kept, side)


def _identified(end: End, other: End) -> End:
    """``end`` with TMDb's ids for the films ``other`` does not settle."""
    ids = filmids.looked_up([state.film for state in _films(end.side.items)],
                            [state.film for state in _films(other.side.items)],
                            end.kept.ids)

    def filled(states: Sequence[State]) -> list:
        return [state._replace(film=filmids.with_ids(state.film, ids))
                if state.kind == "movie" else state for state in states]
    return end._replace(kept=end.kept._replace(ids=ids), side=end.side._replace(
        items=filled(end.side.items), wanted=filled(end.side.wanted)))


def _remember(end: End, changed: bool) -> None:
    """Keep what the next run is to know. A run that changes nothing keeps only
    copies: what a provider was told, and is done with, stays as it was."""
    syncstate.save(end.kept._replace(read=end.side.keep)
                   if changed or end.side.copy else end.kept)


# --- renaming -------------------------------------------------------------------

class Renaming(NamedTuple):
    """What -r is to do: the folders with their renames, and whether they are
    made."""

    folders: Sequence[serverrename.Folder] = ()
    names: Sequence = ()                # every file and folder, as (from, to)


def _planned(target: Provider, sync: SyncProvider, paths: Sequence[str],
             editions: bool, both: bool) -> Renaming:
    keeper = cast(FileProvider, sync)
    why = keeper.misreads()
    if why:
        raise ProviderError("-r: " + why)
    layout = cast(servernames.Layout, target.layout)
    # Names for both that lose a cut to Plex are not names for both.
    folders = serverrename.plan(paths, layout, editions or both and layout.editions, both)
    return Renaming(folders, serverrename.expected(folders))


def _report_renames(renaming: Renaming, target: str) -> None:
    folders = renaming.folders
    if renaming.names:
        runlog.result("%d file(s) and folder(s) to rename for %s:"
                      % (len(renaming.names), target))
        for old, new in renaming.names:
            runlog.result('  "%s" -> "%s"' % (old, os.path.basename(new)))
    else:
        runlog.result("Nothing to rename for %s" % target)
    for folder in folders:
        if folder.renames.why:
            runlog.warn('"%s" is not renamed: %s' % (folder.path, folder.renames.why))
        for note in folder.renames.notes:
            runlog.warn('"%s": %s' % (folder.path, note))
        if folder.beside:
            runlog.warn('"%s" is read right only once these are renamed too: %s' % (
                folder.path, ", ".join('"%s"' % name for name in folder.beside)))


def _files_below(paths: Sequence[str]) -> list[str]:
    found: list[str] = []
    for path in map(os.path.abspath, paths):
        if os.path.isfile(path):
            found.append(path)
        for folder, _folders, names in os.walk(path):
            found.extend(os.path.join(folder, name) for name in names)
    return found


def _where_now(files: Sequence[str], renames: Sequence) -> dict:
    """The names of the files that ``renames`` moves, and the ones they get."""
    return watchsync.new_names(
        (path, now) for path in files
        if (now := serverrename.now_at(path, renames)) != path)


def _with_moved(end: End, names: dict) -> End:
    """``end`` with what it says of the items whose files are among ``names``
    kept, under the names they get."""
    known = [state for state in end.side.items if watchsync.is_one_of(state, set(names))
             and (state.watched or state.rating or state.position or state.times)]
    before = watchsync.standing_in(
        [watchsync.renamed(state, names) for state in end.kept.moved],
        [watchsync.renamed(state, names) for state in known])
    return end._replace(kept=end.kept._replace(moved=tuple(before)))


def _rename(ends: Sequence[End], renaming: Renaming, files: Sequence[str],
            log_file: Callable[[str], str]) -> tuple:
    """Rename what was planned, once what is known of it is kept. Gives the
    ends, the new names of the files, by the old ones, and what failed."""
    kept = [_with_moved(end, _where_now(files, renaming.names)) for end in ends]
    for end in kept:
        _remember(end, changed=True)
    moved = serverrename.carry_out(renaming.folders, log_file)
    names = _where_now(files, moved.done)
    kept = [_with_moved(end, names) for end in ends]
    for end in kept:
        _remember(end, changed=True)
    if moved.done:
        runlog.result("%d file(s) and folder(s) renamed" % len(moved.done))
    for path, why in moved.failed:
        runlog.error('"%s": %s' % (path, why))
    for end in kept:
        _rescan(end, files, moved.done, names)
    return kept, names, moved.failed


def _rescan(end: End, files: Sequence[str], done: Sequence, names: dict) -> None:
    """Have a server look at every folder something was renamed in, where the
    server has it."""
    folders = {os.path.dirname(path) for state in end.side.items
               if watchsync.is_one_of(state, set(names))
               for path in watchsync.renamed(state, names).files}
    if not folders:
        folders = {os.path.dirname(serverrename.now_at(path, done)) for path in files
                   if serverrename.now_at(path, done) != path}
    for folder in sorted(folders):
        try:
            cast(FileProvider, end.sync).rescan(folder)
        except ProviderError as error:
            runlog.warn("%s: could not be asked to scan \"%s\" again: %s"
                        % (end.name, folder, error))
    if folders:
        runlog.log("%s: asked to scan %d folder(s) again" % (end.name, len(folders)))


def _awaited(end: End, target: End) -> list[State]:
    """The renamed items ``target`` does not list under their new names yet."""
    listed = {name for state in target.side.items
              for name in watchsync.file_names(state.files)}
    return [state for state in end.kept.moved if not watchsync.is_one_of(state, listed)]


def _told(end: End, plans: Sequence[Plan], failed: Sequence[State],
          parts: frozenset) -> End:
    """``end`` without the renamed items every target of the run has by now."""
    refused = {id(state) for state in failed}
    left = []
    for state in end.kept.moved:
        for one in plans:
            target = one.target
            have = next((item for item in target.side.items if item.kind == state.kind
                         and watchsync.is_one_of(item, watchsync.file_names(state.files))
                         and (not state.at or item.at == state.at)), None)
            if have is None:
                left.append(state)
                break
            lacks = watchsync.diff([(state, have)], target.sync.can).changes
            written = any(change.target is not None and change.target.item is have.item
                          for change in one.changes) and id(have) not in refused
            if lacks and not (written and parts == frozenset(PARTS)):
                left.append(state)
                break
    return end._replace(kept=end.kept._replace(moved=tuple(left)))


# --- the plan -------------------------------------------------------------------

def _limited(can: Can, parts: frozenset) -> Can:
    """What a provider takes, less what this run is not to carry."""
    if "watched" not in parts:
        can = can._replace(marks=False, plays="none", creates=False, counts=False)
    return can._replace(ratings=can.ratings and "ratings" in parts,
                        progress=can.progress and "progress" in parts,
                        watchlist=can.watchlist if "watchlist" in parts else "none")


def _of(states: Sequence[State], sections: tuple) -> list:
    """The items in the libraries a run is limited to. A provider without
    libraries has all of its items in every one."""
    return [state for state in states
            if not sections or not state.library or state.library in sections]


def _films(states: Sequence[State]) -> list:
    return [state for state in states if state.kind == "movie"]


def _episodes(states: Sequence[State]) -> list:
    return [state for state in states if state.kind == "episode"]


def _files(paths: Sequence[str]) -> set:
    """The names of every file in ``paths``."""
    return watchsync.file_names(_files_below(paths))


def _within(groups: Sequence[watchsync.Group], names: set) -> list:
    """The films that have a file among ``names``. A copy the target keeps
    elsewhere is left out where it has one among them."""
    found = []
    for group in groups:
        target = tuple(state for state in group.target
                       if watchsync.is_one_of(state, names))
        if target or any(watchsync.is_one_of(state, names)
                         for state in group.source):
            found.append(group._replace(target=target or group.target))
    return found


def plan(source: End, target: End, parts: frozenset, sections: tuple = (),
         names: set | None = None) -> Plan:
    """What the target lacks - of the films and episodes that have a file among
    ``names``, where it is given."""
    can = _limited(target.sync.can, parts)
    here, there = source.side, target.side
    # What the target itself forgot of a renamed file is told to it again.
    ours = _of(watchsync.standing_in(here.items, [
        *source.kept.moved, *target.kept.moved]), sections)
    theirs = _of(there.items, sections)
    groups = watchsync.groups(_films(ours), _films(theirs), source.sync.can.copies,
                              target.sync.can.copies, there.sent)
    episodes = watchsync.episodes(_episodes(ours), _episodes(theirs))
    if names is not None:
        groups = _within(groups, names)
        episodes = [pair for pair in episodes
                    if any(state and watchsync.is_one_of(state, names)
                           for state in pair)]
    found = watchsync.diff([*watchsync.pairs(groups), *episodes], can)
    wanted = watchsync.wishes(here.wanted, there.wanted, [
        *watchsync.seen(here.items), *watchsync.seen(there.items)], can,
        there.wanted_sent)
    unlisted: Sequence[State] = ()
    if can.listed_only:
        listed, unlisted = watchsync.listed(wanted, there.items)
        wanted = [wish for wish, _item in listed]
    return Plan(source, target, found.changes, wanted, unlisted,
                [state for state in here.wanted if state.kind == "show"]
                if can.watchlist == "films" else [],
                found.disagree, found.refused,
                found.absent if "watched" in parts else [], _ambiguous(groups))


def _ambiguous(groups: Sequence[watchsync.Group]) -> list:
    """The films that might be either of two, where knowing would have changed
    something: one the source watched or rated, or one of the target's that is
    not watched yet."""
    found = []
    for group in groups:
        if group.ambiguous and (
                any(state.watched or state.rating for state in group.source)
                or not all(state.watched for state in group.target)):
            film = (*group.source, *group.target)[0].film
            found.append((film, Found(None, group.ambiguous, group.how)))
    return found


# --- saying it ------------------------------------------------------------------

_KINDS = {"movie": "film(s)", "episode": "episode(s)", "show": "show(s)"}


def _counted(states: Iterable[State]) -> str:
    """How many there are of each kind; of nothing, that there are no films."""
    counts = collections.Counter(state.kind for state in states)
    return ", ".join("%d %s" % (counts[kind], said) for kind, said in _KINDS.items()
                     if counts[kind]) or "0 film(s)"


def _name(state: State) -> str:
    if state.kind != "episode":
        return str(state.film)
    if state.at:
        season, first, last = state.at
        return "%s S%02dE%02d%s" % (state.film, season, first,
                                    "-E%02d" % last if last > first else "")
    return "%s, %s" % (state.film, os.path.basename(state.files[0])
                       if state.files else "an episode without a number")


def _said(change: Change) -> str:
    parts = []
    if change.dates or change.last:
        parts.append("watched " + ", ".join(
            change.dates or (watchsync.local_day(change.last),)))
    elif change.watched:
        parts.append("watched")
    if change.times > 1:
        parts.append("played %d times" % change.times)
    if change.position:
        parts.append("begun, %s in" % datetime.timedelta(
            seconds=change.position // 1000))
    if change.rating:
        parts.append("rated %d/10" % change.rating)
    # A number of plays that is the first one the target has says no more.
    return ", ".join(parts) or "played once"


def _summed(changes: Sequence[Change]) -> str:
    """The changes to the episodes of one show in a line."""
    counts = [("watched", sum(change.watched for change in changes)),
              ("with a later or more plays", sum(
                  bool(change.last or change.dates or change.times)
                  and not change.watched for change in changes)),
              ("begun", sum(bool(change.position) for change in changes)),
              ("rated", sum(bool(change.rating) for change in changes))]
    return "%d episode(s): %s" % (len(changes), ", ".join(
        "%d %s" % (count, what) for what, count in counts if count))


def _listed(states: Sequence[State], said: Callable[[str], None]) -> None:
    """One line for each film, and one for all of a show's episodes."""
    shows = collections.Counter(str(state.film) for state in _episodes(states))
    for state in states:
        if state.kind != "episode":
            said("  %s" % (state.film,))
    for film, count in shows.items():
        said("  %s: %d episode(s)" % (film, count))


def _report_changes(one: Plan) -> None:
    shows: dict = {}
    for change in one.changes:
        item = change.target or change.source
        if item.kind == "episode":
            shows.setdefault((item.library, item.show, str(item.film)), []).append(change)
            continue
        runlog.result("  %s: %s" % (item.film, _said(change)))
        if str(item.film) != str(change.source.film):
            runlog.result("      on %s: %s" % (one.source.name, change.source.film))
    for (_library, _show, film), changes in shows.items():
        runlog.result("  %s: %s" % (film, _summed(changes)))
        for change in changes:
            runlog.detail("      %s: %s" % (_name(change.target or change.source),
                                            _said(change)))


def report(one: Plan, disagreements: bool = True) -> None:
    source, target = one.source.name, one.target.name
    runlog.result("%s -> %s: %s to bring up to date" % (
        source, target, _counted(change.source for change in one.changes)))
    _report_changes(one)
    if one.target.sync.can.watchlist == "none":
        runlog.log("%s keeps no watchlist" % target)
    else:
        runlog.result("%s -> %s: %s for the watchlist"
                      % (source, target, _counted(one.wanted)))
        for state in one.wanted:
            runlog.result("  %s" % (state.film,))
    if one.unwanted:
        runlog.log("%s on the watchlist left out: %s takes none"
                   % (_counted(one.unwanted), target))
    if one.unlisted:
        runlog.log("%s on the watchlist left out: not in the library of %s"
                   % (_counted(one.unlisted), target))
        _listed(one.unlisted, runlog.detail)
    if one.refused:
        runlog.log("%s left out: %s takes none" % (_counted(one.refused), target))
    if one.absent:
        runlog.log("%s watched on %s are not on %s"
                   % (_counted(one.absent), source, target))
        _listed(one.absent, runlog.detail)
    if one.ambiguous:
        runlog.warn("%d film(s) might each be either of two, and are left alone:"
                    % len(one.ambiguous))
        for film, found in one.ambiguous:
            runlog.warn("  %s - %s" % (film, "; ".join(map(str, found.ambiguous))))
    if disagreements and one.disagree:
        runlog.warn("%s are rated differently, and neither rating is changed:"
                    % _counted(here for here, _there in one.disagree))
        for here, there in one.disagree:
            runlog.warn("  %s: %s %d/10, %s %d/10" % (
                _name(here), source, here.rating, target, there.rating))


def _suggested(plans: Sequence[Plan], sections: tuple) -> None:
    """What a model makes of the films that titles alone did not settle. It is
    said, and changes nothing."""
    ends = plans[0].source, plans[0].target
    if ends[0].provider.titles_only == ends[1].provider.titles_only:
        return
    bare, other = ends if ends[0].provider.titles_only else ends[::-1]
    ailetterboxd.report_suggestions(ailetterboxd.suggest_for_sync(
        _of(_films(other.side.items), sections),
        [state.film for state in _films(bare.side.items)],
        [pair for one in plans for pair in one.ambiguous]), other.name)


def _came_of(target: End, outcome: Outcome) -> None:
    if outcome.done:
        runlog.result("%s: %d change(s) made" % (target.name, outcome.done))
    for state, reason in outcome.left:
        runlog.warn("%s: %s: left out: %s" % (target.name, _name(state), reason))
    for state, reason in outcome.failed:
        runlog.error("%s: %s: %s" % (target.name, _name(state), reason))
    if outcome.waiting:
        runlog.result("%s: %d change(s) wait for you:" % (target.name,
                                                          outcome.waiting))
    for path, what in outcome.files:
        runlog.result('  "%s": %s' % (path, what))


# --- the run --------------------------------------------------------------------

def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


def main(argv: list, program: str = "videoserver-sync",
         script_dir: str = "") -> int:
    declaration = spec(program)
    if not argv:
        sys.stdout.write(clioptions.no_args_text(declaration))
        return 1
    result, status = clioptions.read_command_line(declaration, argv)
    if result is None:
        return status
    values, given = result.values, result.given
    try:
        named = _ends(values["source"], values["target"])
        parts = keepparts.parse(values["parts"] or "", PARTS, "-O")
        _check_paths(result.positionals, [provider for provider, _which in named])
        if "r" in given:
            _check_renaming(named[1][0], result.positionals, "E" in given)
        elif {"E", "k"} & set(given):
            raise clioptions.UsageError("-%s needs -r." % ("E" if "E" in given else "k"))
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1
    if tooldeps.require_tools(program, ["curl"]):
        return 1
    try:
        script_dir = script_dir or commands.script_dir()
        outs = [values["out"] or commands.logs_file(
            script_dir, "%s-import-%s.csv" % (
                provider.name, datetime.date.today().isoformat()))
            for provider, _which in named]
        return _run(named, parts, _named_list(values["sections"]),
                    result.positionals, outs,
                    values["stateDir"] or os.path.join(script_dir, "data",
                                                       program),
                    both="b" in given, write="w" in given, whole="F" in given,
                    rename="r" in given, editions="E" in given,
                    readable="k" in given,
                    log_file=lambda name: commands.logs_file(script_dir, name))
    except (ProviderError, ValueError, OSError) as error:
        runlog.error(str(error))
        return 1


def _run(named: Sequence, parts: frozenset, sections: tuple,
         paths: Sequence[str], outs: Sequence[str], directory: str, both: bool,
         write: bool, whole: bool, rename: bool, editions: bool, readable: bool,
         log_file: Callable[[str], str]) -> int:
    opened = _opened(named, outs, directory)
    for _name, _provider, sync, _kept in opened if both else opened[1:]:
        if sync.read_only:
            raise ProviderError(sync.read_only)
    renaming = _planned(named[1][0], opened[1][2], paths, editions, readable) if rename \
        else Renaming()
    # A read of what changed does not say what is gone, and a renamed file's item
    # may be.
    whole = whole or rename or any(kept.moved for *_end, kept in opened)
    one, other = (_read(end, whole) for end in opened)
    held = {state.library for end in (one, other) for state in end.side.items}
    missing = [name for name in sections if name not in held]
    if missing:
        raise ProviderError("no library with anything in it is called %s"
                            % " or ".join('"%s"' % name for name in missing))
    files = _files_below(paths) if rename else []
    names = _files(paths) if paths else None
    if names is not None and not any(
            watchsync.is_one_of(state, names)
            for end in (one, other) for state in end.side.items):
        raise ProviderError("neither %s nor %s has a file in %s" % (
            one.name, other.name, ", ".join('"%s"' % path for path in paths)))
    one = _identified(one, other)
    other = _identified(other, one)

    if rename:
        _report_renames(renaming, other.name)
    failed = 0
    renamed: dict = {}
    if renaming.names and write:
        (one, other), renamed, unnamed = _rename((one, other), renaming, files, log_file)
        failed += len(unnamed)
        names = (names or set()) | set(renamed.values())
    plans = [plan(one, other, parts, sections, names)]
    if both:
        # From the same read: what one direction is about to change is not news
        # to the other.
        plans.append(plan(other, one, parts, sections, names))
    for count, each in enumerate(plans):
        report(each, disagreements=not count)
    if (paths or sections) and any(each.wanted for each in plans):
        runlog.log("A watchlist belongs to the account: it is not limited to the %s"
                   % ("paths" if paths else "libraries"))
    _suggested(plans, sections)

    for end in (one, other):
        _remember(end, changed=write)
    if not write:
        runlog.result("Nothing was changed. Add -w to write this.")
        return 0
    refused: list = []
    for each in plans:
        try:
            # The server is about to take a renamed file for a new one: what it
            # would be told of the old one, it is told in a later run.
            outcome = each.target.sync.write(
                [change for change in each.changes if change.target is None
                 or not watchsync.is_one_of(change.target, set(renamed))], each.wanted)
        finally:
            # Also for a run that is stopped half way: what a server dated to the
            # moment it was told is known only here.
            _remember(each.target, changed=True)
        _came_of(each.target, outcome)
        refused += [state for state, _why in outcome.failed]
    failed += len(refused)
    waiting = {id(state) for each in plans if each.target.provider.files
               for end in (one, other) for state in _awaited(end, each.target)}
    for end in (one, other):
        if end.kept.moved:
            _remember(_told(end, plans, refused, parts), changed=True)
    wanted = mediaserver.BOTH.name if readable else named[1][0].name
    if renamed and mediaserver.naming().name != wanted and readable:
        runlog.warn("Set mediaServerNaming to %s. Until then, tagging films writes "
                    "their names as before." % wanted)
    elif renamed and mediaserver.naming().name != wanted:
        runlog.warn("Set mediaServer to %s, and mediaServerNaming too where it is "
                    "set. Until then, tagging films or series writes their names as "
                    "before." % named[1][0].name)
    if waiting:
        runlog.result("%d renamed item(s) wait until the servers have scanned them. "
                      "Run this again then; nothing is renamed twice." % len(waiting))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(cli())
