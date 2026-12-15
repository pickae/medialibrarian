"""ytdlp's library copy: the downloads made into the phone's library (-i) while
the other feeds are still being fetched, and the pass over every staging folder
once they are all in.

A finished feed is handed over through a file in the run's scratch, because the
feeds are fetched in processes of their own. :class:`LibraryQueue`, in a process
of its own as well, takes each one up - its captions chosen, its sidecars
tidied, its names cleaned - and converts the episodes a few at a time. What it
did is left in the scratch too, for the summary to read back
(`medialib/cli/ytdlp_report.py`). With -A the episodes it converts are checked
for host-read ads, and so are the downloads of an eligible feed that is not
converted at all - those SponsorBlock answered for excepted.
"""

import os
import time
import typing

from medialib import commands
from medialib.lib import (
    aipodcastads,
    downloadcleanup,
    feedtranscripts,
    mobilenames,
    podcastfeeds,
    runlog,
    safety,
)
from medialib.lib.runlog import log

if typing.TYPE_CHECKING:
    from medialib.cli.ytdlp import Run


# The folder of the run's scratch the downloads hand their finished feeds to the
# library copy through, one file each, and the flag that says no more will come.
LIBRARY_QUEUE = "library"
DOWNLOADS_DONE = "downloadsDone"

# How many new episodes a batch of the library copy waits for. Each batch is
# one convert-audio, and with -A one transcription and one round of the model:
# its whisper starts once, with the probe that settles the GPU, and the model
# and whisper take turns on the card once a batch and not once an episode. A
# few is enough for that; more only leaves the card idle longer while the
# downloads wait on a provider.
LIBRARY_BATCH = 5

# How often, in seconds, the library copy looks for a finished feed.
LIBRARY_POLL = 2


class LibraryQueue:
    """The library copy, built while the downloads go on.

    The downloads wait on the network and on the pauses a provider asks for,
    and leave the processor all but idle; the conversion - and with -A the
    transcription and the model, which take far longer - is work that would
    otherwise begin only once the last feed is fetched. So each feed that
    brought episodes is taken up as soon as it is finished: its captions
    chosen, its sidecars tidied, its names cleaned, and then, a few episodes
    at a time, the folders of a staging kind converted with one convert-audio
    (-r for each). The pass over every staging folder at the end of the run
    then finds them done.

    One process, and one batch at a time: the batches share the card, and a
    second convert-audio would load a second whisper beside the first.
    """

    def __init__(self, state: "Run"):
        self.state = state
        self.ingest = state.ingest or {}
        self.queue = os.path.join(state.status_dir, LIBRARY_QUEUE)
        self.taken: set = set()
        self.waiting: dict = {}  # kind -> [(subdir, episode count)]
        self.batch = 0

    def run(self) -> None:
        while not safety.abort_requested():
            # Read before the folder is: a feed queued after it was set is
            # one the listing below still sees.
            downloads_over = os.path.exists(
                os.path.join(self.state.status_dir, DOWNLOADS_DONE))
            fresh = self._fresh()
            for name in fresh:
                self._take(name)
            for kind in list(self.waiting):
                if sum(count for _subdir, count in self.waiting[kind]) >= LIBRARY_BATCH:
                    self._convert(kind)
            if downloads_over and not fresh:
                for kind in list(self.waiting):
                    if safety.abort_requested():
                        return
                    self._convert(kind)
                return
            if not fresh:
                time.sleep(LIBRARY_POLL)

    def _fresh(self) -> list:
        try:
            names = os.listdir(self.queue)
        except OSError:
            return []
        fresh = sorted(name for name in names
                       if name.isdigit() and name not in self.taken)
        self.taken.update(fresh)
        return fresh

    def _take(self, name: str) -> None:
        """One finished feed made ready for its conversion."""
        try:
            with open(os.path.join(self.queue, name), encoding="utf-8") as handle:
                profile, subdir = handle.read().split("\n")[:2]
        except (OSError, ValueError):
            return
        state = self.state
        kind = (podcastfeeds.podcast_profile_ingest(profile) or "").partition(" ")[0]
        if kind not in self.ingest.get("staging", {}):
            return
        feed = "feed%d" % int(name)
        manifest = os.path.join(state.manifest_dir, feed)
        episodes = podcastfeeds.manifest_paths(manifest)
        # Measured now: the names are about to change under the manifest.
        podcastfeeds.record_manifest_bytes(manifest)
        answers = podcastfeeds.sponsorblock_answers(manifest)
        kept = {episode: episode for episode in episodes}
        spoken = state.transcripts_for(profile)
        for episode in episodes if spoken else ():
            choice = feedtranscripts.choose(episode, spoken)
            log("%s: transcript %s" % (os.path.basename(episode),
                                       choice.language if choice else "none on YouTube"))
        if state.options["cleanUp"]:
            files = sidecars = remuxed = 0
            for episode in episodes:
                kept[episode], removed, was_remuxed = downloadcleanup.clean_downloaded_file(
                    episode, keep_transcript=bool(spoken))
                files += 1
                sidecars += removed
                remuxed += 1 if was_remuxed else 0
            _write(os.path.join(state.status_dir, TIDIED + feed),
                   "%d %d %d\n" % (files, remuxed, sidecars))
        _track_answers(state.status_dir, {
            kept[episode]: answers[episode]
            for episode in episodes if episode in answers})
        self.waiting.setdefault(kind, []).append((subdir, len(episodes)))

    def _convert(self, kind: str) -> None:
        """The waiting feeds of one staging kind, named and converted."""
        feeds = self.waiting.pop(kind, [])
        subdirs = list(dict.fromkeys(subdir for subdir, _count in feeds))
        if not subdirs:
            return
        state, staging = self.state, self.ingest["staging"][kind]
        self.batch += 1
        started = time.monotonic()
        env = _quiet_child_environment()
        failures = []
        for subdir in subdirs:
            folder = os.path.join(staging, subdir)
            if os.path.isdir(folder) and commands.run_command(
                    "clean-folder-structure", [folder],
                    script_dir=state.script_dir, env=env).returncode != 0:
                failures.append(subdir + " names")
        present = [subdir for subdir in subdirs
                   if os.path.isdir(os.path.join(staging, subdir))]
        heading = "Library copy, batch %d: %d episode(s) of %s" % (
            self.batch, sum(count for _subdir, count in feeds), ", ".join(present))
        if env is None:
            log(heading)
        profile = _kind_profile(self.ingest, kind)
        answers = _library_answers(state.status_dir, staging, present,
                                   self.ingest["root"])
        check_ads = bool(present) and _may_need_check(profile, answers)
        out_dirs = [os.path.join(self.ingest["root"], subdir) for subdir in present]
        before_ads = _snapshot_files(out_dirs) if check_ads else {}
        only = [argument for subdir in present for argument in ("-O", subdir)]
        converted_ok = False
        if present and not safety.abort_requested():
            if commands.run_command(
                    "convert-audio",
                    self.ingest["args"][kind].split() + self.ingest.get("prompt", [])
                    + only + [staging, self.ingest["root"]],
                    script_dir=state.script_dir, env=env).returncode != 0:
                failures.append(kind + " audio (%s)" % ", ".join(present))
            else:
                converted_ok = True
        if env is not None and (failures or converted_ok):
            log("%s - %s in %d s" % (
                heading, "failed: " + ", ".join(failures) if failures
                else "converted", round(time.monotonic() - started)))
        if check_ads and converted_ok and not safety.abort_requested():
            _process_ad_reads_for_files(
                state, _new_or_changed(before_ads, out_dirs), profile, answers)
        if failures:
            _write(os.path.join(state.status_dir, LIBRARY_FAILED + str(self.batch)),
                   "".join(failure + "\n" for failure in failures))


# What the library copy leaves in the scratch for the summary: a feed it tidied
# (with its figures), and the steps of a batch that failed.
TIDIED = "tidied."
LIBRARY_FAILED = "libraryFailed."
AD_READS_METER = "podcastAds.meter"
AD_READS_DONE = "podcastAds.done"
# What SponsorBlock answered for the downloads the library copy took, each
# known by its file identity: the one thing that outlasts the renaming.
SPONSORBLOCK_TRACKED = "sponsorblock.tracked"


def _file_identity(path: str) -> str:
    try:
        found = os.stat(path)
    except OSError:
        return ""
    return "%d:%d" % (found.st_dev, found.st_ino)


def _track_answers(status_dir: str, answers: dict[str, bool]) -> None:
    """Keep each download's SponsorBlock answer, before its name is cleaned."""
    lines = ["%s %d\n" % (identity, answered) for identity, answered in
             ((_file_identity(path), answered) for path, answered in answers.items())
             if identity]
    if lines:
        with open(os.path.join(status_dir, SPONSORBLOCK_TRACKED), "a",
                  encoding="utf-8") as handle:
            handle.writelines(lines)


def _library_answers(status_dir: str, staging: str, subdirs,
                     root: str) -> dict[str, bool]:
    """The SponsorBlock answers of the downloads in ``subdirs`` of a staging
    folder, by the path, less its extension, their conversion gets under
    ``root``. Read once the names are cleaned."""
    try:
        with open(os.path.join(status_dir, SPONSORBLOCK_TRACKED),
                  encoding="utf-8") as handle:
            tracked = dict(line.split() for line in handle)
    except OSError:
        return {}
    answers: dict[str, bool] = {}
    for subdir in subdirs:
        for parent, _dirs, files in os.walk(os.path.join(staging, subdir)):
            for name in files:
                path = os.path.join(parent, name)
                answer = tracked.get(_file_identity(path))
                if answer is None:
                    continue
                stem, extension = os.path.splitext(os.path.relpath(path, staging))
                # convert-audio folds the extension in where two tracks share
                # a stem, and respells the path for a phone under -m.
                for made in (stem, "%s-%s" % (stem, extension[1:])):
                    for spelled in (made, mobilenames.mobile_path(made)):
                        answers[os.path.abspath(os.path.join(root, spelled))] = \
                            answer == "1"
    return answers


def _may_need_check(profile: str, answers: dict[str, bool]) -> bool:
    """Whether any episode of a profile can still have ads to be found."""
    return aipodcastads.enabled() and (
        aipodcastads.eligible_profile(profile) or False in answers.values())


def _kind_profile(ingest: dict, kind: str) -> str:
    """The podcast profile that feeds a staging ``kind`` (e.g. Speech -> rssAudio)."""
    mapped = ingest.get("profileForKind", {}).get(kind, "")
    if mapped:
        return mapped
    for profile in podcastfeeds.PODCAST_PROFILES:
        spec_line = podcastfeeds.podcast_profile_ingest(profile)
        if spec_line and spec_line.partition(" ")[0] == kind:
            return profile
    return ""


def _snapshot_files(roots) -> dict[str, int]:
    """Current ``{abspath: mtime_ns}`` for every file under ``roots``."""
    found: dict[str, int] = {}
    for root in roots:
        if not os.path.isdir(root):
            continue
        for parent, _dirs, files in os.walk(root):
            for name in files:
                path = os.path.abspath(os.path.join(parent, name))
                try:
                    found[path] = os.stat(path).st_mtime_ns
                except OSError:
                    pass
    return found


def _new_or_changed(before: dict[str, int], roots) -> list[str]:
    """Files under ``roots`` created or modified since ``before``."""
    after = _snapshot_files(roots)
    return sorted(path for path, mtime in after.items()
                  if before.get(path) != mtime)


def _ad_checked_set(status_dir: str) -> set[str]:
    if not status_dir:
        return set()
    try:
        with open(os.path.join(status_dir, AD_READS_DONE), encoding="utf-8") as handle:
            return {line.strip() for line in handle if line.strip()}
    except OSError:
        return set()


def _record_ad_checked(status_dir: str, path: str) -> None:
    if not status_dir:
        return
    try:
        with open(os.path.join(status_dir, AD_READS_DONE), "a", encoding="utf-8") as handle:
            handle.write(os.path.abspath(path) + "\n")
    except OSError:
        pass


def _process_ad_reads_for_files(state, files, profile: str,
                                answers: dict[str, bool] | None = None) -> None:
    """Run podcast ad-read detection on each eligible episode not yet checked.
    ``answers`` are the SponsorBlock answers, by path less its extension."""
    answers = answers or {}
    if not files or not _may_need_check(profile, answers):
        return
    meter_file = os.path.join(state.status_dir, AD_READS_METER) if state.status_dir else ""
    done = _ad_checked_set(state.status_dir)
    for path in files:
        if safety.abort_requested():
            return
        full = os.path.abspath(path)
        if full in done or not os.path.isfile(full):
            continue
        answered = answers.get(os.path.splitext(full)[0])
        if not aipodcastads.needs_check(profile, answered):
            runlog.detail("    %s: left to SponsorBlock, skipping ad-read pass"
                          % os.path.basename(full))
            continue
        # One episode's check that breaks is said and left for the next run,
        # and never stops the library copy that called it.
        try:
            aipodcastads.process_episode(
                full, profile, sponsorblock=answered, meter_file=meter_file,
                tmp_dir=state.status_dir)
        except Exception as error:
            log("WARNING: the ad-read check of %s failed and is left for the "
                "next run: %s" % (os.path.basename(full),
                                  str(error) or type(error).__name__))
            continue
        _record_ad_checked(state.status_dir, full)
        done.add(full)


def _process_non_ingested_ad_reads(state) -> None:
    """Check downloaded episodes of eligible non-ingested feeds (such as
    rssVideo, siteVideo, or rssAudio without -i) that carry a transcript, and
    of any feed whose SponsorBlock lookup failed."""
    if (not state.native_manifest_dir or not state.status_dir
            or not aipodcastads.enabled()):
        return
    for name in sorted(os.listdir(state.manifest_dir), key=os.fsencode):
        if safety.abort_requested():
            return
        if not name.startswith("feed") or not name[4:].isdigit():
            continue
        profile_file = os.path.join(state.status_dir, name[4:] + ".profile")
        try:
            with open(profile_file, encoding="utf-8") as handle:
                profile = handle.read().strip()
        except OSError:
            continue
        if profile in state.staging_for_profile:
            continue
        manifest = os.path.join(state.manifest_dir, name)
        answers = {os.path.splitext(os.path.abspath(path))[0]: answered
                   for path, answered
                   in podcastfeeds.sponsorblock_answers(manifest).items()}
        episodes = [path for path in podcastfeeds.manifest_paths(manifest)
                    if os.path.isfile(path)]
        _process_ad_reads_for_files(state, episodes, profile, answers)


def _quiet_child_environment() -> dict | None:
    """The environment a batch's two commands run in while the downloads go
    on: quiet, so their per-file and per-chunk lines stay out of the download
    progress, and the batch is said in one line once it is done. Their errors
    still print, and the info log keeps their lines at its own level.

    None - the run's own verbosity - under -v, which asks for every line, and
    under -q, which is quiet already.
    """
    if runlog.verbosity() != runlog.NORMAL:
        return None
    return dict(os.environ, **{runlog.VERBOSITY_VARIABLE: "quiet"})


def _write(path: str, text: str) -> None:
    try:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
    except OSError:
        pass


def _library_worker(state) -> None:
    """The library copy, in a process of its own beside the downloads."""
    safety.trap_worker_abort()
    LibraryQueue(state).run()


def _holds_a_file(directory: str) -> bool:
    return any(files for _parent, _dirs, files in os.walk(directory))


def _build_library(state, ingest):
    """The library copy, last and after the tidy-up: with -c the sidecars are
    gone by now, so the thumbnail that was embedded is not copied into the
    library beside the episode it is already inside.

    A staging FOLDER rather than the manifests, unlike the tidy-up: the two
    scripts this delegates to consider the names of a file's siblings and skip
    the outputs that are already up to date, and handing them only this run's
    new episodes would break both.
    """
    failures, ingested = [], 0
    for kind in ingest["kinds"] + ingest["carried"]:
        if safety.abort_requested():
            break
        staging = ingest["staging"][kind]
        # Nothing downloaded into it yet - the first run of a table whose every
        # feed was up to date, not a fault.
        if not os.path.isdir(staging) or not _holds_a_file(staging):
            continue
        ingested += 1
        log("Cleaning the names in " + staging)
        if commands.run_command("clean-folder-structure", [staging],
                                script_dir=state.script_dir).returncode != 0:
            failures.append(kind + " names")
        log("Converting %s into %s (%s)" % (staging, ingest["root"],
                                            ingest["args"][kind]))
        profile = _kind_profile(ingest, kind)
        answers = _library_answers(state.status_dir, staging, [""], ingest["root"])
        check_ads = _may_need_check(profile, answers)
        before_ads = _snapshot_files([ingest["root"]]) if check_ads else {}
        if commands.run_command(
                "convert-audio",
                ingest["args"][kind].split() + ingest.get("prompt", [])
                + [staging, ingest["root"]],
                script_dir=state.script_dir).returncode != 0:
            failures.append(kind + " audio")
        elif check_ads and not safety.abort_requested():
            _process_ad_reads_for_files(
                state, _new_or_changed(before_ads, [ingest["root"]]), profile,
                answers)
    if failures:
        log("The library copy did not finish: " + " ".join(failures))
    elif ingested > 0:
        log("Library copy up to date in %s; the downloads are kept in %s/Staging"
            % (ingest["root"], ingest["base"]))
    return failures
