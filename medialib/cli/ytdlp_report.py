"""ytdlp's own account of a run: what it is about to do, and, once the feeds
are in, what happened.

The opening lines name the yt-dlp, the ffmpeg, the folders and the tables the
run works with. The summary is read back from the run's scratch rather than
from variables, because a lane and a parallel table's feeds run in processes of
their own. It is also where the tidy-up (-c) and the last pass of the library
copy (-i) run: after the download figures, which are about what came off the
network, and before the failures, so that a run ends by saying what went wrong.
"""

import os
import sys
import time

from medialib.cli import ytdlp_library as librarycopy
from medialib.lib import (
    aipodcastads,
    downloadcleanup,
    ffmpegselect,
    modelmeter,
    podcastfeeds,
    runcontext,
    safety,
    workerpool,
)
from medialib.lib.formatting import fmt_bytes, fmt_hms
from medialib.lib.runlog import log


def _announce_ffmpeg(state) -> None:
    """Which ffmpeg the downloads mux through, and whether yt-dlp was told.

    The build is yt-dlp's as much as this script's and the two find one by
    different rules, so the summary says whether they were made to agree.
    """
    binary = ffmpegselect.selected_ffmpeg()
    if not binary:
        log("ffmpeg: none found - yt-dlp will look for its own")
        return
    version = ffmpegselect.ffmpeg_version(binary) or "version not reported"
    if state.ffmpeg_location:
        log("ffmpeg: %s (%s), handed to yt-dlp" % (binary, version))
    else:
        # No directory to name, so yt-dlp is left to the PATH search - which
        # this run has already pointed at the pair it chose.
        log("ffmpeg: %s (%s), reached by yt-dlp through PATH"
            % (binary, version))


def _announce(state, tables, feed_count, ingest, native_output) -> None:
    log("yt-dlp: %s (%s call style)" % (" ".join(state.ytdlp_command),
                                        state.platform))
    _announce_ffmpeg(state)
    log("Output: " + native_output)
    log("Archive: " + state.native_archive)
    if ingest:
        for kind in ingest["kinds"]:
            log("Staging %s: %s (convert-audio %s)"
                % (kind, ingest["staging"][kind], ingest["args"][kind]))
        for kind in ingest["carried"]:
            log("Also converting %s, left full by an earlier run: %s"
                % (kind, ingest["staging"][kind]))
        if ingest["kinds"] or ingest["carried"]:
            log("Library built in: " + ingest["root"])
        if state.options.get("aiChapters"):
            log("Chapters for the episodes with none; YouTube transcripts in "
                "%s, else en" % ",".join(state.spoken))
            if state.options.get("instructions"):
                log("Chapter instructions: " + state.options["instructions"])
            if aipodcastads.enabled():
                mode = ("cut out (%s=on)" % aipodcastads.CUT_VARIABLE
                        if aipodcastads.cut_enabled()
                        else "marked as skippable chapters")
                log("Ad reads SponsorBlock did not cover: " + mode)
        if ingest["notIngested"]:
            log("Not converted, downloaded straight to %s: %s"
                % (native_output, " ".join(ingest["notIngested"])))
    if runcontext.get("PODCAST_DATE_AFTER", None):
        log("Only uploads after " + runcontext.get("PODCAST_DATE_AFTER"))
    if runcontext.get("PODCAST_DATE_BEFORE", None):
        log("Only uploads before " + runcontext.get("PODCAST_DATE_BEFORE"))
    log("%d table(s), %d feed(s) in all" % (len(tables), feed_count))


def _report(state, ingest, started) -> int:
    """What happened, read back from the scratch rather than from variables: a
    lane and a parallel table's feeds are separate processes, and one file per
    counted thing is what makes the count the same whether the run forked."""
    options = state.options
    selected = state.counters.count("feedIndex")
    skipped_inactive = state.counters.count("skip.inactive")
    skipped_unmatched = state.counters.count("skip.unmatched")

    failed, blocked = 0, 0
    failed_feeds, blocked_providers, ingest_failures = [], [], []
    if not options["dryRun"]:
        for name in sorted(os.listdir(state.status_dir), key=os.fsencode):
            if name.endswith((".name", ".part")) or not name.isdigit():
                continue
            path = os.path.join(state.status_dir, name)
            try:
                with open(path) as handle:
                    status = handle.read().strip()
            except OSError:
                status = "1"
            if status == "0":
                continue
            if status == "blocked":
                blocked += 1
                continue
            failed += 1
            feed_name = "?"
            name_file = os.path.join(state.status_dir, name + ".name")
            if os.path.isfile(name_file):
                with open(name_file) as handle:
                    feed_name = handle.read().strip() or "?"
            failed_feeds.append(feed_name)
        for entry in sorted(os.listdir(state.status_dir), key=os.fsencode):
            if entry.startswith("blocked."):
                blocked_providers.append(entry[len("blocked."):])
            elif entry.startswith(librarycopy.LIBRARY_FAILED):
                with open(os.path.join(state.status_dir, entry),
                          encoding="utf-8") as handle:
                    ingest_failures += handle.read().splitlines()

    if options["dryRun"]:
        if ingest:
            # The two calls each staging folder would end up in as well: they
            # are the rest of what -i does, and a dry run that showed only the
            # downloads would answer half the question.
            for kind in ingest["kinds"] + ingest["carried"]:
                print(podcastfeeds.render_call(
                    ["clean-folder-structure", ingest["staging"][kind]],
                    state.platform))
                print(podcastfeeds.render_call(
                    ["convert-audio"]
                    + ingest["args"][kind].split() + ingest.get("prompt", [])
                    + [ingest["staging"][kind], ingest["root"]],
                    state.platform))
        log("Dry run: %d call(s) printed for %s, nothing was downloaded"
            % (selected, state.platform))
        _skips(skipped_inactive, skipped_unmatched, options["match"])
        return 0

    interrupted = safety.abort_requested()
    if interrupted:
        log("Interrupted: %d feed(s) started, %d failed, the rest was not "
            "begun" % (selected, failed))
    elif blocked_providers:
        log("Stopped: %d feed(s) started, %d failed, %d cut short by a provider"
            % (selected, failed, blocked))
    else:
        log("Done: %d feed(s) fetched, %d failed" % (selected, failed))

    # What the run actually produced, which the feed count cannot say: sixty
    # feeds all up to date and sixty with a new episode take the same line above
    # and a very different amount of time and disk.
    elapsed = int(time.time() - started)
    if state.native_manifest_dir:
        files, byte_count = podcastfeeds.podcast_download_stats(
            state.manifest_dir)
        rate = ""
        if elapsed > 0 and byte_count > 0:
            rate = " at %s/s" % fmt_bytes(byte_count // elapsed)
        if files:
            log("Downloaded %d file(s), %s, in %s%s"
                % (files, fmt_bytes(byte_count), fmt_hms(elapsed), rate))
        else:
            # Every feed up to date - the ordinary night - rather than a
            # "0 file(s), 0 B" that reads like something went wrong.
            log("Nothing new downloaded, ran for " + fmt_hms(elapsed))
    else:
        log("Ran for " + fmt_hms(elapsed))

    if options["cleanUp"]:
        _tidy_up(state)

    if ingest and not interrupted:
        # The pass over every staging folder tries again what a batch during
        # the downloads failed at, so its answer is the one that stands.
        ingest_failures = librarycopy._build_library(state, ingest)
    elif ingest and (ingest["kinds"] or ingest["carried"]):
        # An interrupted run is a run the user stopped. Starting an hour of
        # encoding at that moment is the opposite of what was asked.
        log("Interrupted before the library copy was finished - the downloads "
            "are in %s/Staging, -i again ingests them" % ingest["base"])

    if not interrupted:
        librarycopy._process_non_ingested_ad_reads(state)

    if state.status_dir:
        ad_spans, ad_tally = modelmeter.gathered(
            os.path.join(state.status_dir, librarycopy.AD_READS_METER))
        if ad_tally.requests:
            log(modelmeter.rate_line(aipodcastads.PURPOSE, ad_spans.seconds,
                                     ad_tally))

    _skips(skipped_inactive, skipped_unmatched, options["match"])

    # Said again, last, because the first time was an hour of output ago and a
    # run that stopped early has to end by saying why.
    if blocked_providers:
        sys.stderr.write("\n")
        for provider in blocked_providers:
            podcastfeeds.podcast_bot_block_warning(provider)

    if failed:
        sys.stderr.write("\n%d feed(s) failed:\n" % failed)
        for name in failed_feeds:
            sys.stderr.write("  %s\n" % name)
        return 1
    if ingest_failures:
        sys.stderr.write("\n%d step(s) of the library copy (-i) failed:\n"
                         % len(ingest_failures))
        for name in ingest_failures:
            sys.stderr.write("  %s\n" % name)
        return 1
    if interrupted:
        return safety.INTERRUPTED_EXIT_STATUS
    # A run cut short by a provider did not do what it was asked to do, so it
    # does not get to report success - a nightly cron that only looks at the
    # status would otherwise never learn that half the library stopped arriving.
    return workerpool.exit_status(1 if blocked_providers else 0)


def _skips(inactive: int, unmatched: int, match: str) -> None:
    if inactive > 0:
        log("Skipped %d inactive feed(s) (-a includes them)" % inactive)
    if unmatched > 0:
        log('Skipped %d feed(s) not matching "%s"' % (unmatched, match))


def _tidy_up(state) -> None:
    """Driven by the MANIFESTS, so it touches the episodes this run produced
    and nothing else in a library of forty thousand files. Deliberately after
    the figures above: those are about what came off the network, and this is
    about to remux some of it and delete files alongside."""
    files = sidecars = remuxed = 0
    if state.native_manifest_dir:
        for name in sorted(os.listdir(state.manifest_dir), key=os.fsencode):
            manifest = os.path.join(state.manifest_dir, name)
            # A hidden file is what is kept beside a manifest, not one.
            if name.startswith(".") or not os.path.isfile(manifest):
                continue
            # A feed the library copy tidied during the run, before it
            # renamed its episodes: counted, and not looked for again.
            tidied = os.path.join(state.status_dir, librarycopy.TIDIED + name)
            if os.path.isfile(tidied):
                with open(tidied, encoding="utf-8") as handle:
                    figures = [int(figure) for figure in handle.read().split()]
                files += figures[0]
                remuxed += figures[1]
                sidecars += figures[2]
                continue
            with open(manifest, encoding="utf-8",
                      errors="surrogateescape") as handle:
                for episode in handle:
                    episode = episode.rstrip("\n").rstrip("\r")
                    if not episode:
                        continue
                    # (where it ended up, sidecars removed, WAS it remuxed) -
                    # the third is a flag, so the run's total counts the files
                    # that were remuxed rather than summing a count.
                    _where, these_sidecars, was_remuxed = \
                        downloadcleanup.clean_downloaded_file(episode)
                    files += 1
                    sidecars += these_sidecars
                    remuxed += 1 if was_remuxed else 0
    else:
        log("The tidy-up has no manifest to work from, so only the leftovers "
            "of interrupted")
        log("downloads and the empty folders are cleaned up.")

    swept = downloadcleanup.sweep_partial_downloads(state.options["outputPath"])
    pruned = downloadcleanup.prune_empty_folders(state.options["outputPath"])
    log(tidy_summary(files, remuxed, sidecars, swept, pruned))


def tidy_summary(files: int, remuxed: int, sidecars: int, swept: int,
                 pruned: int) -> str:
    """What the tidy-up did, in the figures that are not nought.

    An audio run never remuxes anything and most nights leave no interrupted
    download behind, so a sentence carrying every figure would mostly be a row
    of zeroes about work there was no call for.
    """
    done = []
    if remuxed:
        done.append("%d remuxed into Matroska" % remuxed)
    if sidecars:
        done.append("%d sidecar(s) removed" % sidecars)
    if swept:
        done.append("%d interrupted download(s) swept" % swept)
    if pruned:
        done.append("%d empty folder(s) removed" % pruned)
    line = "Tidied %d episode(s)" % files
    return line + (": " + ", ".join(done) if done else ", nothing to remove")
