"""ingest-movies's commentary naming: a film whose commentary tracks are only
numbered has them named after who is speaking in each - on its own under
-O names, and in a full ingest once its research has asked the disc database.

Each film's names are planned first and made after. The plan comes from the
disc database's listing (dvdcompare.net, a model picking the page where the
search is ambiguous), matched against the film's commentary tracks with their
transcripts' help; where the listing cannot settle it, from the speakers'
introductions in each commentary's opening, read by a model. Carrying a plan
out is one mkvpropedit call and the transcripts' sidecars renamed to match, so
a dry run is the plan written to the folder's list. That list's name, and the
queue that renames one film while the next is looked up, are
:mod:`medialib.cli.ingest_movies_phases`'.

Finding which tracks are commentaries, and transcribing them, stay in
:mod:`medialib.cli.ingest_movies_run`: they walk the films the run walks, and
the -O commentary sweep around them builds the run's state.
"""

import dataclasses
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping

from medialib import commands
from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_layout as layoutphase
from medialib.cli import ingest_movies_phases as phasemodes
from medialib.cli import ingest_movies_tracks as trackmodel
from medialib.cli.ingest_movies import log
from medialib.lib import (
    aicommentarynames,
    ailistproposals,
    commentarydetection,
    commentarynames,
    commentarytranscription,
    dvdcompare,
    filmrecord,
    llmroster,
    phaselog,
    plexnames,
    runlog,
    safety,
    subtitletracks,
    tmdbidentify,
)


def _film_id_tag(movie: str) -> str:
    """The ``{tmdb-...}`` or ``{imdb-...}`` tag on ``movie`` or its folder,
    or "" when neither carries one."""
    for candidate in (os.path.basename(os.path.dirname(movie)),
                      os.path.splitext(os.path.basename(movie))[0]):
        _base, tag = plexnames.untagged_base(candidate)
        if tag:
            return tag
    return ""


def _make_dvdcompare_site(script_dir: str, log_fn,
                          usage: aicommentarynames.Usage | None,
                          film_tags: dict[tuple[str, str], str]) -> dvdcompare.Site:
    """A dvdcompare.net site whose ambiguous disc-page picks fall back to the
    commentary-names model when it is enabled and configured."""
    def choose_page(fitting, title: str, year: str, kind: str) -> tuple[str, str]:
        if not aicommentarynames.enabled():
            return "", ""
        models, _why = llmroster.optional(llmroster.COMMENTARY_NAMES)
        if not models:
            return "", ""
        tag = film_tags.get((title, year), "")
        info = tmdbidentify.film_info(title, year, tag)
        return aicommentarynames.pick_page(
            fitting, title, year, kind,
            tmdb_id=info.tmdb, imdb_id=info.imdb, aliases=info.aliases,
            models=models, usage=usage, log=log_fn)

    return dvdcompare.Site(dvdcompare.directory(script_dir), log_fn,
                           choose_page=choose_page)


def _commentary_names(roots: list, names: list, write: bool, lookup,
                      fragments_file: str, script_dir: str,
                      queued: bool = False, *,
                      site: dvdcompare.Site | None = None,
                      usage: aicommentarynames.Usage | None = None,
                      film_tags: dict[tuple[str, str], str] | None = None,
                      whisper: Mapping | None = None,
                      whisper_provider=None) -> int:
    """The commentary naming phase on its own: a film whose commentary tracks
    are only numbered has them named after who is speaking in each, read from
    the disc database - and nothing else is done.

    A DRY RUN unless asked otherwise, like -t: a name put on the wrong track is
    what this phase must never do, and the dry run is where its refusals are
    read. Every folder given leaves a list of what was named and what was left
    alone, and why. ``lookup`` is the database, asked ``(title, year, kind
    of disc)`` and answering with the film's releases or None. ``queued``
    renames each film while the database is asked about the next.
    """
    proposal_reasons: list[ailistproposals.Reason] = []
    for root, name in zip(roots, names, strict=True):
        with phaselog.Phase(
                'naming numbered commentary tracks in "%s"' % root
                + ("" if write else " - DRY RUN, nothing will be renamed"),
                log=log):
            _commentary_names_in(root, name, write, lookup, fragments_file,
                                 script_dir, queued,
                                 proposal_reasons=proposal_reasons,
                                 site=site, usage=usage,
                                 film_tags=film_tags, whisper=whisper,
                                 whisper_provider=whisper_provider)
        safety.exit_if_aborted()
    if proposal_reasons:
        ailistproposals.propose(proposal_reasons, script_dir,
                                log=phasemodes._preview_log(write))
    if usage is not None and usage.requests:
        _report_commentary_names_usage(usage)
    if not write:
        log("Dry run: nothing was renamed. Pass -w to carry these out.")
    return 0


def _commentary_names_in(root: str, name: str, write: bool, lookup,
                         fragments_file: str, script_dir: str,
                         queued: bool = False,
                         proposal_reasons: list | None = None, *,
                         site: dvdcompare.Site | None = None,
                         usage: aicommentarynames.Usage | None = None,
                         film_tags: dict[tuple[str, str], str] | None = None,
                         whisper: Mapping | None = None,
                         whisper_provider=None, films=None,
                         names_list: str = "", by_show: bool = False) -> None:
    """One folder's commentary tracks named, or what would be, and its list
    written. ``films`` and ``names_list`` are another command's files - as
    ``(file, the title and year it is named for)`` - and list
    (ingest-series': its episodes, named for their show). Under ``by_show``,
    the files named for one title and year are named from their speakers'
    introductions together, in batches across them, once the last is read.

    Queued, the naming is a queue of prepared items: working out each film's
    names - the database asked at its polite pace - is the producer, and each
    film whose names are settled is renamed by a worker while the producer
    goes on to the next. The database is what the run waits for, and it is
    never kept waiting for a rename. Unqueued, each film is renamed as it is
    settled: the full ingest's way, whose research asked the database long
    before.
    """
    log = phasemodes._preview_log(write)
    named: list = []
    refused: list = []
    refusal_contexts: dict[str, list[str]] = {}
    planned: list = []

    def outcome(relative: str, plan, why: str, context: list[str],
                later: bool = False):
        if plan is None:
            if why:
                log("  %sleft alone: %s"
                    % (relative + " " if later else "", why))
                if why not in _QUIET_REFUSALS:
                    refused.append((relative, why))
                    if context:
                        refusal_contexts[relative] = context
            return
        yield relative, plan

    # Under by_show, the episodes of one show left to be named from their
    # speakers' introductions wait for the show's last, and are asked about
    # together (aicommentarynames.names_from_intros).
    waiting: list[tuple[str, _IntroAsk, list[str]]] = []

    def asked():
        intros = [intro for _relative, ask, _context in waiting
                  for intro in ask.intros]
        answers = aicommentarynames.names_from_intros(
            intros, title=waiting[0][1].title, year=waiting[0][1].year,
            usage=usage, log=log)
        start = 0
        for relative, ask, context in waiting:
            part = answers[start:start + len(ask.intros)]
            start += len(ask.intros)
            plan, why = ask.finish(part)
            yield from outcome(relative, plan, why, context, later=True)
        waiting.clear()

    def plans():
        found = list(films(root) if films is not None
                     else _commentary_films(root))
        for index, (movie, base) in enumerate(found, start=1):
            log(runlog.film_header(index, len(found), root, movie))
            context: list[str] = []
            plan, why = _plan_commentary_names(
                movie, base, lookup, fragments_file,
                context_out=context if proposal_reasons is not None else None,
                site=site, usage=usage, film_tags=film_tags,
                whisper=whisper, whisper_provider=whisper_provider,
                defer=by_show)
            relative = "./" + os.path.relpath(movie, root)
            if isinstance(plan, _IntroAsk):
                if waiting and (waiting[0][1].title, waiting[0][1].year) != (
                        plan.title, plan.year):
                    yield from asked()
                log("  its commentary openings wait to be asked about with "
                    "the rest of the show's")
                waiting.append((relative, plan, context))
                continue
            yield from outcome(relative, plan, why, context)
        if waiting:
            yield from asked()

    if not write:
        named = [(relative, plan["lines"]) for relative, plan in plans()]
    elif not queued:
        for relative, plan in plans():
            failure = _carry_out_commentary_names(plan)
            if failure:
                refused.append((relative, failure))
            else:
                named.append((relative, plan["lines"]))
    else:
        def prepared():
            for relative, plan in plans():
                planned.append((relative, plan))
                yield plan["movie"], plan

        failures = phasemodes._apply_as_prepared(prepared(),
                                                 _carry_out_commentary_names)
        for (relative, plan), failure in zip(planned, failures, strict=True):
            if failure is None:
                refused.append((relative, "the rename was never carried out"))
            elif failure:
                refused.append((relative, failure))
            else:
                named.append((relative, plan["lines"]))
    _write_commentary_names_list(
        commands.logs_file(script_dir, (names_list
                                        or phasemodes.COMMENTARY_NAMES_LIST)
                           % name),
        root, named, refused, write)
    if proposal_reasons is not None and refused:
        proposal_reasons.extend(ailistproposals.reasons_from_commentary(
            refused, refusal_contexts))


def _commentary_films(root: str):
    """Every film under ``root`` whose commentaries could be named, as
    ``(movie, the folder's name without its id)``: the one film of each folder
    that is not bonus material."""
    for directory in [root] + rules._folders_below(root):
        if rules.is_bonus_folder(directory):
            continue
        base, _tag = plexnames.untagged_base(os.path.basename(
            directory.rstrip("/")))
        entries = [entry for entry in rules._names_in(directory)
                   if os.path.isfile(os.path.join(directory, entry))]
        for film in plexnames.one_film_in(base, entries):
            yield os.path.join(directory, film), base


# The reasons a film is left alone that are not worth a line in the list: it
# has nothing to name, or somebody already named it. They are still said under
# the film's header as the walk passes it.
_QUIET_REFUSALS = ("no commentary track", "a commentary track already has a name")


def _commentary_film(movie: str, base: str) -> tuple:
    """What naming a film's commentaries starts from, the database not yet
    asked: ((tracks, its commentaries, those as the naming reads them, title,
    year, kind of disc), "") - or (None, why not)."""
    tracks = rules._identify(movie)
    commentaries = [track for track in tracks
                    if track.is_audio and track.is_commentary]
    file_tracks = [commentarynames.FileCommentary(track.id, track.name)
                   for track in commentaries]
    ordered, why = commentarynames.order_file_commentaries(file_tracks)
    if not ordered:
        return None, why

    year = plexnames.year_of(base)
    title = plexnames.untitled_base(base, year).strip()
    video = next((track for track in tracks if track.is_video), None)
    width, _x, height = (video.dimensions if video else "").partition("x")
    kind = commentarynames.disc_format(width, height)
    return (tracks, commentaries, file_tracks, title, year, kind), ""


def _commentary_questions(root: str, lookup,
                          film_tags: dict[tuple[str, str], str] | None = None) -> None:
    """Every film under ``root`` with commentaries to name asked about, and
    nothing else done: the full ingest's research, on a thread of its own."""
    for movie, base in _commentary_films(root):
        if safety.abort_requested():
            return
        film, _why = _commentary_film(movie, base)
        if film is not None and film[5]:
            if film_tags is not None:
                tag = _film_id_tag(movie)
                if tag:
                    film_tags[(film[3], film[4])] = tag
            lookup(*film[3:])


def _srt_opening_excerpt(srt: str, limit: int = 200) -> str:
    """Spoken opening lines of an SRT transcript, stripped of cue numbers and
    timestamps, for list-proposal context."""
    words: list[str] = []
    for raw in (srt or "").splitlines():
        line = raw.strip()
        if not line or line.isdigit() or "-->" in line:
            continue
        words.append(line)
        if sum(len(part) + 1 for part in words) >= limit:
            break
    text = " ".join(words)
    return text[:limit]


def _commentary_refusal_context(releases, kind: str,
                                transcripts: dict) -> list[str]:
    """Brief listed commentary descriptions and transcript openings explaining
    why commentary naming refused a film."""
    notes: list[str] = []
    if releases:
        seen_descriptions: set[str] = set()
        for release in releases:
            for disc in getattr(release, "discs", ()):
                if kind and getattr(disc, "format", "") != kind:
                    continue
                for description in getattr(disc, "commentaries", ()):
                    if description and description not in seen_descriptions:
                        seen_descriptions.add(description)
                        notes.append("listed: %s" % description)
                        if len(notes) >= 3:
                            break
                if len(notes) >= 3:
                    break
            if len(notes) >= 3:
                break
    for track_id, srt in list(transcripts.items())[:3]:
        excerpt = _srt_opening_excerpt(srt)
        if excerpt:
            notes.append("transcript (%s): %s" % (track_id, excerpt))
    return notes


def _plan_commentary_names(movie: str, base: str, lookup,
                           fragments_file: str,
                           context_out: list[str] | None = None, *,
                           site: dvdcompare.Site | None = None,
                           usage: aicommentarynames.Usage | None = None,
                           film_tags: dict[tuple[str, str], str] | None = None,
                           fallback=None,
                           intro_namer=None,
                           transcribe_opening=None,
                           extract_subtitle=None,
                           whisper: Mapping | None = None,
                           whisper_provider=None,
                           defer: bool = False) -> tuple:
    """How one film's commentary tracks are to be named, said and not yet
    done: (the plan, "") - the renames as lines, and what carries them out -
    or (None, why not). Under ``defer``, a film left to be named from its
    speakers' introductions is not asked about yet: its :class:`_IntroAsk`
    stands in the plan's place."""
    tracks = rules._identify(movie)
    commentaries = [track for track in tracks
                    if track.is_audio and track.is_commentary]
    file_tracks = [commentarynames.FileCommentary(track.id, track.name)
                   for track in commentaries]
    ordered, order_why = commentarynames.order_file_commentaries(file_tracks)

    year = plexnames.year_of(base)
    title = plexnames.untitled_base(base, year).strip()
    video = next((track for track in tracks if track.is_video), None)
    width, _x, height = (video.dimensions if video else "").partition("x")
    kind = commentarynames.disc_format(width, height)

    stem = os.path.splitext(movie)[0]
    directory = os.path.dirname(movie) or "."
    entries = rules._names_in(directory)
    movie_stem = os.path.basename(stem)

    if not ordered:
        groups = commentarynames.generic_groups(tracks, entries, movie_stem)
        if not groups or (intro_namer is None
                          and not aicommentarynames.available()):
            return None, order_why
        return _plan_commentary_names_from_intro(
            movie, tracks, groups, movie_stem, fragments_file,
            title=title, year=year, fallback_reason=order_why,
            usage=usage, intro_namer=intro_namer,
            transcribe_opening=transcribe_opening,
            extract_subtitle=extract_subtitle,
            whisper=whisper, whisper_provider=whisper_provider, defer=defer)

    if film_tags is not None:
        tag = _film_id_tag(movie)
        if tag:
            film_tags[(title, year)] = tag
    releases = lookup(title, year, kind) if kind else None
    site_notes = (site.page_notes(title, year, kind)
                  if site is not None and kind else ())

    if fallback is None:
        def _fallback(ordered, candidates, texts, film_title):
            return aicommentarynames.match_tracks(
                ordered, candidates, texts, film_title,
                year=year, disc_kind=kind, usage=usage, log=log)
        fallback = _fallback

    transcripts = _commentary_transcripts(stem, file_tracks)
    decision = commentarynames.decide(
        file_tracks, releases, kind, transcripts, title,
        fallback=fallback)
    notes = tuple(note for note in (*site_notes, decision.model_note) if note)
    if decision.names:
        return _commentary_rename_plan(movie, tracks, commentaries,
                                       list(decision.names), fragments_file,
                                       decision.source, model_notes=notes)

    reason = decision.reason
    if notes:
        reason = "%s; %s" % (reason, "; ".join(notes))
    groups = commentarynames.generic_groups(tracks, entries, movie_stem)
    if groups and (intro_namer is not None or aicommentarynames.available()):
        def settled(intro_plan, intro_why) -> tuple:
            if intro_plan is not None:
                return intro_plan, ""
            if context_out is not None and intro_why not in _QUIET_REFUSALS:
                context_out.extend(_commentary_refusal_context(
                    releases, kind, transcripts))
            return None, intro_why

        intro_plan, intro_why = _plan_commentary_names_from_intro(
            movie, tracks, groups, movie_stem, fragments_file,
            title=title, year=year, fallback_reason=reason,
            prior_notes=notes, usage=usage, intro_namer=intro_namer,
            transcribe_opening=transcribe_opening,
            extract_subtitle=extract_subtitle,
            whisper=whisper, whisper_provider=whisper_provider, defer=defer)
        if isinstance(intro_plan, _IntroAsk):
            finish = intro_plan.finish
            intro_plan.finish = lambda answers: settled(*finish(answers))
            return intro_plan, ""
        return settled(intro_plan, intro_why)
    if context_out is not None and decision.reason not in _QUIET_REFUSALS:
        context_out.extend(_commentary_refusal_context(
            releases, kind, transcripts))
    return None, reason


def _sidecar_text_rank(filename: str) -> tuple[int, str]:
    """Sort key preferring English text sidecar subtitles over other languages
    so equivalent translations are analysed once from the clearest source."""
    lowered = filename.lower()
    if ".en." in lowered or ".eng." in lowered or "(en)" in lowered:
        return (0, filename)
    return (1, filename)


def _embedded_subtitle_rank(track) -> tuple[int, str]:
    """Sort key preferring English embedded text subtitle tracks."""
    lang = (getattr(track, "language", "") or "").lower()
    name = (getattr(track, "name", "") or "").lower()
    if lang in ("en", "eng") or "(en)" in name or "english" in name:
        return (0, str(track.id))
    return (1, str(track.id))


def _extract_embedded_subtitle(movie: str, track_id: str) -> str:
    """Extract one embedded text subtitle track from ``movie`` and return its
    text, or ``""`` when extraction fails."""
    scratch = tempfile.mkdtemp(prefix="ingest-movies-subintro-")
    try:
        target = os.path.join(scratch, "track.sub")
        failure = rules._run_capture(
            ["mkvextract", movie, "tracks", "%s:%s" % (track_id, target)])
        if failure or not os.path.isfile(target):
            return ""
        with open(target, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _plan_commentary_names_from_intro(
        movie: str, tracks: list,
        groups: list[commentarynames.CommentaryGroup],
        movie_stem: str, fragments_file: str, *,
        title: str, year: str, fallback_reason: str,
        prior_notes: tuple[str, ...] = (),
        usage: aicommentarynames.Usage | None = None,
        intro_namer=None, transcribe_opening=None, extract_subtitle=None,
        whisper: Mapping | None = None, whisper_provider=None,
        defer: bool = False) -> tuple:
    """Name generically labelled commentary groups (``Commentary`` /
    ``Commentary N``) from speaker introductions in their first 5 minutes.

    Each :class:`commentarynames.CommentaryGroup` bundles equivalent audio,
    embedded subtitle (all languages) and sidecar subtitle (all languages)
    surfaces so the opening 5 minutes are obtained and analysed **once** per
    group and the resolved name is applied to every surface in the group.

    The film's groups are asked about together
    (:func:`aicommentarynames.names_from_intros`), or, given ``intro_namer``,
    one at a time through it. Under ``defer``, they are not asked yet: an
    :class:`_IntroAsk` is returned in the plan's place.
    """
    directory = os.path.dirname(movie) or "."
    by_id = {track.id: track for track in tracks}
    types = [track.type for track in tracks]
    position_by_id = {track.id: pos for pos, track in enumerate(tracks, start=1)}
    extract = extract_subtitle or _extract_embedded_subtitle

    openings: dict[str, str] = {}
    need_audio: list[tuple[commentarynames.CommentaryGroup,
                           commentarydetection.AudioTrack]] = []

    for group in groups:
        opening = ""
        text_sidecars = [
            name for name in group.sidecars
            if name.rsplit(".", 1)[-1].lower()
            in commentarynames.TEXT_SUBTITLE_EXTENSIONS
        ]
        for filename in sorted(text_sidecars, key=_sidecar_text_rank):
            try:
                with open(os.path.join(directory, filename),
                          encoding="utf-8", errors="replace") as handle:
                    raw = handle.read()
            except OSError:
                continue
            opening = commentarynames.opening_subtitle_text(
                raw, limit=commentarynames.INTRO_SAMPLE_SECONDS)
            if opening:
                break

        if not opening and group.subtitle_ids:
            text_subs = [
                by_id[tid] for tid in group.subtitle_ids
                if tid in by_id
                and subtitletracks.subtitle_form(by_id[tid].codec) == "text"
            ]
            for sub in sorted(text_subs, key=_embedded_subtitle_rank):
                raw = extract(movie, sub.id)
                opening = commentarynames.opening_subtitle_text(
                    raw, limit=commentarynames.INTRO_SAMPLE_SECONDS)
                if opening:
                    break

        if opening:
            openings[group.key] = opening
        elif group.audio_ids:
            audio_id = group.audio_ids[0]
            track = by_id.get(audio_id)
            if track is not None:
                need_audio.append((
                    group,
                    commentarydetection.AudioTrack(
                        track.id,
                        trackmodel.audio_stream_index(position_by_id[track.id],
                                                      types),
                        track.channels,
                        "" if track.name == "null" else track.name,
                        track.is_commentary,
                        track.visual_impaired == "true"),
                ))

    if need_audio:
        audio_tracks = [audio for _group, audio in need_audio]
        measures: dict[str, commentarydetection.Measure] = {}
        probe_why = ""
        if transcribe_opening is not None:
            measures, probe_why = transcribe_opening(movie, audio_tracks)
        else:
            settled = whisper or (whisper_provider() if whisper_provider else None)
            if settled:
                measures, probe_why = commentarydetection.probe_opening(
                    movie, audio_tracks, settled,
                    seconds=commentarynames.INTRO_SAMPLE_SECONDS)
        if probe_why:
            log("  WARNING: could not transcribe commentary opening: "
                + probe_why)
        for group, audio in need_audio:
            heard = measures.get(audio.id)
            if heard and heard.text.strip():
                openings[group.key] = commentarynames.opening_subtitle_text(
                    heard.text, limit=commentarynames.INTRO_SAMPLE_SECONDS)

    asked = [(group, openings[group.key]) for group in groups
             if openings.get(group.key)]

    def finish(answers: list[tuple[str, str]]) -> tuple:
        resolved: list[tuple[commentarynames.CommentaryGroup, str]] = []
        notes = list(prior_notes)
        for (group, _opening), (new_name, note) in zip(asked, answers,
                                                        strict=True):
            if note:
                notes.append(note)
            if new_name:
                resolved.append((group, new_name))

        if not resolved:
            new_notes = notes[len(prior_notes):]
            reason = fallback_reason
            if new_notes:
                reason = "%s; %s" % (reason, "; ".join(new_notes))
            return None, reason

        return _commentary_group_rename_plan(
            movie, tracks, resolved, movie_stem, fragments_file,
            source="opening introduction", model_notes=tuple(notes))

    if intro_namer is not None:
        return finish([intro_namer(opening, title=title, year=year,
                                   track_name=group.label)
                       for group, opening in asked])
    intros = [aicommentarynames.Intro(
        opening, group.label, movie_stem if defer else "")
        for group, opening in asked]
    if defer and intros:
        return _IntroAsk(title, year, intros, finish), ""
    return finish(aicommentarynames.names_from_intros(
        intros, title=title, year=year, usage=usage, log=log))


@dataclasses.dataclass
class _IntroAsk:
    """A film's generically named commentary groups whose openings are read
    and whose names are not yet asked for: asked about together with the
    other episodes of its show (``title`` and ``year``), then ``finish``
    turns each intro's ``(name, note)`` into ``(the plan, "")`` or
    ``(None, why not)``, as :func:`_plan_commentary_names` answers."""

    title: str
    year: str
    intros: list[aicommentarynames.Intro]
    finish: Callable[[list[tuple[str, str]]], tuple]


def _commentary_group_rename_plan(
        movie: str, tracks: list,
        resolved: list[tuple[commentarynames.CommentaryGroup, str]],
        movie_stem: str, fragments_file: str, *, source: str,
        say: bool = True,
        model_notes: tuple[str, ...] = ()) -> tuple:
    """Build a rename plan that applies each resolved group name across all
    audio tracks, embedded commentary subtitles (preserving language markers)
    and sidecar files in the group."""
    by_id = {track.id: track for track in tracks}
    audio_new: dict[str, str] = {}
    subtitle_new: dict[str, str] = {}
    sidecars: list[tuple[str, str]] = []
    seen_sidecars: set[str] = set()

    def clean(name: str) -> str:
        return layoutphase.rename(
            name.replace("/", "").replace("&", "and"), fragments_file)

    for group, new_name in resolved:
        old_audio_names: dict[str, str] = {}
        for aid in group.audio_ids:
            if aid in by_id:
                audio_new[aid] = new_name
                old_audio_names[aid] = by_id[aid].name
        for sid in group.subtitle_ids:
            track = by_id.get(sid)
            if track is None:
                continue
            marker = commentarynames._LANGUAGE_MARKER.search(track.name)
            renamed = new_name + (marker.group(0) if marker else "")
            if renamed != track.name:
                subtitle_new[sid] = renamed
        for old_sc, new_sc in commentarynames.group_sidecar_renames(
                group.sidecars, movie_stem, new_name, clean,
                old_audio_names=old_audio_names):
            if old_sc not in seen_sidecars:
                sidecars.append((old_sc, new_sc))
                seen_sidecars.add(old_sc)

    lines = ['track %s "%s" -> "%s"' % (tid, by_id[tid].name, name)
             for tid, name in audio_new.items()]
    lines += ['subtitle track %s "%s" -> "%s"'
              % (track.id, track.name, subtitle_new[track.id])
              for track in tracks if track.id in subtitle_new]
    lines += ['"%s" -> "%s"' % pair for pair in sidecars]
    lines.append("(listed by: %s)" % source)
    for note in model_notes:
        lines.append("(%s)" % note)
    if say:
        for line in lines:
            log("  " + line)

    arguments = []
    for position, track in enumerate(tracks, start=1):
        if track.id in audio_new:
            arguments += ["--edit", "track:%d" % position,
                          "--set", "name=" + audio_new[track.id],
                          "--set", "flag-commentary=1"]
        elif track.id in subtitle_new:
            arguments += ["--edit", "track:%d" % position,
                          "--set", "name=" + subtitle_new[track.id]]
    return {"movie": movie, "lines": lines, "arguments": arguments,
            "sidecars": sidecars}, ""


def _commentary_rename_plan(movie: str, tracks: list, commentaries: list,
                            renames: list, fragments_file: str, source: str,
                            say: bool = True,
                            model_notes: tuple[str, ...] = ()) -> tuple:
    """The commentary tracks ``renames`` names, as ``(track id, name)``, each
    with its transcripts' subtitle tracks and sidecars: (the plan, "") or
    (None, why not). ``source`` is who listed the names; ``say`` whether the
    renames are said as they are planned; ``model_notes`` any model decisions
    that settled the disc page or track order."""
    stem = os.path.splitext(movie)[0]
    new = dict(renames)
    old = {track.id: track.name for track in commentaries}
    subtitles, why = commentarynames.subtitle_renames(
        tracks, [(old[track_id], name) for track_id, name in renames])
    if why:
        if model_notes:
            why = "%s; %s" % (why, "; ".join(model_notes))
        return None, why

    def clean(name: str) -> str:
        return layoutphase.rename(
            name.replace("/", "").replace("&", "and"), fragments_file)

    directory = os.path.dirname(movie)
    sidecars = commentarynames.sidecar_renames(
        rules._names_in(directory), os.path.basename(stem),
        [(track_id, old[track_id], name) for track_id, name in renames],
        clean)

    lines = ['track %s "%s" -> "%s"' % (track_id, old[track_id], name)
             for track_id, name in renames]
    subtitle_names = dict(subtitles)
    lines += ['subtitle track %s "%s" -> "%s"'
              % (track.id, track.name, subtitle_names[track.id])
              for track in tracks if track.id in subtitle_names]
    lines += ['"%s" -> "%s"' % pair for pair in sidecars]
    lines.append("(listed by: %s)" % source)
    for note in model_notes:
        lines.append("(%s)" % note)
    if say:
        for line in lines:
            log("  " + line)

    arguments = []
    for position, track in enumerate(tracks, start=1):
        if track.id in new:
            arguments += ["--edit", "track:%d" % position,
                          "--set", "name=" + new[track.id],
                          "--set", "flag-commentary=1"]
        elif track.id in subtitle_names:
            arguments += ["--edit", "track:%d" % position,
                          "--set", "name=" + subtitle_names[track.id]]
    return {"movie": movie, "lines": lines, "arguments": arguments,
            "sidecars": sidecars}, ""


def _carry_out_commentary_names(plan: dict) -> str:
    """The renames a plan says, made: "" when they were, and why not when
    mkvpropedit could not make them."""
    movie = plan["movie"]
    if plan["arguments"]:
        try:
            original = os.stat(movie).st_mtime
        except OSError:
            original = None
        failure = rules.propedit_tracks(movie, plan["arguments"])
        filmrecord.forget(movie)
        if failure:
            return "mkvpropedit could not rename the tracks: " + \
                failure.replace("\n", " | ")
        if original is not None:
            try:
                os.utime(movie, (original, original))
            except OSError:
                pass
    else:
        filmrecord.forget(movie)
    directory = os.path.dirname(movie)
    skips = safety.RunSkipLog()
    for old_name, new_name in plan["sidecars"]:
        if not safety.safe_rename(os.path.join(directory, old_name),
                                  os.path.join(directory, new_name), skips):
            log('  WARNING: sidecar not renamed, "%s" is in the way: %s'
                % (new_name, old_name))
    return ""


def _commentary_transcripts(stem: str, tracks: list) -> dict:
    """Each commentary track's transcript beside the film, as text: every
    ``.srt`` the transcription wrote for that track, in every language, run
    together. A track with none is left out."""
    directory, _name = os.path.split(stem)
    entries = sorted(rules._names_in(directory or "."))
    found = {}
    for track in tracks:
        _where, prefix = commentarytranscription.split_prefixes(
            commentarytranscription.commentary_prefixes(stem, track.id))
        texts = []
        for entry in entries:
            if not (entry.startswith(prefix) and entry.endswith(".srt")):
                continue
            try:
                with open(os.path.join(directory or ".", entry),
                          encoding="utf-8", errors="replace") as handle:
                    texts.append(handle.read())
            except OSError:
                continue
        if texts:
            found[track.id] = "\n\n".join(texts)
    return found


def _write_commentary_names_list(listing: str, root: str, named: list,
                                 refused: list, write: bool) -> None:
    """What one folder's commentary naming did, or would do, and every film it
    left alone with the reason. A folder with nothing to say of either leaves
    no list - and removes one an earlier run left."""
    if not named and not refused:
        try:
            os.remove(listing)
        except OSError:
            pass
        return
    with open(listing, "w", encoding="utf-8") as handle:
        if named:
            handle.write("# %s:\n" % ("Named" if write else "Would be named"))
            for movie, lines in named:
                handle.write(movie + "\n")
                for line in lines:
                    handle.write("    " + line + "\n")
        if refused:
            handle.write("# Left alone:\n")
            for movie, why in refused:
                handle.write("%s\n    %s\n" % (movie, why))
    log('%d film(s) in "%s" %s and %d left alone - listed in "%s"'
        % (len(named), root, "named" if write else "would be named",
           len(refused), listing))


def _report_commentary_names_usage(usage: aicommentarynames.Usage) -> None:
    """The commentary-naming model's account over the run."""
    if usage.requests:
        log("Model time over the run (commentary names):\n    %s"
            % usage.line())
