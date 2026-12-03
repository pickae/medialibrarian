# Repository Audit & Cleanup Review (`audit/cleanup-and-simplification`)

This audit reviewed the entire `medialibrarian` repository (215 Python source files across `medialib/` and `tools/`, 8 config files, 28 docs, and 301 test files), following the priority order **Delete > Simplify > Optimize > Automate**.

All high-confidence fixes were applied as **7 separate, independently verified commits** on branch `audit/cleanup-and-simplification` (off `main` at `869b9c8`). Everything requiring architectural judgment, larger cross-file moves, test-contract changes, or Linux/external-tool validation is documented below for your review.

---

## 1. Completed Commits

### Top 5 Hierarchy & Density Fixes

1. **`78667ee` — Eliminate inverted `lib -> cli` import (`medialib/lib/ailistproposals.py` -> `medialib/cli/ingest_movies.py`)**
   - Moved canonical `JUNK_EXTENSIONS` and `SAMPLE_NAMES` to `medialib/lib/enums.py` (re-exported in `medialib/cli/ingest_movies.py`).
   - Removed the sole inverted dependency where a library module imported from the CLI layer.

2. **`d825a82` — Decompose `tag_plex_ids` god-function (`medialib/lib/tmdblookup.py`)**
   - Broke the densest function in the repo (481 lines, nesting depth 6) into focused helpers: `_lookup_folder_catalogue`, `_apply_alias_renames` (also deduplicating alias/spelling rename logic), `_record_unmatched_model_verdict`, and `_announce_folder_match`.

3. **`55ebbd7` — Decompose `export_commentary` and fix process-wide `cwd` leak (`medialib/lib/commentarytranscription.py`)**
   - Broke `export_commentary` (263 lines with a 184-line nested `one_film` closure) into `_collect_orphans`, `_extract_commentary_audio`, `_plan_commentary_jobs`, and `_prepare_film_commentaries`.
   - Fixed a process-wide working-directory leak and scratch `.mka` cleanup by restoring `cwd` and cleaning scratch files inside `try/finally`. Added a pure regression test in `tests/lib/test_commentarytranscription.py`.

4. **`30b31d0` — Decompose `ingest_movies_run.py` dispatch & `mkvmerge` builder; fix `-O names` `NameError` crash**
   - Decomposed `_run_phases` (256 lines) into `_names_only` and `_run_single_phase`, and `_mkvmerge_command` (193 lines) into `_mkvmerge_carried_inputs` and `_mkvmerge_track_order`.
   - Fixed a production `NameError` crash in `-O names` (`phase == "names"`), where `_names_whisper()` referenced `ram_root` before it was assigned 100 lines later in the full-ingest path. Added a pure regression test in `tests/cli/test_ingest_movies_only_more.py`.

5. **`707c66f` — Consolidate duplicated `mkvtoolnix` settlement and SVT-AV1 profile parameters**
   - Consolidated 4 duplicated `_settle_mkvtoolnix` implementations (`convert_audio.py`, `convert_and_concat.py`, `concat_audio.py`, `read_library.py`) onto shared `medialib.lib.tooldeps.settle_mkvtoolnix()`. Removed unused `input_dir` param in `concat_audio.py` and unused `runcontext` imports in `concat_audio.py` and `convert_audio.py`.
   - Interpolated previously unused `SVT_PSY_PARAMS` and `SVT_PSY_PARAMS_ANIMATION` constants into `medialib/cli/convert_video.py:VIDEO_PROFILES`, deleting 7 duplicated copies of a 175-character encoder parameter string.

### Dead Code, Import Performance & Confirmed Bug Fixes

6. **`f1adf34` — Delete confirmed dead symbols, 1.1M-codepoint import-time Unicode scan, and unused private params**
   - Removed dead `_letter_class()`, `_LETTER_BODY`, `_A_WORD`, `_SCRIPT_BLOCKS`, and unused `unicodedata` import from `medialib/lib/booklanguage.py`. Eliminated a scan over all 1,114,112 Unicode code points on every module import (**import self-time dropped from ~95 ms to 1.2 ms, ~79x faster**).
   - Deleted unreferenced dead symbols: `convert_video_source.interlace_verdict`, `find_gaps._MORE_EPISODES`/`_CROSS_EPISODE`, `ingest_series.EpisodeExtra`, `enums.BOOK_CONVERT_EXTENSIONS`, `llmroster.TRAITS`, and `plexcompare.SAME_LENGTH`/`NEGLIGIBLE_MS`.
   - Pruned unused parameters from strictly internal helpers (`ingest_books._text_mode_report`, `ingest_series_run._transcript_reader`, `ytdlp._plan_ingest`, `ytdlp_report._report`, `subtitlefiles._to_subrip`).

7. **`e612ea1` — Fix circular import, hardcoded `/tmp` fallbacks, regex-in-loop, lock race, mutable defaults & stale counts**
   - **Circular import bug**: `filmmatch -> tmdbidentify -> plexnames -> mediaserver -> filmmatch` crashed with `ImportError` whenever `medialib.lib.filmmatch` or `medialib.lib.letterboxd` was imported in a clean interpreter before `mediaserver`. Guarded `mediaserver.py`'s `Film` import under `TYPE_CHECKING` and imported lazily inside `unpacked_film`. Verified all 204 modules in `medialib.lib` and `medialib.cli` now import cleanly in isolation.
   - **Hardcoded `"/tmp"` fallbacks**: Replaced `os.environ.get("TMPDIR", "/tmp")` / `or "/tmp"` with `tempfile.gettempdir()` in `safety.py` (2 sites), `durationcheck.py`, `dolbyvision.py`, `booklanguage.py`, and `censusdocuments.py`. Fixed a real Windows `FileNotFoundError` crash reproduced during dry-run of `clean-folder-structure -n`. Added pure regression test in `tests/lib/test_safety.py`.
   - **Regex-in-loop**: Pre-compiled `_RANGE_SPECS` regexes at module load in `medialib/lib/cleannamesindividually.py`.
   - **Thread synchronization**: Synchronized `workerpool.py` producer `failure`/`done` writes and reads under `with room:`.
   - **Mutable `NamedTuple` defaults**: Replaced shared `[]`/`{}` defaults with `()` / `MappingProxyType({})` in `letterboxd.py`, `mediaserver.py`, and `seriesidentify.py`, widening read-only helper annotations to `Sequence`/`Mapping`.
   - **Stale counts**: Updated `pyproject.toml` (`"Twenty-two commands"` -> `"Twenty-three commands"`) and `medialib/commands.py` (`"Two of them"` -> `"Three of them"`).

---

## 2. Verification & Dry-Run Results

### Full Automated Checks Passed (on Windows 11, Python 3.12.10)
- `ruff check .` — **0 errors**
- `python -m mypy --platform linux medialib tools` — **0 errors across 215 source files**
- `python -m pytest -m pure` — **5,219 passed, 72 skipped, 0 failed**
- `python -m pytest -n 0 tests/lib/test_ramscratch.py` — **83 passed, 11 skipped, 0 failed**
- Standalone clean-subprocess import check of every module in `medialib.lib` and `medialib.cli` — **204 / 204 passed**

### Synthetic Dry-Run Results
- **Succeeded on synthetic temp trees**:
  - `clean-folder-structure -n` — **fixed** (crashed before Commit 7 with `FileNotFoundError: '/tmp'`; now exits 0 cleanly).
  - `find-fragment-candidates -m 2 <tree.txt>` — exits 0 and writes candidate report.
  - `cue-to-chapters <album.cue> <chapters.txt>` — exits 0 and writes chapter file.
  - CLI `-h` parsing verified across all 23 registered commands (`22/23` exit 0; `cue-to-chapters` intentionally exits 1 with usage per `tests/test_cli_contract.py`).
- **Expected dependency/config exits (dry-run blocked by missing Linux external tools or credentials on Windows)**:
  - `convert-video`, `convert-audio`, `convert-images`, `convert-comics`, `convert-and-concat`, `concat-audio`, `ingest-movies`, `ingest-series`, `ingest-books`, `ingest-music`, `content-census`, `content-census-bi`, `ytdlp`, `plex-letterboxd-sync`, `clean-folder-structure-adb`, `transcribe-audio`, `generate-chapters`, `read-library`, `find-covers`: all fail gracefully with exit code 1 (`Nothing was changed.`) when external media binaries (`ffmpeg`, `mkvmerge`, `magick`, `calibre`, `yt-dlp`, `adb`, `duckdb`, etc.) or Plex/TMDb credentials are absent.
  - Full `@pytest.mark.fs` / `stubbed` / `media` suites require Linux POSIX symlinks/permissions and installed external media tools (not available on this Windows host).

---

## 3. Items Left for Your Review

Ordered by **Delete -> Simplify -> Optimize -> Edge Cases / Maintenance**.

### A. Delete (Dead / Test-Only Symbols & Unused Parameters)

1. **Test-only public/private symbols (8 symbols)** — Only referenced in their own definition and unit tests (zero production callers). Delete along with their tests if no longer part of a public API contract:
   - `medialib/cli/convert_audio.py`: `MONO_BITRATE`
   - `medialib/cli/ingest_movies.py`: `_is_plain_text_subtitle`
   - `medialib/lib/cubes.py`: `report_library`, `column_spec`, `column_names`
   - `medialib/lib/tmdbidentify.py`: `tmdb_imdb_id`
   - `medialib/lib/tmdbclient.py`: `reset_rate_limit` (test helper — keep if tests need it)
   - `medialib/lib/workerpool.py`: `forget_failures` (test helper — keep if tests need it)

2. **Unused parameters on public or test-called functions** — Left untouched because tests or external callers pass them positionally:
   - `medialib/cli/concat_audio.py`: `_run_with_scratch(..., program)` (called positionally by `tests/cli/test_concat_audio.py`)
   - `medialib/cli/convert_images.py`: `_print_footer(..., values, ...)` (called positionally by `tests/cli/test_convert_images.py`)
   - `medialib/cli/convert_video_startup.py`: `_settle_grain(..., video_args)` (called positionally by `tests/cli/test_convert_video.py`), `_detect_hardware(..., video_args, ...)`
   - `medialib/cli/ingest_movies_commentary.py`: `_plan_commentary_names_from_intro(..., entries)`
   - `medialib/cli/ingest_movies_convert.py`, `medialib/cli/ingest_series.py`, `medialib/cli/ingest_music.py` (`_ingest(program)`), `medialib/lib/aierrorlog.py`, `medialib/lib/bookpublishing.py`, `medialib/lib/censusdocuments.py`, `medialib/lib/chapters.py`, `medialib/lib/commentarytranscription.py`, `medialib/lib/dolbyvision.py`, `medialib/lib/thumbnails.py` — public functions with one or more unused parameters (run `ruff check --select ARG medialib` to list all).

3. **22 unused `# noqa` directives (`RUF100`)** — Stale suppressions that no longer suppress any warning (run `ruff check --select RUF100 medialib tools`). Safe to clean up in one sweep once reviewed.

### B. Simplify (Hierarchy, Density & Duplication)

1. **Flat package hierarchy (158 files in `medialib/lib/`, 46 files in `medialib/cli/`)**
   - `medialib/lib/` contains 26 `ai*.py` modules (14,784 lines) plus clear domain clusters (movies/TMDb, series/TVDB, books, audio/beets, video/ffmpeg, census, plex/letterboxd).
   - `medialib/cli/` contains 11 `ingest_movies*.py` modules (9,208 lines) and 5 `convert_video*.py` modules.
   - **Recommendation**: Group the largest clusters into subpackages (e.g., `medialib/lib/ai/`, `medialib/cli/ingest_movies/`, `medialib/cli/convert_video/`). Not done automatically because `tests/test_paths_in_prose.py`, `medialib/commands.py`, and dozens of docs/test imports reference exact module paths.

2. **Remaining monolithic CLI modules & god-classes**
   - `medialib/cli/ingest_movies_run.py` (~3,390 lines; `Run` class is ~835 lines; `_ingest` is ~251 lines) — consider splitting phase execution (`Run` methods) into phase-specific modules alongside `ingest_movies_plex.py` and `ingest_movies_commentary.py`.
   - `medialib/cli/convert_audio.py` (2,658 lines, 62 functions)
   - `medialib/cli/ingest_music.py` (2,073 lines, 61 functions)
   - `medialib/cli/convert_comics.py` (1,699 lines)
   - `medialib/cli/convert_images.py` (1,641 lines)

3. **Boilerplate across the 26 `medialib/lib/ai*.py` modules**
   - `enabled()` is re-implemented ~23 times with near-identical flag/model/roster checks.
   - Repeated prompt-formatting, candidate-listing, and retry/batch-calling loops across `ai*.py` could share 2–3 small helpers in `medialib/lib/llmroster.py` or a shared `medialib/lib/aicommon.py`.

4. **23 duplicated `cli()` entrypoints (~230 lines total)**
   - Every CLI module repeats the same `settings.load()` -> `runlog` -> `main(sys.argv[1:])` wrapper.
   - Currently pinned by `tests/test_settings_registry.py:test_every_command_reads_its_settings_before_anything_else`, which AST-inspects each `cli()` function to verify `settings.load()` is its first statement. Replacing this with a single `medialib.commands.run_cli(main)` factory requires updating that meta-test.

5. **Smaller cross-module duplications**
   - **3x `_curl` helpers**: `medialib/lib/dvdcompare.py`, `medialib/lib/tmdbclient.py`, `medialib/lib/tvdbclient.py` each implement similar `curl` subprocess wrappers with slightly different timeout/header handling. Worth unifying into a tiny HTTP/curl helper if headers/retries can align.
   - **Micro-helpers**: `_non_empty` / `_written` / `_size_of` file-size checks appear in several CLI modules (`convert_audio.py`, `convert_video_run.py`, `ingest_movies_run.py`, etc.).
   - **Beets config files**: `medialib/config/beets*.yaml` share substantial overlapping configuration that could be checked for drift.
   - **Intentional standalone duplication (do NOT deduplicate)**: `medialib/lib/commentary_probe.py` and `medialib/lib/whisper_transcribe.py` both duplicate `_load_cublas()`, which is intentional because both are standalone PEP 723 `pipx run` scripts executed in isolated venvs without `medialib` installed.

### C. Optimize (Minor Performance & Pythonic Cleanups)

- `medialib/cli/find_gaps.py:352`: unnecessary list comprehension inside `tuple([...])` (use generator expression).
- `medialib/lib/episodes.py:144`: unnecessary generator/comprehension inside `set(...)` (use set comprehension).
- `medialib/lib/aipodcastads.py:511`: nested `max()` calls can be flattened.
- `medialib/lib/gpulane.py:153` and `medialib/lib/tmdbidentify.py:1480`: unnecessary `lambda` wrappers around existing callables.
- Several `open(path, "w").close()` touch idioms (e.g., `safety.py`) can use `Path.touch()` or context managers (`with open(...)`) to avoid relying on CPython refcount-based immediate close.

### D. Correctness & Platform Edge Cases to Review

1. **`medialib/lib/workerpool.py` worker wait on `start_worker` exception**: If `start_worker(...)` raises partway through launching a batch of `taken` items in `run()`, already-started workers in `running` are not explicitly joined/cancelled in `finally:`. Worth guarding if `start_worker` can raise `OSError` (e.g., `EMFILE`/`ENOMEM`).
2. **`medialib/lib/versionsort.py:_VersionKey`**: Defines `__eq__` and ordering methods without defining `__hash__` (making it implicitly unhashable). Fine if never placed in sets/dicts, worth adding `__hash__` or confirming intentional unhashability.
3. **`tools/update_deps.py:945`**: Unconditional `import fcntl` is POSIX-only (acceptable if `tools/update_deps.py` is Linux-only maintenance tooling).
4. **Windows path quirks in `safety.unique_suffix_path`**: As already documented in `tests/lib/test_safety.py`, `unique_suffix_path` checks `"/" in path` rather than `os.sep`, causing Windows backslash paths to fall into the bare-name branch. Easy fix (`os.path.dirname(path)`) if Windows native execution beyond Linux is desired.
