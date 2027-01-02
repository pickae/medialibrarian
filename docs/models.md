# Language models

Several commands ask a language model for something:

- **Chapters from a transcript**: `generate-chapters`, `convert-audio -A`,
  `convert-video -A`, `ingest-movies`, `ytdlp`.
- **`ytdlp`**: host-read ads in RSS and site podcasts, and in YouTube episodes
  whose SponsorBlock lookup failed.
- **`convert-video -A`**: a video's encoding profile from sampled frames.
- **`concat-audio`, `convert-audio`**:
  - what kind of audio a recording is, before an online cover search;
  - a book's front cover among unnamed folder images;
  - a cover where nothing else found one.
- **`concat-audio`**: a book's chapter titles where its file names only
  number them, and a joined book's empty metadata tags.
- **`ingest-movies`**:
  - picture subtitles read into text;
  - the release year of an undated film folder, before TMDb identification;
  - which offered film matches an unmatched folder;
  - fixes for ambiguous movie folders and differing cuts;
  - names for generic commentary tracks, and the fitting disc page;
  - whether an ambiguous audio track is a commentary or audio description;
  - the Plex bonus folder of an unmatched extra;
  - advert cues in a subtitle when subcleaner has no word list for its
    language;
  - a ChapterDB chapter set picked or translated for the library's language;
  - additions to hand-kept word and extension lists, from logged reasons.
- **`ingest-series`**: which show, season and episode a video is, and which
  show a folder is, where no rule can read the name.
- **`ingest-movies`, `convert-video`**: a borderline subtitle or audio
  track's role, where the flags, title and measurements could not settle it.
- **`transcribe-audio -d`, `ingest-movies`, `ingest-series`**: who the voices
  of a transcript that tells its speakers apart are - a commentary's, or any
  recording's under `-d`.
- **`ingest-music`**: the MusicBrainz release of an album beets skipped.
- **`find-fragment-candidates`**: recurring filename fragments, classified.
- **`find-gaps`**: web-checked notes on numbered and dated runs.
- **`read-library`**:
  - an e-book's language where its metadata and text disagree, or neither
    is sure;
  - whether an audiobook's cover is fit to keep, and a cover where it has
    none or an unfit one.
- **`videoserver-sync`**: match suggestions, report only, for unmatched
  or ambiguous Letterboxd entries.
- **`ingest-books -d`**: whether an e-book image is the book's or
  advertising.
- **`ingest-papers`**:
  - the title and authors read off a page that OCR or the rules got wrong;
  - which paper a PDF is, where no catalogue knew it;
  - the text of scanned PDFs, for a searchable text layer, with their headings
    and a description of their figures (`-O ocr`).
- **`ocr-documents`**: the text of scanned PDFs, as for `ingest-papers`; with
  `-f tex` their pages transcribed into LaTeX, with `-t` their drawings into
  TikZ; the same transcription serves `-f html` and `-f epub`, the HTML page
  and the EPUB 3 book whose formulas are MathML.
- **`convert-comics`**:
  - whether a small comic page is worth keeping;
  - where a long comic's books or chapters start and what they are called.
- **`convert-comics`, `content-census`**: whether a borderline PDF is a
  comic book.
- **Any run's error log** (`errorTriageLlm`): a likely cause and next step
  for errors nothing explained.

Each of those is a **task**, and each task picks from the models you have,
by what it needs and what it would rather have.

## Asking for it (`-A`)

No command asks a model unless you pass `-A`. Every command takes it. Without
it, each of those steps does what it does when no model is set up: it skips
the model and falls back to its rules, or leaves the item for you.
`generate-chapters` is the exception, since asking a model is all it does.

`-A` also turns on the features that are nothing but a model's work. They
need a model and refuse to start without one:

- **Chapters** for `convert-audio`, `convert-video`, `ytdlp -i` and a full
  `ingest-movies`.
- **LaTeX and TikZ** for `ocr-documents` (`-f tex`, `-f html`, `-f epub`,
  `-t`).
- **`convert-video`'s per-file profile** (`-p auto`, the default under `-A`
  unless `-p` names a profile).

`ingest-movies -O extras-chapters`, `convert-video -p auto` and
`ocr-documents -f` with a recreated form are refused without `-A`.

A command that starts another one hands `-A` down to it. Under `-A`, each
`…Llm` [setting](settings.md) still turns one task off.

## Your models

The simplest setup is one model, given with the `llm…`
[settings](settings.md) - `llmUrl`, `llmModel` and the rest. With more than
one, list them in the **roster file**, `models.toml` beside the settings file
(or wherever `llmModels` points). One table per model, in your order of
preference; [`models.example.toml`](../medialib/config/models.example.toml)
is a commented example:

```toml
[models.qwen-local]
url = "http://localhost:8081/v1"
model = "qwen3.6-35b-a3b"
serve = "llama-server -m /models/qwen3.6-35b-a3b.gguf --port 8081"
harness = "opencode"
harness_model = "local/qwen3.6-35b-a3b"

[models.vision-local]
url = "http://localhost:8082/v1"
model = "gemma3-12b"

[models.claude]
api = "anthropic"
model = "claude-opus-5-5"
traits = { cost_in = 5, cost_out = 25 }
```

A model takes the fields the single-model settings give (`api`, `url`,
`model`, `key`, `context`, `options`, `jobs`, `serve`, `serve_mib`,
`harness`, `harness_model`, `traits`, `subagents`), plus:

- `key_env` - the environment variable holding its key, so the file holds
  none. A file that holds a `key` must be readable by you alone (`chmod 600`).
- `tasks` - the tasks it may be used for, where not all.

A model set with the single-model settings joins the roster as `llm`, after
the file's.

### Protocols

| `api` (`llmApi`) | Reaches |
| --- | --- |
| `openai` (default) | any server speaking OpenAI's chat protocol: Ollama, llama.cpp, vLLM, LM Studio and other local servers, OpenAI, Groq, Mistral, OpenRouter, Gemini's compatibility endpoint… |
| `anthropic` | Claude, through the `anthropic` Python package (`pip install anthropic`) |

For example, a local Ollama:

    llmUrl=http://localhost:11434/v1
    llmModel=qwen3:32b
    llmContext=32768

### The context window

`context` (`llmContext`, or `context` in a roster entry) is how many tokens
one request may hold, as the server runs the model:

- **Shipped default: 32000**, which most local servers hold as they are
  usually started. Set it higher for a model and server that take more
  (hosted models often take 200000 or more): each request then holds more
  items, so fewer requests are needed. Set it lower for a server started
  with less, such as Ollama's small default, or it cuts the request short.
- **Held to what the server lists**: a server that lists its window at
  `/v1/models` (`max_model_len`, as vLLM does) is held to the smaller of the
  two. Unset, it is the window the server lists, else the default.
- **What it decides**:
  - how many items each request holds, the requests sent at once included
    (Batching and Parallel requests, below);
  - when a long transcript is summarised in parts first;
  - which tasks a model fits at all.

How it works with the requests sent at once (`jobs`):

- **Each request is sized to `context` on its own.** A step sends `jobs`
  requests at once and shares its items out among them; where they do not
  all fit within `context` and the batch setting, it sends more requests,
  still `jobs` at a time.
- **So `context` is what ONE request gets.** On a server that splits its
  window among the requests it serves at once, give one request's share:
  llama.cpp started with `--parallel N -c T` gives each of its N slots T/N,
  so set `context` to T/N and `jobs` to N or less. vLLM gives each request
  up to `max_model_len`, and the requests in flight share one cache.
- **Nothing checks the two against each other**: a run takes `context` and
  `jobs` as you give them.

### Several servers, one card

`llmUrl` (or `url`) may list several servers, the preferred first. That
suits a card that holds one model at a time, where the model you would
rather use is often not the one loaded:

    llmUrl=http://localhost:8081/v1,http://localhost:8080/v1
    llmModel=qwen3.6-35b-a3b
    llmServe=/path/to/start-the-35b-server
    llmServeMib=26000

Each request goes to the first server that can be had right then:

- **A server that answers** is used, and left running when the run ends.
- **The first server, when it does not answer**, is started with
  `llmServe`, only if nvidia-smi shows `llmServeMib` free. Its output goes
  to a log in the scratch folder. It is stopped once nothing has asked it
  anything for five minutes, and when the run ends.
- **When the card is taken**, the next server that answers is asked, with
  the model it lists when it does not list `llmModel`.

`llmJobs` and `llmOptions` apply to whichever server is asked.

### Local or hosted

Whether a model is local is read off its address:

- **Local**: localhost, a private or Tailscale address, a name without a
  dot, or a name ending in `.local` or `.lan`. It shares the GPU, so its
  requests wait their turn: 2 at once unless `jobs` says.
- **Hosted**: no `llmUrl` for `anthropic`, or a public address. A step
  sends it 8 requests at once unless `jobs` says; set `jobs` for an API
  with a rate limit.

### An agent harness

A server behind the `openai` protocol cannot search the web. With
`harness = "opencode"` (`llmHarness`) and `harness_model` (`llmHarnessModel`)
naming the model as `opencode models` lists it, a request that is to search
goes to that model through opencode, which can fetch web pages:

- **Each request is a throwaway session**, deleted once its answer is read,
  so opencode's own session list stays yours.
- **Its permissions are auto-approved** for these requests.
- **It runs as an agent of its own**, `medialib-lookup`, which may search
  and fetch the web and do nothing else: no shell, no files, no skills. The
  rules your own opencode config gives its agents do not reach it, so a
  lookup cannot start a medialib command again.
- **A site that complains is closed to it.** One that answers 429, 403 or 503
  is left alone for 30 seconds, and four times longer each time it complains
  again, up to an hour; so is the web search when it is rate limited. Every
  run on the machine keeps to it. The model is told not
  to ask again, and opencode denies the fetch for as long as the site rests: in
  the session it complained to, and in every other.
- **A local model may write 24,000 tokens a step** (a quarter of its context
  window where that is less), whatever output limit your own opencode config
  gives it: a small model caught in a reasoning loop is cut off there and told
  to go on. Your config is left as it is, and a hosted model keeps its own
  limit.
- **The effort goes as the model's variant** (`provider/model#high`); see
  `llmHarnessModel` in the [settings](settings.md) for an effort opencode
  does not define by itself.

## What a model is

What a task looks at is the model's **traits**:

| Trait | Meaning |
| --- | --- |
| `tools` | it calls functions (tool calling) |
| `web` | it can search the web: Claude can, and any other model through an agent harness (`harness`), which is given web search and fetch and no other tool - no shell, no files |
| `vision` | it can be shown pictures |
| `reasoning` | it thinks before it answers |
| `images_out` | it makes pictures (no task asks for this yet) |
| `local` / `cloud` | it runs on this machine or its network, or is hosted (Local or hosted, above). Read off the address; declare `cloud` for a proxy on this machine in front of a hosted API |
| `moe` | a mixture of experts: only `active` of its `params` billion are read for each token, so it runs like a small model and knows like a large one |
| `small` / `medium` / `large` | its size: up to 15 billion parameters, up to 80, more |
| `fast` / `slow` | its speed: a local model reading up to 15 billion parameters a token is fast; a hosted one is fast when it is a small one |
| `cheap` | asking it costs next to nothing: every local model, and a hosted one writing a million tokens for $2 or less |
| `efforts` | the reasoning efforts it takes, of `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. Each task is sent the least of them at or above the one it wants, else the most. Only declared; Claude takes `low` to `max` unless you say otherwise, and a model that declares none is sent the task's own |

Each is found the surest way there is:

1. what you declared, under `traits` (or `llmTraits` for the single model);
2. else what a local server says of the model it holds - llama.cpp's
   `/props`, Ollama's `/api/show`;
3. else what the model's name says: `Qwen3-VL-30B-A3B` is a 30-billion-
   parameter mixture of experts with 3 billion active that sees pictures.

The names follow the open model catalogues, so an entry can be copied from
one: [models.dev](https://models.dev) (which opencode reads) has `tool_call`,
`reasoning`, `attachment` and `cost`; LiteLLM's model map has
`supports_function_calling`, `supports_vision` and `supports_reasoning`. Both
spellings are read. A declaration in full:

```toml
traits = { vision = true, tools = true, reasoning = false, moe = true,
           params = 30, active = 3, tok_s = 90, cost_in = 0, cost_out = 0,
           size = "medium", speed = "fast", cheap = true,
           efforts = ["none", "low", "medium", "high"] }
```

Run with `-v` to see which model each task took, and what it was taken for.

## Tasks

| Task | Needs | Prefers | Leans | `-P` steers |
| --- | --- | --- | --- | --- |
| `chapters` | - | reasoning | balanced | the division of a recording into chapters, and their titles |
| `chapters-instructed` (chapters with your `-P` instructions) | - | web, reasoning | precise | the division of a recording into chapters, and their titles |
| `chapterdb-choose` (pick or translate a fitting ChapterDB chapter set) | - | reasoning | balanced | which ChapterDB chapter set a film or episode gets, and how its titles are translated |
| `cover-search` | web | reasoning | balanced | which edition or style of a recording's cover is preferred |
| `cover-look` (picking among web results or unnamed folder images) | vision | - | light | which edition or style of a recording's cover is preferred |
| `contents-search` | web | reasoning | balanced | the titles of an audiobook's numbered chapters |
| `chapter-titles` (putting right the misread titles of a chapter list and cutting off what all of them announce, such as "Chapter Three:"; for a recording the model that found its chapters does it) | - | - | light | the titles of the chapters a work has already |
| `subtitle-ocr` | vision | local, cheap | light | - |
| `pdf-ocr` (the printed lines of a scanned PDF, `ingest-papers -O ocr -A`, `ocr-documents -A`) | vision | local, cheap | light | - |
| `pdf-structure` (its headings and figures) | vision | local, cheap | light | which headings of a scanned PDF become bookmarks, and on which level |
| `document-latex` (a scanned page as LaTeX, `ocr-documents -f tex`) | vision | - | precise | how a document recreated in LaTeX is written |
| `document-tikz` (a scanned drawing as TikZ, `ocr-documents -t`) | vision | reasoning | precise | - |
| `document-ads` (advertisement and promotional pages, `ocr-documents -A`) | vision | - | light | which pages of a document are ads |
| `scan-sheets` (whether a scanned sheet shows two pages, `ocr-documents -A`) | vision | - | light | - |
| `video-profile` (`convert-video -A`, or `-p auto`) | vision | - | light | - |
| `music-search` | web | reasoning | balanced | - |
| `podcast-ads` | - | reasoning | balanced | which parts of a podcast episode are ads |
| `fragment-classify` | - | reasoning, web | balanced | - |
| `gaps-check` | web | reasoning | balanced | - |
| `letterboxd-match` | - | reasoning, web | balanced | - |
| `book-language` | - | - | light | - |
| `book-image-check` | vision | - | light | which pictures in an e-book are ads |
| `error-triage` (unexplained errors in a run's error log) | - | reasoning, local | balanced | - |
| `comic-page-check` | vision | - | light | - |
| `comic-ads` (advertisement and promotional pages, `convert-comics -A`) | vision | - | light | which pages of a comic are ads |
| `comic-pdf-judge` | vision | - | light | - |
| `comic-chapters` (where a long comic's books or chapters start, read off its pages, `convert-comics -A`) | vision | - | light | which pages start a chapter of a comic, and the chapters' titles |
| `comic-contents` (a long comic's chapters and titles settled as a whole, with what the web says it collects) | - | web, reasoning | balanced | which pages start a chapter of a comic, and the chapters' titles |
| `book-tags` | web | reasoning | balanced | the tags of a joined audiobook or album |
| `audio-content` | - | - | light | - |
| `film-year` | web | reasoning | balanced | - |
| `paper-read` (a paper's title and authors, read off its first pages, `ingest-papers -A`) | vision | - | light | - |
| `paper-identify` (which paper a PDF is, from its opening page, `ingest-papers -A`) | web | reasoning | balanced | - |
| `paper-collection` (which existing Zotero collections a new or unfiled paper naturally fits into, `ingest-papers -A`) | - | reasoning | balanced | which existing Zotero collections a paper is filed in |
| `paper-date` (missing or fuller publication date for an item in Zotero, `ingest-papers -O dates -A`) | web | reasoning | balanced | - |
| `film-identify` | - | web, reasoning | precise | - |
| `ambiguous-editions` | web | reasoning | balanced | - |
| `commentary-names` | - | reasoning, web | balanced | what a numbered commentary track is called, from its speakers' introductions |
| `speaker-names` (the voices of a transcript that tells its speakers apart, `transcribe-audio -d`; a commentary's) | - | web, reasoning | balanced | which people the voices of a transcript are, and how their names are written |
| `disc-extras` (naming a disc's extras, and extras whose file names say nothing, `ingest-movies -A`; a season disc's, `ingest-series -A`) | web | reasoning | balanced | the names of extras whose file names say nothing |
| `bonus-category` | - | - | light | - |
| `track-role` | - | - | light | - |
| `commentary-judge` | - | reasoning | balanced | - |
| `subtitle-ads` | - | - | light | - |
| `curated-lists` | - | reasoning, local | balanced | - |
| `episode-seam` (`ingest-series -A`, splitting a multi-episode file) | - | reasoning | balanced | - |
| `episode-names` (episodes and shows whose names no rule can read, `ingest-series -A`) | - | web, reasoning | balanced | - |
| `clean-names` (reviewing borderline file/folder renames) | - | - | light | - |
| `cue-titles` (tidying messy `.cue` sheet track titles) | - | - | light | - |
| `paper-dedup` (judging borderline paper duplicate pairs) | - | reasoning | balanced | - |
| `census-classify` (bucketing unknown file extensions in a folder census) | - | - | light | - |

`error-triage` prefers a local model because error logs carry library paths,
and is strictly advisory: it never retries commands, deletes files or changes
a run's exit code (turned off with `errorTriageLlm=off`).

A task's models, best first:

1. those without what it **needs** are left out, and those whose `context`
   you gave is smaller than the task's window: 16,000 tokens, or 4,096 for
   `subtitle-ocr` and `pdf-ocr`, whose requests are small. A window you did not give is
   found out from the server and not held against a model;
2. those with more of what it **prefers** come first;
3. then its **lean**: `light` takes the cheapest, fastest, smallest first;
   `precise` the largest, then the ones that reason; `balanced` changes
   nothing;
4. where all that is even, your order decides.

Every task says the reasoning effort it wants; each model is asked at the
nearest it takes (its `efforts` trait), over whatever its `options` say, so
one model can serve them all:

| Effort | Tasks |
| --- | --- |
| none - read or classify straight off | `chapters`, `chapter-titles`, `cover-look`, `subtitle-ocr`, `pdf-ocr`, `pdf-structure`, `document-latex`, `document-ads`, `scan-sheets`, `video-profile`, `book-language`, `book-image-check`, `comic-page-check`, `comic-ads`, `comic-pdf-judge`, `comic-chapters`, `audio-content`, `bonus-category`, `track-role`, `subtitle-ads`, `paper-read`, `clean-names`, `cue-titles`, `census-classify` |
| low - a judgement that goes wrong without a moment's thought | `chapterdb-choose`, `podcast-ads`, `fragment-classify`, `letterboxd-match`, `error-triage`, `commentary-names`, `commentary-judge`, `episode-seam`, `curated-lists`, `paper-collection`, `document-tikz`, `paper-dedup` |
| medium - a web search, or a pick that must be right | `chapters-instructed`, `cover-search`, `contents-search`, `music-search`, `gaps-check`, `comic-contents`, `book-tags`, `film-year`, `paper-identify`, `paper-date`, `film-identify`, `ambiguous-editions`, `disc-extras`, `speaker-names`, `episode-names` |

Chapters stay at none because thinking made them slower and their titles
worse ([generate-chapters](commands/generate-chapters.md)).

Describe your models, not which tasks to give them: what each task needs is
the task's to say. `tasks` is there for the exception, a model you want kept
off everything else.

A task that can do without what it prefers still runs on a model that lacks
it: chapters with instructions are written without web search when no model
can search.

A task that needs something no model has says which trait was missing, and:

- **Is skipped**:
  - the cover search;
  - `convert-audio`'s per-track cover search, whenever no vision model is
    available for `cover-look`;
  - the undated film-year lookup;
  - `paper-read` and `paper-identify`: the PDF is listed as not identified;
  - the music release lookup;
  - the comic empty-page check;
  - `book-image-check`, which falls back to the fixed junk-name substrings.
- **Is refused before any work**: the chapter commands,
  `convert-video -A` and `ocr-documents -f` with a recreated form.

Overriding it:

```toml
[tasks.chapters]
lean = "light"                        # small, cheap and fast first

[tasks.cover-search]
models = ["claude", "qwen-local"]     # this ladder, in this order
```

`llmLean` sets the lean of every task the file does not.

## Your own instructions (`-P`)

The commands that take `-P "<text>"` hand one text, in your own words, to the
whole run: "a chapter per speaker, titled with their name and topic".

- It reaches only the tasks with an entry under `-P` steers in the table of
  [tasks](#tasks), which are asked to follow what concerns them and ignore
  the rest. The run says at its start what the text is used for.
- Where it differs from a task's built-in guidance, yours goes first. The form of
  the answer stays as it is.
- On ads it counts for more in one direction, since what is called one is thrown
  away: whatever it says to keep stays, and it loses only what it names as
  unwanted itself, as in "the reading lists at the end can go". How sure the model
  has to be stays the same, and a page named as the cover is kept.
- The commands a run starts are handed it too. It switches nothing on: `-A` and
  each command's own options decide which models are asked, and `-P` without
  them is refused.
- Chapters made with instructions are a task of their own,
  `chapters-instructed`, which prefers a model that can search the web.

It is sent to whichever model the task is given to, a hosted one included.

## Batching

Some tasks ask about many items of one kind in one request, because the
items share what the model has to work out first. Each has a
[setting](settings.md) for the most items one request takes:

| Task | What goes in one request | Setting | Default |
| --- | --- | --- | --- |
| `cover-search` | the episodes of one series (`find-covers -A`) | `coverSearchBatch` | 20 |
| `gaps-check` | a tree's numbered and dated runs (`find-gaps -A`) | `findGapsBatch` | 25 |
| `subtitle-ocr` | a subtitle's line pictures | `subtitleOcrBatch` | 16 |
| `pdf-ocr` | the printed lines of a scanned PDF's pages | `pdfOcrBatch` | 32 |
| `pdf-structure` | the lines of a scanned PDF that could be headings | `pdfStructureBatch` | 60 |
| `document-ads` | a document's pages, in reading order (`ocr-documents -A`, any PDF with `-O ads`) | `documentAdsBatch` | 8 |
| `letterboxd-match` | unmatched or ambiguous Letterboxd entries (`videoserver-sync -A`) | `letterboxdMatchBatch` | 20 |
| `book-image-check` | an e-book's images (`ingest-books -A`) | `bookJunkImagesBatch` | 8 |
| `comic-page-check` | a comic's small pages (`convert-comics -A`) | `comicEmptyPageBatch` | 8 |
| `comic-ads` | a comic's pages, in reading order (`convert-comics -A`) | `comicAdsBatch` | 8 |
| `comic-chapters` | a long comic's pages, in reading order (`convert-comics -A`) | `comicChapterBatch` | 8 |
| `commentary-names` | commentary tracks named from their opening introductions | `commentaryNamesBatch` | 4 |
| `bonus-category` | a film's unmatched extras (`ingest-movies -A`) | `bonusCategoryBatch` | 30 |
| `subtitle-ads` | subtitles to spot advert cues in | `subtitleAdsBatch` | 8 |

The setting is the size for a model with room for it. A model is asked
about fewer:

- **With a smaller context window** (`context`), so the request and its
  answers still fit. A setting too large never overflows the window.
- **When asked to reason harder**, because it spends more tokens on each
  item: twice the answer at `medium`, three times at `high`. That is the
  task's effort (above), or `medium` while a task searches the web.

With several models for a task, the size is the first one's that can do
it. A setting of `1` asks one item a request.

Some of them also send several batches at once (Parallel requests, below).

## Subagents

A model asked through a harness can hand parts of a request to subagents,
which run at once. It is told it may share a request's items out:

- **Only for a task whose items can each be looked up apart** (below).
- **Only when your setup runs subagents at no cost worth counting**, such
  as a local server with lanes to spare. Set how many with `llmSubagents`,
  or `subagents` in a roster entry. Without it, nothing is said.
- **Counted against `jobs`**: each subagent is a request to the same
  server, so a request told of subagents holds one of the model's `jobs`
  for itself and one for each subagent - of those free when it is sent, and
  within its step's share of them. With fewer than two to spare it is told
  of none. Set `jobs` to the lanes your server runs; what a request is told
  is an upper bound, as a model does not always start them all.

| Task | What is shared out | At most |
| --- | --- | --- |
| `cover-search` | the episodes of one series (`find-covers -A`) | 8 |
| `gaps-check` | a tree's numbered and dated runs (`find-gaps -A`) | 8 |
| `letterboxd-match` | unmatched or ambiguous Letterboxd entries (`videoserver-sync -A`) | 8 |
| `fragment-classify` | recurring filename fragments (`find-fragment-candidates`) | 8 |
| `commentary-names` | commentary tracks named from their opening introductions | 8 |

The model is told the lesser of the task's number and yours. It decides
whether to use them: a request with only one item reads past it.

The subagents it may start are of one kind, `medialib-lookup-helper`:
web search and fetch, like the session itself, and no subagents of their own.
Told nothing, a session may start none.

## Parallel requests

A model is asked several things at once in three ways:

- **Batching**: several items in one request (Batching, above).
- **Parallel requests**: one step sends the model several requests at once.
- **Subagents**: a model asked through a harness hands parts of one request
  to subagents (Subagents, above).

How many requests a step sends at once:

- **The model's `jobs`**: `llmJobs`, or `jobs` in a roster entry. Set it to
  what your server does best. Otherwise 2 for a local model and 8 for a
  hosted one.
- **Shared with what already runs side by side**: a run that works on four
  files at once in separate workers gives each file's step a quarter of it,
  never less than one.
- **Fewer through a harness whose model is told of subagents**: each
  request counts as one lane and one for each subagent, so with 16 lanes and
  8 subagents one goes at a time.
- **Never more than `jobs` at the server**: over the whole run, however the
  numbers above fall.

How a task that batches shares its items out among those requests:

- **Evenly, each request holding fewer**: five commentary tracks and two
  lanes make one request of three and one of two.
- **More requests where they cannot all fit** within the batch setting and
  the window, still that many at a time.

Every task:

| Task | Batching | Parallel requests | Subagents | Side by side, a file a worker |
| --- | --- | --- | --- | --- |
| `cover-search` | yes | no | yes | `concat-audio`, `convert-audio`, `read-library` |
| `gaps-check` | yes | no | yes | no |
| `letterboxd-match` | yes | no | yes | no |
| `commentary-names` | yes | yes, items shared out | yes | no |
| `subtitle-ads` | yes | yes, items shared out | no | no |
| `bonus-category` | yes | yes, items shared out | no | no |
| `subtitle-ocr` | yes | yes, full batches | no | no |
| `pdf-ocr` | yes | yes, full batches of several pages | no | no |
| `pdf-structure` | headings yes, a figure a request | yes | no | no |
| `document-latex` | no: a page a request | yes | no | `ocr-documents`, documents sharing the lanes |
| `document-tikz` | no: a drawing a request | yes | no | `ocr-documents`, documents sharing the lanes |
| `document-ads` | yes | no: vision | no | `ocr-documents` |
| `scan-sheets` | no: a sheet a request, eight a document at most | yes | no | `ocr-documents` |
| `book-image-check` | yes | no: vision | no | `ingest-books` |
| `comic-page-check` | yes | no: vision | no | `convert-comics` |
| `comic-ads` | yes | no: vision | no | `convert-comics` |
| `fragment-classify` | one request of up to 200 fragments | no | yes | no |
| `chapters`, `chapters-instructed` | no | yes, a transcript's windows | no | no |
| `error-triage` | one request of up to 12 errors | no | no | no |
| `curated-lists` | one request of up to 120 logged reasons | no | no | no |
| `ambiguous-editions` | one request per ambiguous folder, per film whose cuts are compared, and per named film holding files whose words stray past its name | no | no | no |
| `audio-content` | no | no | no | `concat-audio`, `convert-audio` |
| `cover-look` | no | no | no | `concat-audio`, `convert-audio`, `read-library` |
| `contents-search` | one request per work of a collection | no | no | `concat-audio`, `convert-audio`, `generate-chapters` |
| `chapter-titles` | two requests per list, and one per 30 chapters that are only numbered in a recording | no | no | `concat-audio`, `convert-audio`, `convert-comics`, `generate-chapters` |
| `book-tags` | no | no | no | `concat-audio` |
| `music-search` | no | no | no | `concat-audio` |
| `comic-pdf-judge` | no | no | no | `convert-comics`, `content-census` |
| `chapterdb-choose` | no | no | no | no |
| `video-profile` | no | no | no | no |
| `podcast-ads` | no | no | no | no |
| `book-language` | no | no | no | no |
| `film-year` | no | no | no | no |
| `paper-read`, `paper-identify` | no | yes, a folder's PDFs | no | no |
| `film-identify` | no | no | no | no |
| `track-role` | no | no | no | no |
| `commentary-judge` | no | no | no | no |
| `speaker-names` | no | no | no | `transcribe-audio`, `ingest-movies`, `ingest-series` |
| `episode-seam` | no | no | no | no |
| `episode-names` | no | no | no | no |

Why some do not send parallel requests:

- **`book-image-check`, `comic-page-check`, `comic-ads`, `document-ads`**: whole pictures fill a vision
  model's budget before its window. `subtitle-ocr`'s and `pdf-ocr`'s
  pictures are single lines, so they do.
- **`cover-search`, `gaps-check`, `letterboxd-match`**: through a harness,
  their subagents use the lanes.
- **`track-role`, `commentary-judge`** in `ingest-movies`: asked one film
  after another, beside the run's other steps.

## Sharing a server with an agent session

An interactive agent - OpenCode, or Claude Code on a local model - can use
the same model server as a medialib `-A` run at the same time, for example
while it drives that run. Both then share one server, and nothing on the
medialib side knows about the agent's requests:

- **Leave the agent some lanes.** `jobs` (`llmJobs`) counts only
  medialib's own requests, its subagents included (Subagents, above). Set
  it below the server's parallel slots so the interactive session keeps a
  few: `jobs` 12 on a server with 16 slots, say.
- **Mind the context per slot.** llama.cpp started with `--parallel N -c T`
  gives every slot T/N, the agent's included (The context window, above),
  and an agent session needs far more context than any medialib task.
  Builds of llama.cpp that list `--kv-unified` (`-kvu`) in
  `llama-server --help` can share one cache among all slots instead, so a
  long agent session and many short medialib requests fit together; use it
  where it is offered. vLLM shares one cache across requests already.
- **The model and the other GPU work take turns.** Whisper, the av1gpu image
  encoder (`convert-images`, `convert-comics`), NVENC, the upscaler and the
  grain filter ahead of a software encode (`convert-video`), paddle OCR of
  picture subtitles and scanned PDFs, and book narration
  (`read-library`) each take the card in turn with the model
  ([`gpu`](../medialib/lib/gpu.py)), across every medialib command running
  on the machine. Work that fits in what the model leaves free runs beside it
  without unloading it, as does everything where `llmVramGB` says both fit.
- **Another medialib command's model is left alone.** A command that wants the
  GPU for such work waits until every other medialib command that has asked
  the model there has ended, however long that takes, and says which it waits
  for. Two commands that both want the GPU for work do not wait for each other
  that way: their work takes turns, and the model is loaded again after it.
- **GPU work unloads the agent's model.** For the turn of work that does not
  fit beside it, the model goes even if the agent loaded it: a switcher in
  llama-swap's manner (`/health` naming the `current` model, and
  `POST /unload`) or Ollama is asked to unload it, and loads it again for the
  next request. A request the agent has running is never cut off: the work
  waits for it, up to ten minutes, and then makes do with the memory left. A
  server that cannot unload - vLLM, llama.cpp - is stopped if a medialib run
  started it, and started again when next asked for; one you started yourself
  is left, and the work gets less of the card. An agent that asks while the
  work runs makes the server load the model beside it, and one of the two may
  run out of memory.
- **The model goes when the run ends**, if the run's requests are what loaded
  it and no other medialib run is using it. One that was loaded before the
  run's first request stays. Servers the run started are stopped. This also
  holds for a run that is killed or whose terminal is closed: a small process
  that outlives it does the unloading, within seconds.
- **Everyone gets slower.** More requests at once means fewer tokens a
  second for each, so the interactive session slows down while a run is
  busy, and the run slows down while the agent thinks.
