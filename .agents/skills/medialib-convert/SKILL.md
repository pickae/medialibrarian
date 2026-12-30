---
name: medialib-convert
description: Use when the user asks to shrink, re-encode, transcode or convert videos, audiobooks and spoken audio, photos or comics, to make scanned documents searchable or recreate them in LaTeX, HTML or EPUB, to join a folder of audio files into one audiobook, or to turn e-books into audiobooks. Each writes a new tree beside the input.
---

# Converting media with medialib

Doc paths are relative to the medialib repository root. Flags and defaults come
from the command's `-h`; read it before choosing options.

| Command | Use when | Read |
| --- | --- | --- |
| `convert-video` | videos are to be re-encoded into a smaller, uniform library | docs/commands/convert-video.md, `-h` |
| `convert-audio` | spoken-word audio is to be made small, keeping chapters and covers | docs/commands/convert-audio.md, `-h` |
| `concat-audio` | each subfolder of audio files is to become one audiobook file | docs/commands/concat-audio.md, `-h` |
| `convert-and-concat` | both of the above in one go, from folders or archives | docs/commands/convert-and-concat.md, `-h` |
| `convert-images` | images are to be converted to AVIF, WebP, JPEG XL or JPEG | docs/commands/convert-images.md, `-h` |
| `convert-comics` | comic archives and comic PDFs are to be recompressed, or comics packed/updated losslessly with `-O` | docs/commands/convert-comics.md, `-h` |
| `ocr-document` | scanned PDFs, page images or archives of them are to become searchable PDFs, or LaTeX projects, HTML pages or EPUB 3 books (`-l`), specks removed, two pages on one sheet split and crooked ones turned straight, and on request the margins hidden (`-c`); or ad pages are to be taken out of PDFs (`-A -O ads`) | docs/commands/ocr-document.md, `-h` |
| `read-library` | e-books are to be read aloud into audiobooks | docs/commands/read-library.md, `-h` |

## Before a run

- Pick an output folder outside the input; one inside it is refused
  (docs/file-safety.md#the-output-folder-must-not-sit-inside-the-input).
- Some of these still change the input, or do with certain options: read the
  "Input" row of the doc's table, and ask before an option that changes it.
- These runs load the machine fully. If the user needs it meanwhile, see
  docs/file-safety.md#how-wide-a-run-goes.

## Running commands

- What is in the output already is skipped. To have it made again and replaced,
  ask the user, then pass `-R output`
  (docs/commands/generate-chapters.md#making-them-again--r).
- Pass `-A` only when the user asks for language-model help
  (docs/models.md#asking-for-it--a).
- A run can take minutes to hours, longer with `-A` or on a large tree. Start
  long runs in the background, or with the shell tool's longest timeout, and
  check on their output instead of waiting in one blocking call that times out
  (stopping one: docs/file-safety.md#stopping-a-run).
- When you run on the same local model server medialib's `-A` uses, you share
  its slots: docs/models.md#sharing-a-server-with-an-agent-session.
