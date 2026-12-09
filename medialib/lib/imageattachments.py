"""Image attachments - cover art and thumbnails - taken out of a Matroska
file in place.

FFmpeg-based demuxers present an attached image as a second video stream (an
"attached pic"), and some players give up on direct play when they find one:
the Plex app on Android TV falls back to a transcode, which loses Dolby Vision
and passes no Atmos. The media server draws its own artwork, so the image
gives nothing back. Fonts and the other attachments subtitles or tools read
are kept.

Deleting an attachment is a header edit by ``mkvpropedit``, not a remux, so it
runs on every file whatever else is or is not done to it. Every command runs
through a fakeable ``run``, the same shape as :mod:`medialib.lib.dolbyvision`.
"""

import json
import subprocess

from medialib.lib import dolbyvision, filmrecord, runlog


def image_types(path, run=dolbyvision._subprocess_run):
    """The distinct MIME types of <path>'s image attachments, in the order the
    file lists them; [] for a file with none, or one mkvmerge cannot read."""
    try:
        done = run(["mkvmerge", "-J", path], stdin=subprocess.DEVNULL,
                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        return []
    try:
        attachments = json.loads(done.stdout or b"{}").get("attachments")
    except (ValueError, AttributeError):
        return []
    found = []
    for attachment in attachments or ():
        kind = str((attachment or {}).get("content_type") or "").lower()
        if kind.startswith("image/") and kind not in found:
            found.append(kind)
    return found


def drop_image_attachments(path, report_as=None, log=runlog.log,
                           run=dolbyvision._subprocess_run):
    """Delete every image attachment of the Matroska file at <path>.

    Quiet for a file with none, which is nearly every file. The result is
    checked by reading the attachments again. Returns non-zero only when a
    deletion was attempted and an image is still there, which is a warning
    rather than a reason to reject the file."""
    name = report_as or path
    kinds = image_types(path, run=run)
    if not kinds:
        return 0
    argv = ["mkvpropedit", "--quiet", path]
    for kind in kinds:
        argv += ["--delete-attachment", "mime-type:" + kind]
    try:
        run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
    except OSError:
        pass
    filmrecord.forget(path)
    left = image_types(path, run=run)
    if left:
        log("  WARNING: could not delete the attached image (%s): %s"
            % (", ".join(left), name))
        return 1
    log("  Deleted the attached image (%s): players that read it as a second "
        "video stream drop direct play: %s" % (", ".join(kinds), name))
    return 0
