"""The white box for medialib/lib/imageattachments.py.

Which attachments count as images, the one mkvpropedit call that deletes them,
the quiet path for a file with none, and the re-read that decides between the
log line and the warning. One case runs the real mkvtoolnix on a file it
builds itself.
"""

import json
import shutil
import subprocess

import pytest

from medialib.lib import imageattachments


class _Done:
    def __init__(self, stdout=b""):
        self.returncode = 0
        self.stdout = stdout


def _identify(*types):
    return json.dumps({"attachments": [
        {"id": index + 1, "file_name": "file%d" % index, "content_type": kind}
        for index, kind in enumerate(types)]}).encode()


class _Run:
    """mkvmerge -J answers from a list, one answer per call; every other
    command is recorded and does nothing."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, argv, **_kwargs):
        self.calls.append(list(argv))
        if argv[0] == "mkvmerge":
            return _Done(self.answers.pop(0))
        return _Done()


@pytest.mark.pure
class TestImageTypes:

    def test_only_images_each_type_once(self):
        run = _Run(_identify("image/jpeg", "application/x-truetype-font",
                             "IMAGE/PNG", "image/jpeg", "text/plain"))
        assert imageattachments.image_types("f.mkv", run=run) == [
            "image/jpeg", "image/png"]

    @pytest.mark.parametrize("stdout", [b"", b"not json", b"[]",
                                        json.dumps({"errors": ["x"]}).encode()])
    def test_an_unreadable_answer_is_no_image(self, stdout):
        assert imageattachments.image_types("f.mkv", run=_Run(stdout)) == []

    def test_a_missing_mkvmerge_is_no_image(self):
        def run(argv, **_kwargs):
            raise OSError("not installed")
        assert imageattachments.image_types("f.mkv", run=run) == []


@pytest.mark.pure
class TestDropImageAttachments:

    def test_a_file_without_images_is_left_alone_quietly(self):
        run = _Run(_identify("application/x-truetype-font"))
        logs = []
        assert imageattachments.drop_image_attachments(
            "f.mkv", log=logs.append, run=run) == 0
        assert logs == []
        assert [call[0] for call in run.calls] == ["mkvmerge"]

    def test_every_image_type_goes_in_one_call(self):
        run = _Run(_identify("image/jpeg", "text/plain", "image/png"),
                   _identify("text/plain"))
        logs = []
        assert imageattachments.drop_image_attachments(
            "f.mkv", report_as="Film (2020).mkv", log=logs.append,
            run=run) == 0
        assert run.calls[1] == ["mkvpropedit", "--quiet", "f.mkv",
                                "--delete-attachment", "mime-type:image/jpeg",
                                "--delete-attachment", "mime-type:image/png"]
        assert len(logs) == 1
        assert "image/jpeg, image/png" in logs[0]
        assert logs[0].endswith("Film (2020).mkv")

    def test_an_image_still_there_is_a_warning(self):
        run = _Run(_identify("image/jpeg"), _identify("image/jpeg"))
        logs = []
        assert imageattachments.drop_image_attachments(
            "f.mkv", log=logs.append, run=run) == 1
        assert logs == ["  WARNING: could not delete the attached image "
                        "(image/jpeg): f.mkv"]


@pytest.mark.stubbed
@pytest.mark.skipif(shutil.which("mkvmerge") is None
                    or shutil.which("mkvpropedit") is None,
                    reason="needs mkvtoolnix")
def test_the_real_tools_keep_the_other_attachments(tmp_path):
    srt = tmp_path / "a.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n")
    cover = tmp_path / "cover.jpg"
    cover.write_bytes(b"\xff\xd8\xff\xe0not really a jpeg")
    notes = tmp_path / "notes.txt"
    notes.write_text("kept")
    film = tmp_path / "film.mkv"
    subprocess.run(["mkvmerge", "--quiet", "-o", str(film),
                    "--attachment-mime-type", "image/jpeg",
                    "--attach-file", str(cover),
                    "--attachment-mime-type", "text/plain",
                    "--attach-file", str(notes), str(srt)], check=True)

    logs = []
    assert imageattachments.drop_image_attachments(str(film),
                                                   log=logs.append) == 0
    left = json.loads(subprocess.run(["mkvmerge", "-J", str(film)],
                                     capture_output=True).stdout)
    assert [a["file_name"] for a in left["attachments"]] == ["notes.txt"]
    assert "Deleted the attached image (image/jpeg)" in logs[0]
