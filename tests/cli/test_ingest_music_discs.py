"""ingest-music's disc images: an audio CD's raw image and an SACD's .iso,
found in a download, ripped beside themselves, and kept out of the copy."""

import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from medialib.cli import ingest_discs
from medialib.cli import ingest_music as im
from medialib.cli import ingest_music_discs as musicdiscs
from medialib.lib import cdimages, discimages

SECTOR = cdimages.SECTOR_BYTES
FRAMES = cdimages.FRAMES_PER_SECOND


def _sacd(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.seek(510 * 2048)
        handle.write(b"SACDMTOC" + b"\0" * 64)
    return path


def _cd(folder, stem="Quiet Harbour", seconds=(2, 3), data_first=False,
        kind="BINARY", audio=None):
    """A raw CD image and its cue sheet: tracks of ``seconds`` each, a data
    track of a second ahead of them where asked. Answers the audio's
    bytes, little-endian, as the rip should hold them."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = ['TITLE "%s"' % stem, 'FILE "%s.bin" %s' % (stem, kind)]
    body = b""
    number = 1
    if data_first:
        lines += ["  TRACK 01 MODE1/2352", "    INDEX 01 00:00:00"]
        body += b"\xa5" * FRAMES * SECTOR
        number = 2
    wanted = b""
    for index, length in enumerate(seconds):
        start = len(body) // SECTOR
        lines += ["  TRACK %02d AUDIO" % number,
                  '    TITLE "Song %d"' % (index + 1),
                  "    INDEX 01 %02d:%02d:%02d" % (
                      start // FRAMES // 60, start // FRAMES % 60,
                      start % FRAMES)]
        samples = bytes((index * 7 + offset) % 251 for offset in range(512))
        chunk = (samples * (length * FRAMES * SECTOR // len(samples) + 1))[
            :length * FRAMES * SECTOR]
        wanted += chunk
        body += chunk if kind == "BINARY" else bytes(
            chunk[position ^ 1] for position in range(len(chunk)))
        number += 1
    (folder / (stem + ".bin")).write_bytes(body)
    (folder / (stem + ".cue")).write_text("\n".join(lines) + "\n")
    return wanted


class Counters:
    def __init__(self):
        self.values = {}
        self.lines = []

    def bump(self, name, amount=1):
        self.values[name] = self.values.get(name, 0) + amount

    def progress(self, line):
        self.lines.append(line)

    note = progress

    def start_phase(self, *args, **kwargs):
        pass

    def end_phase(self):
        pass


def _state(root, sources=b""):
    record = root.parent / "ingestedSources"
    record.write_bytes(sources)
    return SimpleNamespace(download_dir=str(root), counters=Counters(),
                           skips=SimpleNamespace(record=lambda *a: None),
                           ingested_sources=str(record))


class TestImageKinds:
    def test_an_sacd_image_is_told_by_its_mark(self, tmp_path):
        assert discimages.is_sacd_image(str(_sacd(tmp_path / "a.iso")))
        plain = tmp_path / "b.iso"
        plain.write_bytes(b"\0" * 4096)
        assert not discimages.is_sacd_image(str(plain))
        assert not discimages.is_sacd_image(str(tmp_path / "missing.iso"))

    def test_raw_cd_images_are_told_by_their_extension(self):
        assert discimages.is_cd_image("Quiet Harbour.BIN")
        assert discimages.is_cd_image("disc.img")
        assert not discimages.is_cd_image("disc.iso")

    def test_the_video_ingests_pass_an_sacd_image_over(self, tmp_path):
        """makemkvcon cannot read one: it is ingest-music's."""
        _sacd(tmp_path / "Films" / "Quiet Harbour.iso")
        assert ingest_discs.find_discs(str(tmp_path / "Films")) == []


class TestFinding:
    def test_a_cd_image_is_found_with_where_its_rip_goes(self, tmp_path):
        _cd(tmp_path / "Album")
        found = musicdiscs.find(str(tmp_path))
        assert [(disc.cue, disc.images, disc.rip) for disc in found.cds] == [
            (os.path.join("Album", "Quiet Harbour.cue"),
             [os.path.join("Album", "Quiet Harbour.bin")],
             os.path.join("Album", "Quiet Harbour.flac"))]

    def test_a_wave_image_s_sheet_is_left_to_the_run(self, tmp_path):
        (tmp_path / "Album").mkdir()
        (tmp_path / "Album" / "disc.wav").write_bytes(b"")
        (tmp_path / "Album" / "disc.cue").write_text(
            'FILE "disc.wav" WAVE\n  TRACK 01 AUDIO\n    INDEX 01 00:00:00\n')
        found = musicdiscs.find(str(tmp_path))
        assert not found and not found.left

    def test_a_data_disc_is_left_as_it_is(self, tmp_path):
        (tmp_path / "Album").mkdir()
        (tmp_path / "Album" / "disc.bin").write_bytes(b"\0" * SECTOR * FRAMES)
        (tmp_path / "Album" / "disc.cue").write_text(
            'FILE "disc.bin" BINARY\n  TRACK 01 MODE1/2352\n'
            "    INDEX 01 00:00:00\n")
        found = musicdiscs.find(str(tmp_path))
        assert not found
        assert "data disc" in found.left[0][1]

    def test_an_sacd_alone_in_its_folder_is_ripped_into_it(self, tmp_path):
        _sacd(tmp_path / "Album" / "Quiet Harbour.iso")
        (tmp_path / "Album" / "cover.jpg").write_bytes(b"")
        found = musicdiscs.find(str(tmp_path))
        assert [(disc.image, disc.folder) for disc in found.sacds] == [
            (os.path.join("Album", "Quiet Harbour.iso"), "Album")]

    def test_sacds_sharing_a_folder_get_one_each(self, tmp_path):
        _sacd(tmp_path / "Set" / "Disc 1.iso")
        _sacd(tmp_path / "Set" / "Disc 2.iso")
        found = musicdiscs.find(str(tmp_path))
        assert [disc.folder for disc in found.sacds] == [
            os.path.join("Set", "Disc 1"), os.path.join("Set", "Disc 2")]

    def test_another_iso_is_left_and_said(self, tmp_path):
        (tmp_path / "Album").mkdir()
        (tmp_path / "Album" / "dvd-audio.iso").write_bytes(b"\0" * 4096)
        found = musicdiscs.find(str(tmp_path))
        assert not found
        assert found.left[0][0] == os.path.join("Album", "dvd-audio.iso")

    def test_a_refused_folder_s_discs_are_not_found(self, tmp_path):
        _cd(tmp_path / "Album")
        assert not musicdiscs.find(str(tmp_path), frozenset({"Album"}))

    def test_the_folders_holding_discs(self, tmp_path):
        _cd(tmp_path / "Album")
        _sacd(tmp_path / "Other" / "x.iso")
        assert musicdiscs.disc_folders(str(tmp_path)) == {"Album", "Other"}
        assert musicdiscs.has_sacd(str(tmp_path))


class TestTheCopy:
    def test_the_images_and_their_sheet_are_kept_out(self, tmp_path):
        _cd(tmp_path / "Album [Live]")
        _sacd(tmp_path / "Other" / "x.iso")
        found = musicdiscs.find(str(tmp_path))
        everywhere = musicdiscs.copy_excludes(found)
        assert "--exclude=/Album \\[Live]/Quiet Harbour.cue" in everywhere
        assert "--exclude=/Other/x.iso" in everywhere
        assert musicdiscs.copy_excludes(found, "Album [Live]") == [
            "--exclude=/Quiet Harbour.cue", "--exclude=/Quiet Harbour.bin"]

    def test_the_library_gets_the_rip_s_own_cue_sheet(self, tmp_path):
        _cd(tmp_path / "dl" / "Album", data_first=True)
        found = musicdiscs.find(str(tmp_path / "dl"))
        library = tmp_path / "lib"
        (library / "Album").mkdir(parents=True)
        (library / "Album" / "Quiet Harbour.flac").write_bytes(b"")

        def where(relative, extension):
            stem, old = os.path.splitext(relative)
            return str(library / (stem + ("." + extension if extension
                                          else old)))

        assert musicdiscs.write_library_cues(found, where) == 1
        text = (library / "Album" / "Quiet Harbour.cue").read_text()
        assert 'FILE "Quiet Harbour.flac" WAVE' in text
        assert "MODE1" not in text
        assert "  TRACK 01 AUDIO\n" in text
        # Once there, it is not written again.
        assert musicdiscs.write_library_cues(found, where) == 0


class TestRipping:
    def test_a_rip_beside_the_image_is_not_made_again(self, tmp_path):
        root = tmp_path / "dl"
        _cd(root / "Album")
        (root / "Album" / "Quiet Harbour.flac").write_bytes(b"")
        state = _state(root)
        musicdiscs.rip(state, musicdiscs.find(str(root)), lambda rel: False)
        assert state.counters.values == {"discsUpToDate": 1}

    def test_a_rip_the_library_holds_is_not_made_again(self, tmp_path):
        root = tmp_path / "dl"
        _cd(root / "Album")
        state = _state(root)
        rip = os.path.join("Album", "Quiet Harbour.flac")
        musicdiscs.rip(state, musicdiscs.find(str(root)),
                       lambda relative: relative == rip)
        assert state.counters.values == {"discsUpToDate": 1}
        assert not (root / rip).exists()

    def test_an_sacd_the_library_holds_is_not_ripped_again(self, tmp_path):
        root = tmp_path / "dl"
        _sacd(root / "Album" / "x.iso")
        state = _state(root, os.path.join("Album", "01 - Song.dsf").encode()
                       + b"\0")
        musicdiscs.rip(state, musicdiscs.find(str(root)), lambda rel: False)
        assert state.counters.values == {"discsUpToDate": 1}

    def test_images_left_are_counted(self, tmp_path):
        root = tmp_path / "dl"
        (root / "Album").mkdir(parents=True)
        (root / "Album" / "x.iso").write_bytes(b"\0" * 4096)
        state = _state(root)
        musicdiscs.rip(state, musicdiscs.find(str(root)), lambda rel: False)
        assert state.counters.values == {"discsLeftOut": 1}

    def test_the_sacd_s_tracks_are_moved_in_dated_like_it(self, tmp_path,
                                                         monkeypatch):
        root = tmp_path / "dl"
        image = _sacd(root / "Album" / "x.iso")
        os.utime(image, (1_000_000_000, 1_000_000_000))
        seen = []

        def extract(argv, **kwargs):
            seen.append(argv)
            out = argv[argv.index("-o") + 1]
            album = os.path.join(out, "The Lanterns - Quiet Harbour")
            os.makedirs(album)
            for name in ("01 - First Light.dsf", "02 - Low Tide.dsf"):
                with open(os.path.join(album, name), "wb") as handle:
                    handle.write(b"DSD ")
            return SimpleNamespace(failure="")

        monkeypatch.setattr(musicdiscs.toolcapture, "run", extract)
        state = _state(root)
        musicdiscs.rip(state, musicdiscs.find(str(root)), lambda rel: False)
        assert state.counters.values == {"discsRipped": 1}
        assert seen[0][1:4] == ["-2", "-s", "-c"]
        assert sorted(os.listdir(root / "Album")) == [
            "01 - First Light.dsf", "02 - Low Tide.dsf", "x.iso"]
        assert os.path.getmtime(root / "Album" / "02 - Low Tide.dsf") \
            == 1_000_000_000


@pytest.mark.media
@pytest.mark.skipif(shutil.which("ffmpeg") is None
                    or shutil.which("ffprobe") is None,
                    reason="the rip needs a real ffmpeg and ffprobe")
class TestTheRealRip:
    def _decoded(self, flac):
        return subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(flac), "-f", "s16le", "-"],
            check=True, capture_output=True).stdout

    @pytest.mark.parametrize("kind", ["BINARY", "MOTOROLA"])
    def test_the_rip_holds_the_audio_and_none_of_the_data(self, tmp_path,
                                                          kind):
        root = tmp_path / "dl"
        wanted = _cd(root / "Album", data_first=True, kind=kind)
        state = _state(root)
        musicdiscs.rip(state, musicdiscs.find(str(root)), lambda rel: False)
        assert state.counters.values == {"discsRipped": 1}
        rip = root / "Album" / "Quiet Harbour.flac"
        assert self._decoded(rip) == wanted
        # The image itself is left as it was.
        assert (root / "Album" / "Quiet Harbour.bin").stat().st_size \
            == len(wanted) + FRAMES * SECTOR


class TestTheEncoderTakesDsd:
    @pytest.mark.parametrize("codec", ["dsd_lsbf_planar", "dsd_msbf"])
    def test_dsd_is_lossless(self, codec):
        assert im.is_lossless_codec(codec) is True
        assert im.is_dsd_codec(codec) is True

    def test_an_sacd_s_rips_are_queued_for_the_encoder(self):
        assert im._is_lossless_source("01 - First Light.dsf")
        assert im._is_lossless_source("01 - First Light.DFF")
        assert not im._is_lossless_source("disc.bin")
