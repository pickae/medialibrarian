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
        from tests.lib.test_isofiles import image
        image(tmp_path / "Album" / "concert.iso",
              {"VIDEO_TS/VTS_01_1.VOB": b"\0" * 4096})
        found = musicdiscs.find(str(tmp_path))
        assert not found
        assert found.left[0][0] == os.path.join("Album", "concert.iso")

    def test_a_refused_folder_s_discs_are_not_found(self, tmp_path):
        _cd(tmp_path / "Album")
        assert not musicdiscs.find(str(tmp_path), frozenset({"Album"}))

    def test_the_folders_holding_discs(self, tmp_path):
        _cd(tmp_path / "Album")
        _sacd(tmp_path / "Other" / "x.iso")
        assert musicdiscs.disc_folders(str(tmp_path)) == {"Album", "Other"}
        assert musicdiscs.tools_needed(musicdiscs.find(str(tmp_path))) == [
            musicdiscs.SACD_TOOL]

    def test_an_sacd_s_rerun_finds_its_tracks_where_they_went(self,
                                                             tmp_path):
        """Its own tracks beside it do not make the folder another album's,
        so the rerun looks where the first run ripped to."""
        _sacd(tmp_path / "Album" / "Quiet Harbour.iso")
        (tmp_path / "Album" / "01 - First Light.dsf").write_bytes(b"")
        found = musicdiscs.find(str(tmp_path))
        assert found.sacds[0].folder == "Album"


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
        from tests.lib.test_isofiles import image
        image(root / "Album" / "x.iso", {"VIDEO_TS/VTS_01_1.VOB": b"\0"})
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


# --- DVD-Audio and Blu-ray ------------------------------------------------------

def _aob_folder(folder, sets=((1, 1),)):
    """A DVD-Audio disc folder: AUDIO_TS with the title sets' audio
    objects, each set's parts numbered from 1."""
    audio_ts = folder / "AUDIO_TS"
    audio_ts.mkdir(parents=True)
    (audio_ts / "AUDIO_TS.IFO").write_bytes(b"DVDAUDIO-AMG")
    for number, parts in sets:
        for part in range(1, parts + 1):
            (audio_ts / ("ATS_%02d_%d.AOB" % (number, part))).write_bytes(
                b"set%d part%d;" % (number, part))
    return folder


def _bd_folder(folder):
    (folder / "BDMV" / "STREAM").mkdir(parents=True)
    (folder / "BDMV" / "index.bdmv").write_bytes(b"INDX0200")
    (folder / "CERTIFICATE").mkdir()
    return folder


class TestFindingOtherDiscs:
    def test_a_dvd_audio_folder_is_found_and_its_structure_held(self,
                                                               tmp_path):
        _aob_folder(tmp_path / "Quiet Harbour")
        found = musicdiscs.find(str(tmp_path))
        disc = found.others[0]
        assert (disc.kind, disc.path, disc.folder, disc.rip) == (
            "dvd-audio", "Quiet Harbour", True,
            os.path.join("Quiet Harbour", "Quiet Harbour.flac"))
        assert found.held == {os.path.join("Quiet Harbour", "AUDIO_TS")}

    def test_a_bluray_folder_is_found_and_its_structure_held(self, tmp_path):
        _bd_folder(tmp_path / "Quiet Harbour")
        found = musicdiscs.find(str(tmp_path))
        assert [disc.kind for disc in found.others] == ["bluray"]
        assert found.held == {os.path.join("Quiet Harbour", "BDMV"),
                              os.path.join("Quiet Harbour", "CERTIFICATE")}
        assert musicdiscs.tools_needed(found) == [ingest_discs.TOOL]

    def test_a_dvd_audio_image_is_told_by_its_audio_ts(self, tmp_path):
        from tests.lib.test_isofiles import image
        (tmp_path / "Album").mkdir()
        image(tmp_path / "Album" / "Quiet Harbour.iso",
              {"AUDIO_TS/ATS_01_1.AOB": b"\0" * 4096})
        found = musicdiscs.find(str(tmp_path))
        disc = found.others[0]
        assert (disc.kind, disc.folder, disc.rip, disc.tracks) == (
            "dvd-audio", False, os.path.join("Album", "Quiet Harbour.flac"),
            "Album")
        assert musicdiscs.tools_needed(found) == []
        assert "--exclude=/Album/Quiet Harbour.iso" in \
            musicdiscs.copy_excludes(found)

    def test_a_dvd_video_image_is_left(self, tmp_path):
        from tests.lib.test_isofiles import image
        (tmp_path / "Album").mkdir()
        image(tmp_path / "Album" / "Concert.iso",
              {"VIDEO_TS/VTS_01_1.VOB": b"\0" * 4096})
        found = musicdiscs.find(str(tmp_path))
        assert not found
        assert "DVD-Video" in found.left[0][1]

    def test_an_image_without_iso_9660_is_taken_for_a_bluray(self, tmp_path):
        (tmp_path / "Album").mkdir()
        (tmp_path / "Album" / "Quiet Harbour.iso").write_bytes(b"\0" * 65536)
        found = musicdiscs.find(str(tmp_path))
        assert [disc.kind for disc in found.others] == ["bluray"]

    def test_the_folder_of_a_disc_folder_is_refused_when_kept(self,
                                                             tmp_path):
        _bd_folder(tmp_path / "Quiet Harbour")
        assert musicdiscs.disc_folders(str(tmp_path)) == {"Quiet Harbour"}


class TestTheBestStream:
    def test_stereo_lossless_is_chosen_over_more_channels(self):
        streams = [
            {"index": 1, "codec_name": "truehd", "channels": 6,
             "sample_rate": "96000"},
            {"index": 2, "codec_name": "pcm_s24le", "channels": 2,
             "sample_rate": "96000"},
            {"index": 3, "codec_name": "ac3", "channels": 2,
             "sample_rate": "48000"}]
        assert musicdiscs.best_stream(streams)["index"] == 2

    def test_the_higher_rate_wins_among_stereo(self):
        streams = [
            {"index": 1, "codec_name": "flac", "channels": 2,
             "sample_rate": "48000"},
            {"index": 2, "codec_name": "pcm_s24le", "channels": 2,
             "sample_rate": "192000"}]
        assert musicdiscs.best_stream(streams)["index"] == 2

    def test_dts_is_lossless_only_as_master_audio(self):
        core = {"index": 1, "codec_name": "dts", "profile": "DTS",
                "channels": 6}
        master = dict(core, index=2, profile="DTS-HD MA")
        assert musicdiscs.best_stream([core]) is None
        assert musicdiscs.best_stream([core, master])["index"] == 2


def _pcm_streams(path, extra=()):
    return [{"index": 0, "codec_name": "pcm_dvd", "channels": 2,
             "sample_rate": "96000"}]


class TestRippingDvdAudio:
    def test_the_best_mlp_title_set_is_joined_and_decoded(self, tmp_path,
                                                         monkeypatch):
        root = tmp_path / "dl"
        _aob_folder(root / "Quiet Harbour", sets=((1, 1), (2, 2)))
        found = musicdiscs.find(str(root))

        def streams(path, extra=()):
            channels = 6 if os.path.basename(path).startswith("ATS_01") else 2
            return [{"index": 0, "codec_name": "mlp", "channels": channels,
                     "sample_rate": "96000"}]

        decoded = []

        def to_flac(state, source, stream, made, label, fmt=()):
            with open(source, "rb") as handle:
                decoded.append(handle.read())
            with open(made, "wb") as handle:
                handle.write(b"fLaC")
            return True

        monkeypatch.setattr(musicdiscs, "_streams", streams)
        monkeypatch.setattr(musicdiscs, "_to_flac", to_flac)
        state = _state(root)
        musicdiscs.rip(state, found, lambda rel: False)
        assert state.counters.values == {"discsRipped": 1}
        assert decoded == [b"set2 part1;set2 part2;"]
        assert (root / "Quiet Harbour" / "Quiet Harbour.flac").exists()

    def test_a_pcm_disc_without_dvda2track_is_left_for_the_next_run(
            self, tmp_path, monkeypatch):
        root = tmp_path / "dl"
        _aob_folder(root / "Quiet Harbour")
        monkeypatch.setattr(musicdiscs, "_streams", _pcm_streams)
        monkeypatch.setattr(musicdiscs.shutil, "which", lambda name: None)
        state = _state(root)
        musicdiscs.rip(state, musicdiscs.find(str(root)), lambda rel: False)
        assert state.counters.values == {"discsFailed": 1}
        assert any("dvda2track" in line for line in state.counters.lines)

    def test_a_pcm_disc_is_ripped_a_track_a_file_by_dvda2track(
            self, tmp_path, monkeypatch):
        root = tmp_path / "dl"
        _aob_folder(root / "Quiet Harbour")
        monkeypatch.setattr(musicdiscs, "_streams", _pcm_streams)
        monkeypatch.setattr(musicdiscs.shutil, "which",
                            lambda name: "/usr/bin/dvda2track")
        seen = []

        def run(argv, **kwargs):
            seen.append(argv)
            out = argv[argv.index("-d") + 1]
            os.makedirs(out)
            for name in ("01 - First Light.flac", "02 - Low Tide.flac"):
                with open(os.path.join(out, name), "wb") as handle:
                    handle.write(b"fLaC")
            return SimpleNamespace(failure="")

        monkeypatch.setattr(musicdiscs.toolcapture, "run", run)
        state = _state(root)
        musicdiscs.rip(state, musicdiscs.find(str(root)), lambda rel: False)
        assert state.counters.values == {"discsRipped": 1}
        assert seen[0][1:3] == ["-A", str(root / "Quiet Harbour" /
                                          "AUDIO_TS")]
        assert "--no-musicbrainz" in seen[0]
        assert sorted(name for name in os.listdir(root / "Quiet Harbour")
                      if name.endswith(".flac")) == [
            "01 - First Light.flac", "02 - Low Tide.flac"]
        # The rerun finds them.
        again = _state(root)
        musicdiscs.rip(again, musicdiscs.find(str(root)), lambda rel: False)
        assert again.counters.values == {"discsUpToDate": 1}


class TestRippingBluray:
    def test_a_dvd_video_read_off_a_bluray_s_place_is_left(self, tmp_path,
                                                          monkeypatch):
        root = tmp_path / "dl"
        _bd_folder(root / "Quiet Harbour")
        monkeypatch.setattr(ingest_discs, "read_disc", lambda source:
                            discimages.Disc(kind="dvd", titles=[
                                discimages.Title(0, seconds=600)]))
        state = _state(root)
        musicdiscs.rip(state, musicdiscs.find(str(root)), lambda rel: False)
        assert state.counters.values == {"discsLeftOut": 1}


CHAPTERS = """;FFMETADATA1
[CHAPTER]
TIMEBASE=1/1000
START=0
END=31000
title=First Light
[CHAPTER]
TIMEBASE=1/1000
START=31000
END=62000
title=Low Tide
"""


@pytest.mark.media
@pytest.mark.skipif(shutil.which("ffmpeg") is None
                    or shutil.which("ffprobe") is None,
                    reason="the rip needs a real ffmpeg and ffprobe")
class TestTheRealBlurayRip:
    def test_the_stereo_stream_and_the_chapters_are_kept(self, tmp_path,
                                                         monkeypatch):
        root = tmp_path / "dl"
        _bd_folder(root / "Quiet Harbour")
        title = tmp_path / "title.mkv"
        chapters = tmp_path / "chapters.txt"
        chapters.write_text(CHAPTERS)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i", "sine=frequency=330:duration=62:"
                                  "sample_rate=48000",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=62:"
                                  "sample_rate=96000",
             "-i", str(chapters),
             "-filter_complex", "[0:a]pan=5.1|c0=c0|c1=c0|c2=c0|c3=c0|c4=c0"
                                "|c5=c0[six];[1:a]pan=stereo|c0=c0|c1=c0[two]",
             "-map", "[six]", "-map", "[two]", "-map_chapters", "2",
             "-c:a:0", "flac", "-c:a:1", "pcm_s24le", str(title)],
            check=True, stdin=subprocess.DEVNULL)
        monkeypatch.setattr(ingest_discs, "read_disc", lambda source:
                            discimages.Disc(kind="bluray", titles=[
                                discimages.Title(0, seconds=62, size=1 << 20)]))

        def rip_title(source, item, into):
            os.makedirs(into, exist_ok=True)
            made = os.path.join(into, "title_t00.mkv")
            shutil.copy(title, made)
            return made

        monkeypatch.setattr(ingest_discs, "rip_title", rip_title)
        state = _state(root)
        musicdiscs.rip(state, musicdiscs.find(str(root)), lambda rel: False)
        assert state.counters.values == {"discsRipped": 1}
        rip = root / "Quiet Harbour" / "Quiet Harbour.flac"
        probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries",
             "stream=sample_rate,channels", "-of", "csv=p=0", str(rip)],
            check=True, capture_output=True, text=True).stdout.strip()
        assert probe == "96000,2"
        cue = (root / "Quiet Harbour" / "Quiet Harbour.cue").read_text()
        assert 'FILE "Quiet Harbour.flac" WAVE' in cue
        assert 'TITLE "Low Tide"' in cue and "INDEX 01 00:31:00" in cue


def _mlp_streams(path, extra=()):
    return [{"index": 0, "codec_name": "mlp", "channels": 2,
             "sample_rate": "48000"}]


@pytest.mark.media
@pytest.mark.skipif(shutil.which("ffmpeg") is None
                    or shutil.which("ffprobe") is None,
                    reason="the cut needs a real ffmpeg and ffprobe")
class TestSplittingAnMlpDisc:
    def _decoded(self, monkeypatch, seconds):
        def to_flac(state, source, stream, made, label, fmt=()):
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                 "sine=frequency=440:duration=%d:sample_rate=48000"
                 % seconds, "-c:a", "flac", made],
                check=True, stdin=subprocess.DEVNULL)
            return True

        monkeypatch.setattr(musicdiscs, "_streams", _mlp_streams)
        monkeypatch.setattr(musicdiscs, "_to_flac", to_flac)

    def _length(self, path):
        return float(subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=nk=1:nw=1", str(path)],
            check=True, capture_output=True, text=True).stdout)

    def test_the_tracks_are_cut_at_the_ifo_s_marks(self, tmp_path,
                                                   monkeypatch):
        from tests.lib.test_dvdaudio import ats_ifo
        root = tmp_path / "dl"
        disc = _aob_folder(root / "Quiet Harbour")
        (disc / "AUDIO_TS" / "ATS_01_0.IFO").write_bytes(
            ats_ifo([[2.0, 4.0]]))
        self._decoded(monkeypatch, 6)
        state = _state(root)
        musicdiscs.rip(state, musicdiscs.find(str(root)), lambda rel: False)
        assert state.counters.values == {"discsRipped": 1}
        assert not (disc / "Quiet Harbour.flac").exists()
        assert abs(self._length(disc / "Track 01.flac") - 2.0) < 0.05
        assert abs(self._length(disc / "Track 02.flac") - 4.0) < 0.05
        again = _state(root)
        musicdiscs.rip(again, musicdiscs.find(str(root)), lambda rel: False)
        assert again.counters.values == {"discsUpToDate": 1}

    def test_a_table_that_does_not_fit_the_audio_keeps_it_whole(
            self, tmp_path, monkeypatch):
        from tests.lib.test_dvdaudio import ats_ifo
        root = tmp_path / "dl"
        disc = _aob_folder(root / "Quiet Harbour")
        (disc / "AUDIO_TS" / "ATS_01_0.IFO").write_bytes(
            ats_ifo([[20.0, 40.0]]))
        self._decoded(monkeypatch, 6)
        state = _state(root)
        musicdiscs.rip(state, musicdiscs.find(str(root)), lambda rel: False)
        assert state.counters.values == {"discsRipped": 1}
        assert (disc / "Quiet Harbour.flac").exists()
        assert not (disc / "Track 01.flac").exists()
        assert any("track table" in line for line in state.counters.lines)
