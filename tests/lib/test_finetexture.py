"""How much noise is taken out of a film before it is encoded."""

from __future__ import annotations

import subprocess

import pytest

from medialib.lib import finetexture
from medialib.lib.finetexture import Removal

UHD = (3840, 2160)


class TestRemoval:
    def test_a_clean_film_gets_little_removed_and_a_softer_level(self):
        assert finetexture.removal(23, 5.0) == Removal(4, 4)
        assert finetexture.removal(23, 7.0) == Removal(4, 4)

    def test_a_grainy_film_is_left_as_measured(self):
        assert finetexture.removal(35, 13.0) == Removal(35, 0)
        assert finetexture.removal(35, 30.0) == Removal(35, 0)

    def test_between_them_it_goes_by_degrees(self):
        assert finetexture.removal(25, 10.0) == Removal(10, 2)
        found = [finetexture.removal(25, 7 + step / 4) for step in range(25)]
        assert found == sorted(found, key=lambda one: (one.level, -one.softer))

    def test_little_noise_is_not_paid_for_with_quality(self):
        assert finetexture.removal(5, 3.0) == Removal(4, 0)
        assert finetexture.removal(9, 3.0) == Removal(4, 2)
        assert finetexture.removal(14, 3.0) == Removal(4, 4)

    @pytest.mark.parametrize("level", [0, 1, 4])
    def test_what_is_weak_already_stays(self, level):
        assert finetexture.removal(level, 1.0) == Removal(level, 0)


class TestCost:
    @pytest.fixture
    def encoder(self, monkeypatch):
        """ffmpeg as one that answers each place with a file of so many bytes."""
        said = {"sizes": [], "calls": []}

        def run(argv, **_kwargs):
            said["calls"].append(argv)
            size = said["sizes"][len(said["calls"]) - 1]
            return subprocess.CompletedProcess(argv, int(size < 0),
                                               b"x" * max(0, size))

        monkeypatch.setattr(finetexture.subprocess, "run", run)
        monkeypatch.setattr(finetexture, "PLACES", (0.1, 0.3, 0.5, 0.7, 0.9))
        return said

    def test_the_median_place_speaks_for_the_film(self, encoder):
        encoder["sizes"] = [100_000, 5_000_000, 1_000_000, 900_000, 2_000_000]
        assert finetexture.cost("film.mkv", 6000, *UHD) == pytest.approx(8.0)

    def test_a_smaller_frame_counts_for_what_it_would_take_at_2160p(self, encoder):
        encoder["sizes"] = [1_000_000] * 5
        assert finetexture.cost("film.mkv", 6000, 3840, 1080) == pytest.approx(16.0)

    def test_places_that_fail_are_passed_over(self, encoder):
        encoder["sizes"] = [-1, 1_000_000, -1, 1_000_000, 1_000_000]
        assert finetexture.cost("film.mkv", 6000, *UHD) == pytest.approx(8.0)

    def test_two_places_are_too_few(self, encoder):
        encoder["sizes"] = [-1, 1_000_000, -1, 1_000_000, -1]
        assert finetexture.cost("film.mkv", 6000, *UHD) is None

    def test_a_film_of_unknown_length_is_not_measured(self, encoder):
        assert finetexture.cost("film.mkv", 0, *UHD) is None
        assert encoder["calls"] == []

    def test_the_picture_goes_through_the_encodes_own_build_and_filter(
            self, encoder):
        encoder["sizes"] = [1000] * 5
        finetexture.cost("film.mkv", 1000, *UHD, binary="/opt/x/ffmpeg",
                         decode=["-hwaccel", "vaapi"], first="bwdif")
        argv = encoder["calls"][0]
        assert argv[0] == "/opt/x/ffmpeg"
        assert argv.index("-hwaccel") < argv.index("-i")
        assert argv[argv.index("-vf") + 1] == "bwdif,format=yuv420p10le"
        assert "film-grain" not in " ".join(argv)

    def test_nothing_is_encoded_once_the_run_is_stopped(self, encoder,
                                                        monkeypatch):
        monkeypatch.setattr(finetexture.safety, "abort_requested", lambda: True)
        assert finetexture.cost("film.mkv", 6000, *UHD) is None
        assert encoder["calls"] == []

    def test_hardware_decode_failure_falls_back_to_cpu(self, monkeypatch):
        seen = []

        def run(argv, **_kwargs):
            seen.append(list(argv))
            if "-hwaccel" in argv:
                return subprocess.CompletedProcess(argv, 1, b"")
            return subprocess.CompletedProcess(argv, 0, b"x" * 1000)

        monkeypatch.setattr(finetexture.subprocess, "run", run)
        assert finetexture._bits("film.mkv", 10.0, "ffmpeg",
                                 ["-hwaccel", "cuda"], "") == 8000.0
        assert len(seen) == 2
        assert "-hwaccel" in seen[0] and "-hwaccel" not in seen[1]

    def test_high_fps_normalizes_by_encoded_duration(self, encoder):
        encoder["sizes"] = [1_000_000] * 5
        # 24 frames at 60 fps is 0.4 s, so 1 MB is 20 Mbit/s, not 8 Mbit/s.
        assert finetexture.cost("film.mkv", 6000, *UHD, fps=60.0) == pytest.approx(20.0)

    def test_partial_ivf_excerpt_normalizes_by_actual_frames(self, monkeypatch):
        header = b"DKIF" + (0).to_bytes(2, "little") + (32).to_bytes(2, "little") + b"\x00" * 24
        frame = (100).to_bytes(4, "little") + b"\x00" * 8 + b"x" * 100
        ivf = header + frame * 12  # 12 frames = 0.5 s at 24 fps

        def run(argv, **_kwargs):
            return subprocess.CompletedProcess(argv, 0, ivf)

        monkeypatch.setattr(finetexture.subprocess, "run", run)
        bits_per_sec = finetexture._bits("film.mkv", 10.0, "ffmpeg", (), "", fps=24.0)
        assert bits_per_sec == pytest.approx(8.0 * len(ivf) / 0.5)

    def test_hardware_decode_timeout_falls_back_to_cpu(self, monkeypatch):
        seen = []

        def run(argv, **kwargs):
            seen.append((list(argv), kwargs.get("timeout")))
            if "-hwaccel" in argv:
                raise subprocess.TimeoutExpired(argv, kwargs.get("timeout", 60))
            return subprocess.CompletedProcess(argv, 0, b"x" * 1000)

        monkeypatch.setattr(finetexture.subprocess, "run", run)
        assert finetexture._bits("film.mkv", 10.0, "ffmpeg",
                                 ["-hwaccel", "cuda"], "", timeout=5.0) == 8000.0
        assert len(seen) == 2
        assert seen[0][1] == 5.0 and seen[1][1] == 5.0
        assert "-hwaccel" in seen[0][0] and "-hwaccel" not in seen[1][0]
