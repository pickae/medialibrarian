"""convert-video's encodes on the card take their turn there.

An NVENC encode, and one through the upscaler, run in the GPU's turn for
their kind (:mod:`medialib.lib.gpu`), so a language model is not loaded onto
the card under them; a software encode waits for nothing - unless its grain
filter runs on the card, which is a job of its own kind and takes its turn
like any other.
"""

import contextlib
import sys

import pytest

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_encode as encode
from medialib.cli import convert_video_hdr as hdr
from medialib.lib import gpu

pytestmark = pytest.mark.stubbed

_NVENC = "-c:v hevc_nvenc -preset p7"
_SOFTWARE = "-c:v libsvtav1 -preset 4"


def _settings(upscale="", to_hdr10=False):
    return rules.Settings(upscale_size=upscale, dolby_vision_to_hdr10=to_hdr10)


@pytest.mark.parametrize("upscale, args, job", [
    ("", _SOFTWARE, None),
    ("", _NVENC, (gpu.NVENC, encode.NVENC_MIB)),
    ("3840x2160", _SOFTWARE, (gpu.UPSCALE, encode.UPSCALE_MIB)),
    ("3840x2160", _NVENC, (gpu.UPSCALE, encode.UPSCALE_MIB + encode.NVENC_MIB)),
])
def test_the_job_is_what_runs_on_the_card(upscale, args, job):
    assert encode.card_job(_settings(upscale), args) == job


def test_the_grain_filter_takes_its_share_of_the_card():
    settings = rules.Settings(scrub_binary="/bin/scrub", grain_level="20")
    assert encode.card_job(settings, _NVENC) == (
        gpu.NVENC, encode.NVENC_MIB + encode.SCRUB_MIB)


def test_a_software_encode_that_scrubs_is_a_job_on_the_card():
    """The filter is the only thing of that encode on the card, so it is
    waited for by free memory like any other job."""
    settings = rules.Settings(scrub_binary="/bin/scrub", grain_level="20")
    assert encode.card_job(settings, _SOFTWARE) == (gpu.SCRUB,
                                                    encode.SCRUB_MIB)


def test_decoding_beside_the_encode_takes_its_share_of_the_card():
    assert encode.card_job(rules.Settings(nvdec=True), _NVENC) == (
        gpu.NVENC, encode.NVENC_MIB + encode.NVDEC_MIB)


def test_converting_dolby_vision_to_hdr10_is_a_job_on_the_card():
    """libplacebo runs on it whichever encoder follows."""
    settings = _settings(to_hdr10=True)
    assert encode.card_job(settings, _SOFTWARE) == (
        gpu.DOLBY_VISION, hdr.TO_HDR10_MIB)
    assert encode.card_job(settings, _NVENC) == (
        gpu.DOLBY_VISION, hdr.TO_HDR10_MIB + encode.NVENC_MIB)


@pytest.fixture
def turns(monkeypatch):
    taken = []

    @contextlib.contextmanager
    def card_turn(job, need, log):
        taken.append((job, need))
        yield
    monkeypatch.setattr(encode.modelserver, "card_turn", card_turn)
    return taken


_OK = [sys.executable, "-c", "pass"]


def test_an_encode_on_the_card_runs_in_its_turn(turns):
    assert encode.run_quiet_encode(_OK, card=(gpu.NVENC, 1024)) == 0
    assert turns == [(gpu.NVENC, 1024)]


def test_a_software_encode_takes_no_turn(turns):
    assert encode.run_quiet_encode(_OK) == 0
    assert turns == []


def test_a_run_stopped_while_it_waits_encodes_nothing(monkeypatch):
    def aborted(job, need, log):
        raise gpu.TurnAborted(job)
    monkeypatch.setattr(encode.modelserver, "card_turn", aborted)
    ran = []
    monkeypatch.setattr(encode.pausecontrol, "run_pausable",
                        lambda *a, **k: ran.append(a) or 0)
    assert encode.run_quiet_encode(_OK, card=(gpu.NVENC, 1024)) == 130
    assert ran == []
