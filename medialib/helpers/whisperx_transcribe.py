# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["whisperx"]
# ///
"""WhisperX, run with the CUDA libraries its ctranslate2 was built against and
the diarization token taken from the settings rather than the command line.

    whisperx_transcribe.py <whisperx's own arguments>
    whisperx_transcribe.py --installed      exit 0 if this environment is whole

WhisperX transcribes with the same faster-whisper models whisper-ctranslate2
does, then aligns every word against the audio with a phoneme model and - with
``--diarize`` - tells the speakers apart with pyannote, assigning each WORD to
the speaker heard over it rather than each segment. It writes every line it
can name a speaker for as ``[SPEAKER_00]: ...``.

pyannote's diarization model is gated on Hugging Face: it is fetched with a
token whose account accepted the model's conditions. The token is read from
the ``huggingFaceToken`` setting, which the caller's environment already
carries, and handed on as ``HF_TOKEN`` - never on the command line, where a
failed run's kept argv would print it into the error log.

WhisperX supports no Python past 3.13: on a newer one pip falls back to an old
release whose pinned ctranslate2 has no wheel, and the install fails. The
caller therefore starts this helper with ``pipx run --python 3.13``.

torch brings NVIDIA's cuBLAS wheel with it; it is loaded before ctranslate2
asks for it by name, for the same reason whisper_transcribe.py loads it.
"""

import ctypes
import glob
import importlib.metadata
import os
import sys

if sys.argv[1:] == ["--installed"]:
    # pip installs a package after everything it depends on, so WhisperX being
    # there says the rest is.
    try:
        importlib.metadata.version("whisperx")
    except importlib.metadata.PackageNotFoundError:
        sys.exit(1)
    sys.exit(0)


def _load_cublas():
    try:
        import nvidia.cublas
    except ImportError:
        return
    for folder in nvidia.cublas.__path__:
        # the Lt library first: the other one needs it
        for name in ("libcublasLt.so.*", "libcublas.so.*"):
            for path in glob.glob(os.path.join(folder, "lib", name)):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


_load_cublas()

token = os.environ.get("huggingFaceToken", "").strip()
if token:
    os.environ["HF_TOKEN"] = token

from whisperx.__main__ import cli  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "whisperx"
    sys.exit(cli())
