"""Same-speaker check for confirmations ("is the person saying yes the person who asked?").

A speaker-embedding model (sherpa-onnx SpeakerEmbeddingExtractor, e.g. 3D-Speaker CAM++)
maps speech to a vector; cosine similarity between the REQUEST utterance and the
CONFIRMATION speech decides. This is a same-session check, not identity enrolment: it stops a
different person (or a TV/phone voice) from confirming someone else's pending action. It does
NOT detect a replay of the same person's recorded voice.

Measured on human FLEURS speech (reports/speaker_check_20261201_v3): a 0.8 s "yes" is too short
(about half of genuine owners rejected at a safe threshold); ~3 s of speech works well. Hence a
three-way decision with accumulation:
  * score >= accept  -> accept
  * score <  reject on >= REJECT_MIN_SECONDS of speech -> reject ("only the person who asked")
  * otherwise, or speech shorter than MIN_SECONDS -> "retry": ask for "yes, confirm"; the next
    confirmation is APPENDED to the previous attempt so the probe gets longer each time.
"""
import logging
import os
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

SR = 16000
MIN_SECONDS = 0.6      # speech below this is never scored
MAX_PROBE_SECONDS = 6  # cap on accumulated confirmation speech
REJECT_MIN_SECONDS = 1.5  # never call it 'a different person' on less speech than this


def cosine(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def speech_bounds(samples, frame=480, rel=0.1):
    """(start, end) sample indices of the span whose 30 ms frames exceed rel * loudest frame."""
    n = len(samples) // frame
    if n == 0:
        return 0, 0
    r = np.sqrt((np.asarray(samples[: n * frame], dtype=np.float32).reshape(n, frame) ** 2).mean(axis=1))
    idx = np.where(r > rel * float(r.max()))[0] if float(r.max()) > 0 else np.array([], dtype=int)
    if len(idx) == 0:
        return 0, 0
    return int(idx[0] * frame), int((idx[-1] + 1) * frame)


def trim_silence(samples):
    s, e = speech_bounds(samples)
    return samples[s:e]


def _read_16k_mono(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = np.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype("float32")
    return x


class SpeakerVerifier:
    def __init__(self, model_path: Optional[str] = None, accept: float = 0.35, reject: float = 0.15,
                 num_threads: int = 1, extractor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 model_sha256: Optional[str] = None, threshold: Optional[float] = None):
        self.accept = float(threshold if threshold is not None else accept)
        self.reject = min(float(reject), self.accept)
        self.model_path = model_path
        if extractor is not None:
            self._extract = extractor  # injected backend (tests / alternative engines)
            return
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"Speaker model not found: {model_path}")
        if model_sha256:
            from providers.asr_worker import sha256_file
            actual = sha256_file(model_path)
            if actual.lower() != model_sha256.lower():
                raise ValueError(f"Speaker model hash mismatch: expected {model_sha256}, got {actual}")
        import sherpa_onnx
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model_path, num_threads=num_threads, provider="cpu")
        if not cfg.validate():
            raise RuntimeError(f"Invalid speaker model config for {model_path}")
        self._engine = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

        def _sherpa(samples):
            stream = self._engine.create_stream()
            stream.accept_waveform(SR, samples)
            stream.input_finished()
            if not self._engine.is_ready(stream):
                return None
            return np.asarray(self._engine.compute(stream), dtype=np.float32)

        self._extract = _sherpa

    # ----- audio -> speech samples -> embedding -----
    def load(self, wav_path: str):
        """Speech-only samples of a recording (silence trimmed), or None."""
        try:
            return trim_silence(_read_16k_mono(wav_path))
        except Exception:
            logger.exception("Could not read audio for speaker check: %s", wav_path)
            return None

    def embed_samples(self, samples):
        if samples is None:
            return None
        samples = trim_silence(samples)
        if len(samples) < int(MIN_SECONDS * SR):
            return None
        try:
            v = self._extract(np.asarray(samples, dtype=np.float32))
        except Exception:
            logger.exception("Speaker embedding failed")
            return None
        if v is None or not np.all(np.isfinite(v)) or float(np.linalg.norm(v)) == 0.0:
            return None
        return np.asarray(v, dtype=np.float32)

    def embed(self, wav_path: str):
        return self.embed_samples(self.load(wav_path))

    # ----- decision -----
    def decide(self, reference, probe_samples):
        """-> (decision, score, probe_seconds); decision in accept / reject / retry / no_reference."""
        if reference is None:
            return "no_reference", None, 0.0
        seconds = 0.0 if probe_samples is None else len(probe_samples) / SR
        probe = self.embed_samples(probe_samples)
        if probe is None:
            return "retry", None, seconds
        score = cosine(reference, probe)
        if score >= self.accept:
            return "accept", score, seconds
        if score < self.reject and seconds >= REJECT_MIN_SECONDS:
            return "reject", score, seconds
        return "retry", score, seconds
