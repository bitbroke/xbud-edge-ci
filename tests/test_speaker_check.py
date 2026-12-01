"""Same-speaker confirmation gate (model-free: injected embedding backend).

"Voices" are tones at different pitches; the fake extractor is a coarse magnitude spectrum,
so same pitch -> cosine ~1 and different pitch -> ~0. This tests the policy and wiring, not
real speaker-recognition accuracy (see scripts/eval_speaker_check.py for that).
"""
import os
import sqlite3
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import audio.recording_validation as rv  # noqa: E402
from app.conversation import ConversationManager, ConvoState  # noqa: E402
from audio.speaker_check import SpeakerVerifier, cosine  # noqa: E402
from scheduler.scheduler import ReminderScheduler  # noqa: E402
from storage.database import StorageManager  # noqa: E402


def spectrum(samples):
    mag = np.abs(np.fft.rfft(samples[:8000]))[:4000]
    v = mag.reshape(40, 100).sum(axis=1)
    return v / (np.linalg.norm(v) + 1e-9)


def tone(path, hz, seconds):
    t = np.arange(int(16000 * seconds)) / 16000
    sf.write(path, 0.3 * np.sin(2 * np.pi * hz * t).astype("float32"), 16000, subtype="PCM_16")
    return str(path)


class ASR:
    text = ""

    def transcribe(self, wav_path, timeout=None, language=None):
        return {"text": self.text, "error": None}


class TTS:
    def __init__(self):
        self.said = []

    def synthesize(self, text, path):
        self.said.append(text)
        open(path, "w").write("x")
        return True


class PB:
    def play(self, path):
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(rv, "inspect_recording", lambda path: {"errors": []})  # tones are not speech
    db_path = str(tmp_path / "s.db")
    asr, tts = ASR(), TTS()
    verifier = SpeakerVerifier(extractor=spectrum, accept=0.7, reject=0.3)
    convo = ConversationManager(StorageManager(db_path), ReminderScheduler(db_path), asr, tts, playback=PB(),
                                nlp_mode="regex", speaker_verifier=verifier)
    voices = {"owner": tone(tmp_path / "a.wav", 220, 1.5), "owner_yes": tone(tmp_path / "a2.wav", 220, 0.8),
              "other_yes": tone(tmp_path / "b.wav", 1100, 1.6), "short_yes": tone(tmp_path / "c.wav", 220, 0.3), "half_yes": tone(tmp_path / "d.wav", 220, 0.4)}
    yield convo, asr, tts, voices, db_path
    convo._cancel_ttl()


def say(convo, asr, text, wav):
    asr.text = text
    convo.button_pressed()
    convo.button_released(wav, trusted_input=True)


def confirmed(db_path):
    con = sqlite3.connect(db_path)
    try:
        return con.execute("SELECT COUNT(*) FROM actions WHERE state = 'confirmed'").fetchone()[0]
    finally:
        con.close()


def test_same_speaker_can_confirm(env):
    convo, asr, tts, v, db = env
    say(convo, asr, "remind me to call mom tomorrow at 5 pm", v["owner"])
    say(convo, asr, "yes", v["owner_yes"])
    assert confirmed(db) == 1 and convo.state == ConvoState.IDLE


def test_different_speaker_cannot_confirm(env):
    convo, asr, tts, v, db = env
    say(convo, asr, "remind me to call mom tomorrow at 5 pm", v["owner"])
    say(convo, asr, "yes", v["other_yes"])
    assert confirmed(db) == 0
    assert convo.state == ConvoState.AWAITING_CONFIRMATION
    assert tts.said[-1] == "Only the person who asked can confirm this."
    say(convo, asr, "yes", v["owner_yes"])  # the owner can still confirm afterwards
    assert confirmed(db) == 1


def test_too_short_yes_fails_closed_and_asks_for_longer(env):
    convo, asr, tts, v, db = env
    say(convo, asr, "remind me to call mom tomorrow at 5 pm", v["owner"])
    say(convo, asr, "yes", v["short_yes"])
    assert confirmed(db) == 0 and tts.said[-1] == "Please say: yes, confirm."


def test_unfingerprintable_request_cannot_be_confirmed(env):
    convo, asr, tts, v, db = env
    say(convo, asr, "remind me to call mom tomorrow at 5 pm", v["short_yes"])
    say(convo, asr, "yes", v["owner_yes"])
    assert confirmed(db) == 0 and convo.state == ConvoState.IDLE and convo.pending_action_id is None


def test_anyone_can_cancel(env):
    convo, asr, tts, v, db = env
    say(convo, asr, "remind me to call mom tomorrow at 5 pm", v["owner"])
    say(convo, asr, "cancel", v["other_yes"])
    assert confirmed(db) == 0 and convo.pending_action_id is None


def test_verifier_disabled_keeps_previous_behaviour(tmp_path, monkeypatch):
    monkeypatch.setattr(rv, "inspect_recording", lambda path: {"errors": []})
    db_path = str(tmp_path / "n.db")
    asr = ASR()
    convo = ConversationManager(StorageManager(db_path), ReminderScheduler(db_path), asr, TTS(), playback=PB(), nlp_mode="regex")
    try:
        a = tone(tmp_path / "a.wav", 220, 1.5)
        b = tone(tmp_path / "b.wav", 1100, 0.8)
        say(convo, asr, "remind me to call mom tomorrow at 5 pm", a)
        say(convo, asr, "yes", b)
        assert confirmed(db_path) == 1
    finally:
        convo._cancel_ttl()


def test_missing_model_fails_loudly():
    with pytest.raises(FileNotFoundError):
        SpeakerVerifier(model_path="models/does-not-exist.onnx")


def test_cosine_edges():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 0]) == 0.0


def test_short_replies_accumulate_until_confident(env):
    # Two 0.4 s "yes" replies are each too short; together (0.8 s) they can be scored.
    convo, asr, tts, v, db = env
    say(convo, asr, "remind me to call mom tomorrow at 5 pm", v["owner"])
    say(convo, asr, "yes", v["half_yes"])
    assert confirmed(db) == 0 and tts.said[-1] == "Please say: yes, confirm."
    say(convo, asr, "yes confirm", v["half_yes"])
    assert confirmed(db) == 1


def test_three_way_decision_thresholds():
    vfy = SpeakerVerifier(extractor=lambda s: np.array([1.0, 0.0]), accept=0.35, reject=0.15)
    probe = np.ones(16000, dtype="float32")
    assert vfy.decide(np.array([1.0, 0.0]), probe)[0] == "accept"
    assert vfy.decide(np.array([0.0, 1.0]), probe)[0] == "retry"   # 1.0 s: too little to accuse
    assert vfy.decide(np.array([0.0, 1.0]), np.ones(32000, dtype="float32"))[0] == "reject"
    assert vfy.decide(np.array([0.25, 1.0]), probe)[0] == "retry"   # cosine ~0.24: unsure
    assert vfy.decide(None, probe)[0] == "no_reference"
    assert vfy.decide(np.array([1.0, 0.0]), probe[:4000])[0] == "retry"  # 0.25 s: too short
