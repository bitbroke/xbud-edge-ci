"""On-device personalisation: learns only from confirmed actions, suggests only with
evidence, never skips confirmation, is encrypted at rest and can be wiped by voice.
Model-free (mock ASR transcripts), fixed clock.
"""
import os
import sqlite3
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.conversation import ConversationManager, ConvoState  # noqa: E402
from personalization.profile import UserProfile  # noqa: E402
from scheduler.scheduler import ReminderScheduler  # noqa: E402
from storage.database import StorageManager  # noqa: E402

CLOCK = datetime(2026, 1, 15, 9, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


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


def make(tmp_path, enabled=True):
    db_path = str(tmp_path / "p.db")
    db = StorageManager(db_path)
    asr, tts = ASR(), TTS()
    profile = UserProfile(db, enabled=enabled)
    convo = ConversationManager(db, ReminderScheduler(db_path), asr, tts, playback=PB(),
                                clock=lambda: CLOCK, nlp_mode="regex", profile=profile)
    return convo, asr, tts, profile, db_path


def say(convo, asr, text, trusted=True):
    asr.text = text
    convo.button_pressed()
    convo.button_released("dummy.wav", trusted_input=trusted)


def confirmed_count(db_path):
    con = sqlite3.connect(db_path)
    try:
        return con.execute("SELECT COUNT(*) FROM actions WHERE state = 'confirmed'").fetchone()[0]
    finally:
        con.close()


def teach(convo, asr, text, n=3):
    for _ in range(n):
        say(convo, asr, text)
        assert convo.state == ConvoState.AWAITING_CONFIRMATION
        say(convo, asr, "yes")
        assert convo.state == ConvoState.IDLE


@pytest.fixture
def env(tmp_path):
    convo, asr, tts, profile, db_path = make(tmp_path)
    yield convo, asr, tts, profile, db_path
    convo._cancel_ttl()


def test_no_suggestion_without_enough_evidence(env):
    convo, asr, tts, profile, _ = env
    teach(convo, asr, "remind me to call mom tomorrow at 5 pm", n=2)
    say(convo, asr, "remind me to call mom tomorrow at 5")
    assert convo.state == ConvoState.CLARIFYING and tts.said[-1] == "AM or PM?"


def test_learned_meridiem_is_suggested_but_still_needs_yes(env):
    convo, asr, tts, profile, db_path = env
    teach(convo, asr, "remind me to call mom tomorrow at 5 pm")
    before = confirmed_count(db_path)
    say(convo, asr, "remind me to call mom tomorrow at 5")
    assert convo.state == ConvoState.AWAITING_CONFIRMATION          # one turn saved...
    assert "17:00" in tts.said[-1] and "your usual PM" in tts.said[-1]
    assert confirmed_count(db_path) == before                        # ...but nothing written yet
    say(convo, asr, "no")
    assert confirmed_count(db_path) == before


def test_mixed_evidence_keeps_asking(env):
    convo, asr, tts, profile, _ = env
    teach(convo, asr, "remind me to stretch tomorrow at 7 am", n=2)
    teach(convo, asr, "remind me to stretch tomorrow at 7 pm", n=2)
    say(convo, asr, "remind me to stretch tomorrow at 7")
    assert tts.said[-1] == "AM or PM?"


def test_daypart_habit_fills_missing_time(env):
    convo, asr, tts, profile, _ = env
    teach(convo, asr, "remind me this evening at 7 pm to water plants")
    say(convo, asr, "remind me this evening to call dad")
    assert convo.state == ConvoState.AWAITING_CONFIRMATION
    assert "19:00" in tts.said[-1] and "your usual time" in tts.said[-1]


def test_untrusted_and_cancelled_input_teach_nothing(env):
    convo, asr, tts, profile, _ = env
    for _ in range(3):
        say(convo, asr, "remind me to call mom tomorrow at 5 pm", trusted=False)
        say(convo, asr, "remind me to call mom tomorrow at 5 pm")
        say(convo, asr, "cancel")
    assert profile.state["confirmed"] == 0 and profile.suggest_meridiem(5) is None


def test_profile_is_encrypted_and_survives_restart(env, tmp_path):
    convo, asr, tts, profile, db_path = env
    teach(convo, asr, "remind me to call Priya tomorrow at 5 pm")
    con = sqlite3.connect(db_path)
    raw = con.execute("SELECT encrypted_data FROM user_profile").fetchone()[0]
    con.close()
    assert "Priya" not in raw and "meridiem" not in raw
    again = UserProfile(StorageManager(db_path))
    assert again.suggest_meridiem(5) == "pm" and "Priya" in again.vocabulary()


def test_voice_reset_requires_confirmation_then_wipes(env):
    convo, asr, tts, profile, _ = env
    teach(convo, asr, "remind me to call mom tomorrow at 5 pm")
    say(convo, asr, "forget what you know about me")
    assert convo.state == ConvoState.AWAITING_CONFIRMATION and profile.state["confirmed"] == 3
    say(convo, asr, "yes")
    assert profile.state["confirmed"] == 0 and profile.suggest_meridiem(5) is None


def test_brief_style_still_reads_back_everything(env):
    convo, asr, tts, profile, _ = env
    say(convo, asr, "be brief")
    assert profile.style == "brief"
    say(convo, asr, "remind me to call mom tomorrow at 5 pm")
    spoken = tts.said[-1]
    assert spoken.startswith("Confirm:") and "call mom" in spoken and "Friday 16 January" in spoken and "17:00" in spoken


def test_summary_and_disabled_profile(tmp_path):
    convo, asr, tts, profile, _ = make(tmp_path, enabled=False)
    try:
        teach(convo, asr, "remind me to call mom tomorrow at 5 pm")
        assert profile.state["confirmed"] == 0
        say(convo, asr, "what do you know about me")
        assert "haven't learned" in tts.said[-1]
    finally:
        convo._cancel_ttl()
