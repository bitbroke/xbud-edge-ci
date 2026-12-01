"""Regressions for conversation safety behavior reconciled from the public
xbud-edge-ci harness copy (reports/handoff_audit_20261129/RESULTS.md).

Model-free: uses mock ASR/TTS/playback only. These verify state-machine
behavior, not speech recognition accuracy.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.conversation import ConversationManager, ConvoState
from scheduler.scheduler import ReminderScheduler
from storage.database import StorageManager, get_db_conn


class _ASR:
    def __init__(self):
        self.next_text = ""

    def transcribe(self, wav_path, timeout=None):
        return {"text": self.next_text, "error": None}


class _TTS:
    def synthesize(self, text, path):
        with open(path, "w") as f:
            f.write("mock audio")
        return True


class _Playback:
    def play(self, path):
        pass


@pytest.fixture
def env(tmp_path):
    db_path = os.path.join(tmp_path, "drift.db")
    db = StorageManager(db_path)
    asr = _ASR()
    scheduler = ReminderScheduler(db_path, poll_interval=1.0)
    convo = ConversationManager(db, scheduler, asr, _TTS(), playback=_Playback())
    yield db_path, asr, convo
    convo._cancel_ttl()


def _turn(convo, asr, text, trusted=True):
    asr.next_text = text
    convo.button_pressed()
    convo.button_released("dummy.wav", trusted_input=trusted)


def _action_count(db_path):
    with get_db_conn(db_path) as conn:
        return conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0]


def test_untrusted_new_intent_creates_no_pending_action(env):
    db_path, asr, convo = env
    _turn(convo, asr, "save a note: buy milk", trusted=False)

    assert convo.state == ConvoState.IDLE
    assert convo.pending_action_id is None
    assert convo.pending_intent_data is None
    assert _action_count(db_path) == 0


def test_trusted_new_intent_still_reaches_confirmation(env):
    # Positive control for the guard above.
    db_path, asr, convo = env
    _turn(convo, asr, "save a note: buy milk", trusted=True)

    assert convo.state == ConvoState.AWAITING_CONFIRMATION
    assert convo.pending_action_id is not None


def test_unrecognized_confirmation_reply_keeps_conversation_usable(env):
    db_path, asr, convo = env
    _turn(convo, asr, "save a note: buy milk")
    assert convo.state == ConvoState.AWAITING_CONFIRMATION
    action_id = convo.pending_action_id

    _turn(convo, asr, "banana")
    # Must return to the confirmation state (not be left in TRANSCRIBING,
    # where button presses are ignored) and keep the same pending action.
    assert convo.state == ConvoState.AWAITING_CONFIRMATION
    assert convo.pending_action_id == action_id
    assert convo.ttl_timer is not None and convo.ttl_timer.is_alive()

    _turn(convo, asr, "yes")
    with get_db_conn(db_path) as conn:
        state = conn.execute(
            "SELECT state FROM actions WHERE id = ?", (action_id,)
        ).fetchone()[0]
    assert state != "pending"
    assert convo.state == ConvoState.IDLE


def test_ttl_expiry_cancel_failure_does_not_raise_in_timer(env, monkeypatch):
    db_path, asr, convo = env
    _turn(convo, asr, "save a note: buy milk")
    timer = convo.ttl_timer
    timer.cancel()

    def boom():
        raise RuntimeError("simulated storage failure during TTL cancel")

    monkeypatch.setattr(convo, "cancel", boom)
    # Invoke the timer body directly; it must swallow the failure rather than
    # crash the timer thread with an unhandled exception.
    timer.function()


def test_time_only_reply_completes_clarification(env):
    # A bare "at 5 pm" is not a request on its own, but as an answer to
    # "At what time?" it must complete the pending reminder.
    db_path, asr, convo = env
    _turn(convo, asr, "remind me to call mom tomorrow")
    assert convo.state == ConvoState.CLARIFYING
    _turn(convo, asr, "at 5 p.m.")
    assert convo.state == ConvoState.AWAITING_CONFIRMATION
    assert convo.pending_intent_data["slots"]["time"] == "17:00"
