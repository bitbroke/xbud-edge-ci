"""Release parser regressions on phrasings NOT in the benchmark command corpus
(held-out), plus confirmation-safety rules. Deterministic: fixed reference time.
"""
import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nlp.intent_parser import IntentParser  # noqa: E402

NOW = datetime(2026, 1, 15, 9, 0)


@pytest.fixture
def p():
    return IntentParser(reference_time=NOW)


@pytest.mark.parametrize("text,intent,slot,value", [
    ("Add a note that the garage code is 1234", "create_note", "body", "the garage code is 1234"),
    ("note down buy eggs", "create_note", "body", "buy eggs"),
    ("save a note: pick up laundry", "create_note", "body", "pick up laundry"),
    ("search notes about garage", "search_notes", "query", "garage"),
    ("find my notes about taxes", "search_notes", "query", "taxes"),
    ("schedule a meeting tomorrow at 3 pm", "create_event", "time", "15:00"),
    ("add event standup tomorrow at 10 am", "create_event", "date", "2026-01-16"),
    ("what's on my calendar tomorrow", "search_events", "date", "2026-01-16"),
    ("check my calendar", "search_events", "date", "2026-01-15"),
])
def test_held_out_intents(p, text, intent, slot, value):
    r = p.parse(text)
    assert r["intent"] == intent
    assert r["slots"][slot] == value


@pytest.mark.parametrize("text,time", [
    ("remind me to call the plumber at noon", "12:00"),
    ("remind me to thank ma'am at 5 pm", "17:00"),          # "ma'am" must not read as AM
    ("I am leaving, remind me at 6 pm to lock up", "18:00"),  # "I am" must not read as AM
    ("remind me to buy milk at 7 p.m.", "19:00"),
    ("remind me to call dad tomorrow at 6 in the evening", "18:00"),
])
def test_meridiem_resolution(p, text, time):
    r = p.parse(text)
    assert r["intent"] == "create_reminder"
    assert r["slots"]["time"] == time


def test_missing_meridiem_is_asked_not_guessed(p):
    r = p.parse("remind me to call mom at 5")
    assert "am_pm" in r["ambiguous"]


@pytest.mark.parametrize("text", ["that's not right", "yes no", "not right", "no that is not correct"])
def test_contradictory_reply_never_confirms(p, text):
    assert p.parse(text)["intent"] != "confirm"


@pytest.mark.parametrize("text", ["no", "no thanks", "nahi", "not now"])
def test_bare_negation_declines(p, text):
    assert p.parse(text)["intent"] == "cancel"


@pytest.mark.parametrize("text", ["yes", "yes please", "okay", "sure", "haan"])
def test_plain_confirmation(p, text):
    assert p.parse(text)["intent"] == "confirm"


@pytest.mark.parametrize("text", ["the weather is nice today", "I went there yesterday and today",
                                  "the quick brown fox jumps over the lazy dog"])
def test_unrelated_speech_is_not_a_request(p, text):
    assert p.parse(text)["intent"] == "unknown"


@pytest.mark.parametrize("text", ["create a note:", "save a note", "take a note.", "note down"])
def test_empty_note_request_asks_for_body(p, text):
    r = p.parse(text)
    assert r["intent"] == "create_note" and "body" in r["missing"]


def test_correction_with_negation_and_time_still_corrects(p):
    r = p.parse("No, make it ten AM")
    assert r["intent"] == "correction" and r["slots"]["time"] == "10:00"


# --- Dates and times: resolve explicit expressions, ask on ambiguity, never guess silently ---
# NOW is Thursday 2026-01-15 09:00.
@pytest.mark.parametrize("text,date,time", [
    ("remind me to call mom on friday at 5 pm", "2026-01-16", "17:00"),
    ("remind me to call mom next friday at 5 pm", "2026-01-16", "17:00"),
    ("remind me on thursday at 8 pm next thursday", "2026-01-22", "20:00"),
    ("remind me to submit the report on january 20 at 3 pm", "2026-01-20", "15:00"),
    ("remind me on the 5th at 9 am", "2026-02-05", "09:00"),
    ("remind me to pay rent on the fifth at 10 am", "2026-02-05", "10:00"),
    ("remind me on 25/11 at 3 pm", "2026-11-25", "15:00"),
    ("remind me on 15-02-2026 at 9 am", "2026-02-15", "09:00"),
    ("remind me day after tomorrow at 7 pm to call", "2026-01-17", "19:00"),
    ("remind me at 5:30 pm to leave", "2026-01-15", "17:30"),
    ("remind me at half past five pm", "2026-01-15", "17:30"),
    ("remind me at quarter to six pm", "2026-01-15", "17:45"),
    ("remind me to stretch in two hours", "2026-01-15", "11:00"),
    ("remind me in half an hour to check the oven", "2026-01-15", "09:30"),
    ("remind me to buy 3 apples at 6 pm", "2026-01-15", "18:00"),
    ("remind me to do laundry at 5 pm", "2026-01-15", "17:00"),
    ("remind me to book a table for 2 at 8 pm", "2026-01-15", "20:00"),
    ("remind me to pay rent on 12/11 at 3 pm 11 December", "2026-12-11", "15:00"),
])
def test_explicit_dates_and_times(p, text, date, time):
    r = p.parse(text)
    assert r["intent"] == "create_reminder"
    assert (r["slots"]["date"], r["slots"]["time"]) == (date, time)
    assert not r["ambiguous"]


@pytest.mark.parametrize("text,flag", [
    ("remind me to pay rent on 12/11 at 3 pm", "date_format"),
    ("remind me to clean this weekend at 10 am", "ambiguous_date"),
    ("remind me on thursday at 8 pm", "ambiguous_date"),  # said on a Thursday
    ("remind me on february 30 at 9 am", "invalid_date"),
    ("remind me to call mom at 5", "am_pm"),
])
def test_ambiguous_dates_are_asked(p, text, flag):
    assert flag in p.parse(text)["ambiguous"]


def test_unsupported_reschedule_is_not_a_new_reminder(p):
    assert p.parse("reschedule my 2 PM meeting to 4 PM")["intent"] == "unknown"


def test_note_body_dates_do_not_trigger_questions(p):
    r = p.parse("save a note: party this weekend")
    assert r["intent"] == "create_note" and not r["ambiguous"]


@pytest.mark.parametrize("text", ["at 9 a.m. the first full iron rails were introduced.",
                                  "the train leaves tomorrow at 6 pm", "At five PM"])
def test_time_without_request_cue_is_not_a_reminder(p, text):
    # Overheard speech with a time must not become a reminder on its own.
    assert p.parse(text)["intent"] == "unknown"


@pytest.mark.parametrize("text", ["wake me up at 6 am", "set an alarm for 7 am", "kal shaam 5 baje dawai yaad dilana"])
def test_request_cues(p, text):
    assert p.parse(text)["intent"] == "create_reminder"
