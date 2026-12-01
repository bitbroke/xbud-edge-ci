import re
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                            "august", "september", "october", "november", "december"])}
_MONTHS.update({m[:3]: v for m, v in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_ORDINAL_WORDS = {w: i + 1 for i, w in enumerate(
    ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
     "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth",
     "twentieth"])}
_ORDINAL_WORDS.update({f"twenty {w}": 20 + v for w, v in list(_ORDINAL_WORDS.items()) if v < 10})
_ORDINAL_WORDS.update({"thirtieth": 30, "thirty first": 31})
_COUNT_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty five": 45}
_MONTH_RE = r'(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)'
_ORD_RE = r'(\d{1,2})(?:st|nd|rd|th)?|(' + "|".join(sorted(_ORDINAL_WORDS, key=len, reverse=True)) + r')'
_HINDI_HOUR_WORDS = {"ek", "do", "teen", "chaar", "paanch", "chhah", "saat", "aath", "nau", "das", "gyarah", "barah"}
_VAGUE_DATES = ["this weekend", "next weekend", "the weekend", "next week", "this week", "next month",
                "end of the month", "end of month", "sometime", "some day", "someday", "later this week"]


def _safe_date(y, m, d):
    try:
        return datetime(y, m, d).date()
    except ValueError:
        return None


def _extract_date(original_text, now):
    """Explicit date expressions -> date, or an ambiguity flag. Never guesses silently.

    Returns {"date", "ambiguous", "relative_dt", "masked"}; `masked` is the lowercased text
    with date expressions blanked so their digits cannot be read as clock times.
    """
    t = original_text.lower()
    t = re.sub(r"\bto\s+morrow\b", "tomorrow", t)
    today = now.date()
    out = {"date": None, "ambiguous": [], "relative_dt": None}
    spans = []

    def take(m):
        spans.append(m.span())

    # Relative instant: "in 2 hours", "in half an hour", "in 30 minutes".
    m = re.search(r'\bin\s+(half\s+an?|' + "|".join(sorted(_COUNT_WORDS, key=len, reverse=True)) +
                  r'|\d{1,3})\s+(minutes?|mins?|hours?|hrs?)\b', t)
    if m:
        qty = 0.5 if m.group(1).startswith("half") else _COUNT_WORDS.get(m.group(1)) or int(m.group(1))
        delta = timedelta(hours=qty) if m.group(2).startswith(("hour", "hr")) else timedelta(minutes=qty)
        if m.group(1).startswith("half"):
            delta = timedelta(minutes=30)
        out["relative_dt"] = now + delta
        out["date"] = out["relative_dt"].date()
        take(m)

    # "20 january", "20th of jan", "january 20", "jan 20th".
    if True:
        m = (re.search(r'\b(?:' + _ORD_RE + r')\s+(?:of\s+)?' + _MONTH_RE + r'\b', t)
             or re.search(r'\b' + _MONTH_RE + r'\s+(?:the\s+)?(?:' + _ORD_RE + r')\b', t))
        if m:
            g = [x for x in m.groups() if x]
            month = next(_MONTHS[x] for x in g if x in _MONTHS)
            dtok = next(x for x in g if x not in _MONTHS)
            day = int(dtok) if dtok.isdigit() else _ORDINAL_WORDS[dtok]
            d = _safe_date(today.year, month, day)
            if d and d < today:
                d = _safe_date(today.year + 1, month, day)
            out["date"] = d
            if d is None:
                out["ambiguous"].append("invalid_date")
            take(m)

    # Numeric d/m(/y): unambiguous only when one part is > 12.
    # Two-part dates only with "/" ("5.30" is a time, "2-3 pm" a range); three-part with / - .
    m3 = re.search(r'\b(\d{1,2})([/\-.])(\d{1,2})\2(\d{2,4})\b', t)
    m2 = None if m3 else re.search(r'\b(\d{1,2})/(\d{1,2})\b', t)
    if (m3 or m2) and out["date"] is None:
        mm = m3 or m2
        a, b = int(mm.group(1)), int(mm.group(3) if m3 else mm.group(2))
        explicit_year = int(m3.group(4)) if m3 else None
        year = explicit_year or today.year
        if year < 100:
            year += 2000
        take(mm)
        if a > 12 and b <= 12:
            out["date"] = _safe_date(year, b, a)
        elif b > 12 and a <= 12:
            out["date"] = _safe_date(year, a, b)
        elif a == b:
            out["date"] = _safe_date(year, a, b)
        else:
            out["ambiguous"].append("date_format")  # 12/11: 12 Nov or 11 Dec?
        if out["date"] is None and "date_format" not in out["ambiguous"]:
            out["ambiguous"].append("invalid_date")
        if out["date"] and explicit_year is None and out["date"] < today:
            out["date"] = _safe_date(year + 1, out["date"].month, out["date"].day)

    # "on the 5th", "the 5th", "on the fifth" -> this month, else next month.
    if out["date"] is None and not out["ambiguous"]:
        words_alt = "|".join(sorted(_ORDINAL_WORDS, key=len, reverse=True))
        m = (re.search(r'\bthe\s+(\d{1,2})(?:st|nd|rd|th)\b', t)
             or re.search(r'\bon\s+the\s+(' + words_alt + r')\b', t))
        if m:
            tok = m.group(1)
            day = int(tok) if tok.isdigit() else _ORDINAL_WORDS[tok]
            d = _safe_date(today.year, today.month, day)
            if d is None or d < today:
                nm = today.month % 12 + 1
                d = _safe_date(today.year + (today.month == 12), nm, day)
            out["date"] = d
            if d is None:
                out["ambiguous"].append("invalid_date")
            take(m)

    # Relative day words. "day after tomorrow" before "tomorrow".
    if out["date"] is None and not out["ambiguous"]:
        if re.search(r'\bday after tomorrow\b|\bparso\b', t):
            out["date"] = today + timedelta(days=2)
        elif re.search(r'\btomorrow\b|\bkal\b', t):
            out["date"] = today + timedelta(days=1)
        elif re.search(r'\btoday\b|\btonight\b|\baaj\b', t):
            out["date"] = today
        else:
            found = list(re.finditer(r'\b(next|this|coming|on)?\s*(' + "|".join(_WEEKDAYS) + r')\b', t))
            m = found[-1] if found else None  # last mention wins (clarification replies are appended)
            if m:
                ahead = (_WEEKDAYS.index(m.group(2)) - today.weekday()) % 7
                if ahead == 0:
                    if m.group(1) == "next":
                        ahead = 7
                    elif m.group(1) not in ("this",):
                        out["ambiguous"].append("ambiguous_date")  # "on friday" said on a Friday
                out["date"] = today + timedelta(days=ahead)
                take(m)

    if out["date"] is None and not out["ambiguous"] and any(v in t for v in _VAGUE_DATES):
        out["ambiguous"].append("ambiguous_date")

    masked = list(t)
    for a, b in spans:
        masked[a:b] = " " * (b - a)
    out["masked"] = "".join(masked)
    return out


def _extract_times(masked, num_map, global_am_pm):
    """Clock times that are marked as times (preposition, am/pm, :mm, o'clock, baje).

    A bare number ("buy 3 apples") is never a time. Returns (["HH:MM", ...], first_has_meridiem).
    """
    t = re.sub(r"\b([ap])\s*\.\s*m\s*\.?", r"\1m", masked)
    t = re.sub(r"\b([ap])\s+m\b", r"\1m", t)
    words_alt = "|".join(sorted((k for k in num_map if not k.isdigit()), key=len, reverse=True))
    hour_re = r'(\d{1,2}|' + words_alt + r')'

    def hour_of(tok):
        return int(tok) if tok.isdigit() else num_map.get(tok)

    # Spoken quarter/half forms -> h:mm.
    def half_past(m):
        h = hour_of(m.group(2))
        mins = {"half": 30, "quarter": 15}[m.group(1)]
        return f"{h}:{mins:02d}" if h is not None else m.group(0)

    def quarter_to(m):
        h = hour_of(m.group(1))
        return f"{(h - 2) % 12 + 1}:45" if h is not None else m.group(0)

    t = re.sub(r'\b(half|quarter)\s+past\s+' + hour_re + r'\b', half_past, t)
    t = re.sub(r'\bquarter\s+to\s+' + hour_re + r'\b', quarter_to, t)
    t = re.sub(r"\bo\s*'?\s*clock\b", " oclock", t)

    pat = re.compile(
        r'(?:(?P<prep>\b(?:at|by|around|till|until|from|to|for|se|make\s+it|change\s+it\s+to|change\s+(?:the\s+)?time\s+to)\s+)|\b)'
        r'(?P<h>' + hour_re[1:-1] + r'|noon|midday|midnight)'
        r'(?:[:.](?P<m>[0-5]\d))?'
        r'(?:\s*(?P<mer>am|pm)\b)?'
        r'(?P<post>\s+(?:oclock|baje|बजे))?'
        r'(?=\b|\s|$)')
    times, first_mer, weak = [], False, []
    for m in pat.finditer(t):
        tok = m.group("h")
        if tok in ("noon", "midday"):
            hour, mer = 12, "pm"
        elif tok == "midnight":
            hour, mer = 0, "am"
        else:
            prep = (m.group("prep") or "").strip()
            marked = m.group("m") or m.group("mer") or m.group("post")
            if not (prep or marked):
                continue
            if tok in _HINDI_HOUR_WORDS and not m.group("post"):
                continue  # "to do laundry": Hindi "do" (two) only counts with "baje"
            if prep == "to" and not (marked or times):
                continue  # "talk to one person"; "to" marks a time only in ranges or with am/pm/:mm
            if prep == "for" and not marked:
                weak.append(tok)  # "alarm for 6" counts only if no stronger time exists
                continue
            hour = hour_of(tok)
            if hour is None or hour > 23:
                continue
            mer = m.group("mer")
        minute = int(m.group("m")) if m.group("m") else 0
        effective = mer or (global_am_pm if hour <= 12 else None)
        if hour > 12 or (m.group("m") and tok.startswith("0")):
            effective = "24h"
        if effective == "pm" and hour < 12:
            hour += 12
        elif effective == "am" and hour == 12:
            hour = 0
        if not times:
            first_mer = effective is not None
        times.append(f"{hour:02d}:{minute:02d}")
    if not times and weak:
        hour = hour_of(weak[0])
        if hour is not None and hour <= 23:
            effective = global_am_pm if hour <= 12 else "24h"
            if effective == "pm" and hour < 12:
                hour += 12
            return [f"{hour:02d}:00"], effective is not None
    return times, first_mer


class IntentParser:
    def __init__(self, reference_time: datetime = None):
        self.reference_time = reference_time
        
    def _get_now(self):
        return self.reference_time if self.reference_time else datetime.now()

    def parse(self, text: str, context: dict = None) -> dict:
        original_text = text
        
        # Whisper and Sherpa commonly emit dotted or spaced meridiems
        text = re.sub(r"\bma['’]?am\b", "maam", text, flags=re.I)
        text = re.sub(r"\bi\s*['’]?\s*m\b", "im", text, flags=re.I)
        text = re.sub(r'\bup\s+date\b', 'update', text, flags=re.I)
        text = re.sub(r'\bwife\s+i\b', 'wifi', text, flags=re.I)
        text = re.sub(r'\bpass\s+word\b', 'password', text, flags=re.I)
        text = re.sub(r'\b([ap])\s*\.\s*m\s*\.?', r'\1m', text, flags=re.I)
        text = re.sub(r'\b([ap])\s+m\b', r'\1m', text, flags=re.I)
        text = re.sub(r'\bto\s+morrow\b', 'tomorrow', text, flags=re.I)
        # Remove punctuation to help with attached am/pm like "9am."
        text = re.sub(r'[^\w\s]', ' ', text).lower().strip()
        
        # Separate am/pm from numbers to fix matching (whisper sometimes outputs '9m' or '9am')
        text = re.sub(r'(?<=\d)(am|pm|a\.m\.|p\.m\.|a|p|m)\b', lambda m: ' am' if m.group(1) in ['a', 'm', 'am', 'a.m.'] else ' pm', text)
        
        # Word to number mapping
        num_map = {
            "noon": 12, "midday": 12,
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
            "ek": 1, "do": 2, "teen": 3, "chaar": 4, "paanch": 5, "chhah": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11, "barah": 12,
            "१": 1, "२": 2, "३": 3, "४": 4, "५": 5, "६": 6, "७": 7, "८": 8, "९": 9, "१०": 10, "११": 11, "१२": 12,
            "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "11": 11, "12": 12
        }

        is_negation = any(word in text.split() for word in ["no", "not", "nahi", "na", "radd", "chhod", "wrong"])
        is_confirmation = any(word in text.split() for word in ["yes", "haan", "ha", "okay", "ok", "thik", "sure", "correct", "right"])
        
        ambiguous = []
        missing = []
        now = self._get_now()
        words = text.split()

        global_am_pm = None
        if any(w in words for w in ["noon", "midday"]) or re.search(r'\b(?:at\s+)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+pm\b', text) or any(w in words for w in ["pm", "p.m", "shaam", "raat", "evening", "night", "tonight", "dopahar", "afternoon"]):
            global_am_pm = "pm"
        elif re.search(r'\b(?:at\s+)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+am\b', text) or any(w in words for w in ["am", "a.m", "subah", "morning"]):
            global_am_pm = "am"

        # Dates first (they mask digits so "the 5th" / "12/11" never become times).
        date_info = _extract_date(original_text, now)
        date_ambiguous = date_info["ambiguous"]  # applied only to time-bearing intents below
        times, first_has_meridiem = _extract_times(date_info["masked"], num_map, global_am_pm)
        relative = date_info.get("relative_dt")
        if relative is not None:
            times = [relative.strftime("%H:%M")] + times[1:]
            first_has_meridiem = True  # a computed instant needs no AM/PM

        time_slot = times[0] if times else None
        end_time_slot = times[1] if len(times) > 1 else None

        date_slot = date_info["date"].strftime("%Y-%m-%d") if date_info["date"] else None
        target_date = date_info["date"] or now.date()

        intent = "unknown"
        query_slot = None
        body_slot = None
        
        orig_lower = original_text.lower()
        note_match = re.search(r'\b(?:save|create|add|take)\s+(?:a\s+)?note(?:\s*:\s*|\s+that\s+|\s+about\s+|\s+to\s+|\s+)(.+)$', original_text, re.I)
        if not note_match:
            note_match = re.search(r'\bnote\s+down\s+(.+)$', original_text, re.I)

        if note_match:
            intent = "create_note"
            body_slot = note_match.group(1).strip()
            if not body_slot:
                missing.append("body")
        elif re.search(r'\b(?:(?:save|create|add|take)\s+(?:a\s+)?note|note\s+down)\s*[:.!?]?\s*$', original_text.strip(), re.I):
            # "create a note" with no content: ask for the body instead of dropping it.
            intent = "create_note"
            missing.append("body")
        elif re.search(r'\b(forget|erase|delete|reset|clear)\b.*\b(about me|my (?:preferences|profile|habits)|what you (?:know|learned|learnt))\b', text):
            intent = "reset_profile"  # destructive: goes through confirmation
        elif re.search(r'\bwhat do you know about me\b|\bwhat have you learn(?:ed|t) about me\b', text):
            intent = "profile_summary"
        elif re.search(r'\b(be brief|be short|shorter answers|talk less|keep it short)\b', text):
            intent = "set_style_brief"
        elif re.search(r'\b(be more detailed|talk normally|longer answers|normal mode|more detail)\b', text):
            intent = "set_style_normal"
        elif any(phrase in text for phrase in ["find my notes", "search notes", "search note", "find note"]):
            intent = "search_notes"
            if "about" in text:
                query_idx = text.find("about") + 5
                query_slot = text[query_idx:].strip()
            elif "for" in text:
                query_idx = text.find("for") + 3
                query_slot = text[query_idx:].strip()
            else:
                m_search = re.search(r'\b(?:search|find)\s+(?:my\s+)?notes?\s+(.+)$', text, re.I)
                query_slot = m_search.group(1).strip() if m_search else ""
            if query_slot:
                query_slot = re.sub(r'^(?:a|an|the)\s+', '', query_slot, flags=re.I).strip()
                query_slot = re.sub(r'\s+(?:say|please)$', '', query_slot, flags=re.I).strip()
            if not query_slot:
                missing.append("query")
        elif "change that note to say" in text or "update note" in text:
            intent = "update_note"
            m_up = re.search(r'\bupdate\s+note\s+(.+?)\s+to\s+(.+)$', text, re.I)
            if m_up:
                query_slot = m_up.group(1).strip()
                body_slot = m_up.group(2).strip()
            else:
                idx = original_text.lower().find("to say")
                if idx == -1: idx = original_text.lower().find("to")
                about_idx = original_text.lower().find("about")
                if about_idx != -1:
                    if idx != -1:
                        body_slot = original_text[idx + 6:about_idx].strip()
                    query_slot = original_text[about_idx + 5:].strip()
                elif idx != -1:
                    body_slot = original_text[idx + 2:].strip()
            if query_slot:
                query_slot = re.sub(r'^(?:a|an|the)\s+', '', query_slot, flags=re.I).strip()
            if not body_slot:
                missing.append("body")
        elif any(p in text for p in ["schedule a", "schedule an", "schedule event", "add event", "at event", "create event", "new event"]):
            intent = "create_event"
            m_ev = re.search(r'\b(?:schedule\s+(?:an?\s+)?|(?:add|at)\s+event\s+|create\s+event\s+|new\s+event\s+)(.+?)(?=\s+(?:tomorrow|today|kal|from|at\s+|on\s+)|$)', original_text, re.I)
            if m_ev:
                query_slot = m_ev.group(1).strip()
            else:
                start_idx = text.find("schedule a") + 10 if "schedule a" in text else 0
                end_idx = text.find("tomorrow") if "tomorrow" in text else len(text)
                query_slot = original_text[start_idx:end_idx].strip()
            if not query_slot: missing.append("title")
            if not time_slot: missing.append("time")
            if not end_time_slot: missing.append("end_time")
        elif any(p in text for p in ["what is on my calendar", "what s on my calendar", "whats on my calendar", "search event", "search events", "check calendar", "check my calendar"]):
            intent = "search_events"
            m_sev = re.search(r'\b(?:search\s+events?\s+(?:for\s+)?)(.+)$', original_text, re.I)
            if m_sev:
                query_slot = m_sev.group(1).strip()
            if not date_slot:
                date_slot = target_date.strftime("%Y-%m-%d")
        elif "move the" in text and "to" in text:
            intent = "update_event"
            start_idx = text.find("move the") + 8
            end_idx = text.find("to")
            query_slot = original_text[start_idx:end_idx].strip()
            if not query_slot: missing.append("title")
            if not time_slot: missing.append("time")
        elif ("cancel the" in text and "meeting" in text) or ("cancel the" in text and "demo" in text) or ("cancel the" in text and "event" in text) or ("cancel event" in text):
            intent = "cancel_event"
            start_idx = text.find("cancel the")
            if start_idx != -1:
                query_slot = original_text[start_idx + 10:].strip()
            else:
                query_slot = original_text[12:].strip()
        elif (is_negation or any(p in text for p in ["change time", "change to", "make it", "instead", "badal", "nahi"])) and (time_slot or date_slot):
            intent = "correction"
        elif "cancel" in text.split() and not ("note" in text or "event" in text or "demo" in text or "meeting" in text):
            intent = "cancel"
        elif is_confirmation and is_negation:
            # "that's not right", "yes no": contradictory -> never confirm; ask again.
            intent = "unknown"
        elif is_confirmation and not time_slot and not date_slot and not body_slot:
            intent = "confirm"
        elif is_negation and not time_slot and not date_slot and len(text.split()) <= 3:
            # Bare "no" / "no thanks" / "nahi": decline the pending action.
            intent = "cancel"
        elif any(w in text.split() for w in ["reschedule", "postpone", "prepone"]):
            intent = "unknown"  # not supported: never turn it into a new reminder
        elif any(word in text.split() for word in ["remind", "reminder", "yaad", "alarm", "set", "wake", "dilana", "dilao"]) or context:
            # A request needs a cue word. A time or date alone ("at 9 a.m. the first iron rails...",
            # "...nice today") is overheard speech, not a request. Clarification replies are merged
            # with the original request by the conversation layer, so they keep their cue.
            if context and context.get("state") == "CLARIFYING":
                intent = "clarification"
            else:
                intent = "create_reminder"

        if intent in ["create_reminder", "correction", "clarification"]:
            if intent == "create_reminder":
                task_match = re.search(
                    r'\bremind\s+me\s+to\s+(.+?)(?=\s+(?:tomorrow|today|at\s+|on\s+)|[.!?]*$)',
                    original_text, re.I,
                )
                if task_match:
                    query_slot = task_match.group(1).strip().rstrip('.!?')
            ambiguous.extend(a for a in date_ambiguous if a not in ambiguous)
            if times and not first_has_meridiem and "am_pm" not in ambiguous:
                ambiguous.append("am_pm")
            if not time_slot and intent != "correction" and "time" not in missing:
                missing.append("time")
            if not date_slot and intent != "correction":
                date_slot = target_date.strftime("%Y-%m-%d") # default today
            if time_slot and date_slot and not ambiguous:
                try:
                    dt = datetime.strptime(f"{date_slot} {time_slot}", "%Y-%m-%d %H:%M")
                    if now.tzinfo:
                        dt = dt.replace(tzinfo=now.tzinfo)
                    if dt < now:
                        ambiguous.append("past_time")
                except ValueError:
                    pass
        elif intent in ["create_event", "update_event", "search_events"]:
            if intent in ["create_event", "update_event"]:
                ambiguous.extend(a for a in date_ambiguous if a not in ambiguous)
            if times and not first_has_meridiem and intent in ["create_event", "update_event"] and "am_pm" not in ambiguous:
                ambiguous.append("am_pm")
            if not date_slot and intent != "update_event":
                date_slot = target_date.strftime("%Y-%m-%d")

        return {
            "intent": intent,
            "slots": {
                "time": time_slot,
                "end_time": end_time_slot,
                "date": date_slot,
                "query": query_slot,
                "body": body_slot
            },
            "missing": missing,
            "ambiguous": ambiguous,
            "original": original_text
        }
