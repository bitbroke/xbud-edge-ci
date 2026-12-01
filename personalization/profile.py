"""On-device user profile: learns the user's habits from CONFIRMED actions only.

What it learns (all local, encrypted with the storage key, never leaves the device):
  * meridiem habits per spoken hour ("at 5" is PM for this user 9 times out of 10)
  * usual times for day-parts ("this evening" -> 19:00 for this user)
  * personal vocabulary (names/places from confirmed reminders, e.g. "Priya", "dentist")
  * conversation style (normal / brief), set by explicit request
How it is used:
  * resolve AM/PM or a missing day-part time with the user's usual choice -- but ONLY as a
    suggestion inside the read-back; the explicit "yes" confirmation is never skipped
  * personal vocabulary is collected for future ASR biasing; NOT wired into ASR yet (a prompt
    raised silence hallucinations in the 2026-12-01 benchmark, so it must be measured first)
Safety rules:
  * learns only from trusted, confirmed actions (never from rejected, untrusted or pending input)
  * needs MIN_EVIDENCE confirmations and MIN_SHARE agreement before suggesting anything
  * "forget what you know about me" wipes it (with confirmation)
This is statistical personalisation, not model fine-tuning.
"""
import json
import logging
import re
import threading
from collections import Counter

from storage.database import get_db_conn

logger = logging.getLogger(__name__)

DAYPARTS = {"morning": "am", "afternoon": "pm", "evening": "pm", "night": "pm", "tonight": "pm"}
_STOP = set("""a an the to me my at on in for of and or with about remind reminder call buy pay take check
tomorrow today tonight morning evening afternoon night am pm please up go get do it is this that""".split())


def _empty():
    return {"version": 1, "meridiem": {}, "daypart": {}, "vocab": {}, "style": "normal",
            "confirmed": 0, "corrections": 0, "intents": {}}


class UserProfile:
    MIN_EVIDENCE = 3
    MIN_SHARE = 0.8
    MAX_VOCAB = 200

    def __init__(self, db, enabled=True):
        self.db = db
        self.enabled = enabled
        self._lock = threading.Lock()
        with get_db_conn(self.db.db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS user_profile (key TEXT PRIMARY KEY, "
                         "encrypted_data TEXT NOT NULL, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP)")
        self.state = self._load()

    # ---------- persistence ----------
    def _load(self):
        with get_db_conn(self.db.db_path) as conn:
            row = conn.execute("SELECT encrypted_data FROM user_profile WHERE key = 'profile'").fetchone()
        if not row:
            return _empty()
        try:
            data = json.loads(self.db.cipher.decrypt(row[0].encode()).decode())
            return {**_empty(), **data}
        except Exception:
            logger.exception("User profile unreadable; starting fresh (old row kept until next save).")
            return _empty()

    def _save(self):
        blob = self.db.cipher.encrypt(json.dumps(self.state).encode()).decode()
        with get_db_conn(self.db.db_path) as conn:
            conn.execute("INSERT INTO user_profile (key, encrypted_data, updated_at) VALUES ('profile', ?, CURRENT_TIMESTAMP) "
                         "ON CONFLICT(key) DO UPDATE SET encrypted_data = excluded.encrypted_data, updated_at = CURRENT_TIMESTAMP",
                         (blob,))

    # ---------- learning (confirmed actions only) ----------
    def learn_confirmed(self, intent, slots, original_text=""):
        if not self.enabled:
            return
        with self._lock:
            s = self.state
            s["confirmed"] += 1
            s["intents"][intent] = s["intents"].get(intent, 0) + 1
            t = (slots or {}).get("time")
            text = (original_text or "").lower()
            if t and re.match(r"^\d{2}:\d{2}$", t):
                h24 = int(t[:2])
                h12 = str(h24 % 12 or 12)
                mer = "pm" if h24 >= 12 else "am"
                bucket = s["meridiem"].setdefault(h12, {"am": 0, "pm": 0})
                bucket[mer] += 1
                for part in DAYPARTS:
                    if re.search(rf"\b{part}\b", text):
                        d = s["daypart"].setdefault(part, {})
                        d[t] = d.get(t, 0) + 1
            for field in ("query", "body"):
                for w in re.findall(r"[A-Za-z][A-Za-z'\-]{2,}", (slots or {}).get(field) or ""):
                    lw = w.lower()
                    if lw not in _STOP:
                        s["vocab"][w] = s["vocab"].get(w, 0) + 1
            if len(s["vocab"]) > self.MAX_VOCAB:
                s["vocab"] = dict(Counter(s["vocab"]).most_common(self.MAX_VOCAB))
            self._save()

    def record_correction(self):
        if self.enabled:
            with self._lock:
                self.state["corrections"] += 1
                self._save()

    # ---------- using what was learned ----------
    def _confident(self, counts):
        total = sum(counts.values())
        if total < self.MIN_EVIDENCE:
            return None
        best, n = max(counts.items(), key=lambda kv: kv[1])
        return best if n / total >= self.MIN_SHARE else None

    def suggest_meridiem(self, hour12):
        if not self.enabled:
            return None
        return self._confident(self.state["meridiem"].get(str(hour12), {}))

    def suggest_daypart_time(self, text):
        if not self.enabled:
            return None
        for part in DAYPARTS:
            if re.search(rf"\b{part}\b", (text or "").lower()):
                return self._confident(self.state["daypart"].get(part, {}))
        return None

    def apply(self, result):
        """Fill AM/PM or a missing day-part time from habits. Returns notes for the read-back.

        Only touches reminder/event intents, only when confident, and records what it did in
        result['_suggested'] so the read-back can say so. Confirmation is still required.
        """
        notes = []
        if not self.enabled or result.get("intent") not in ("create_reminder", "create_event"):
            return notes
        slots = result["slots"]
        if "am_pm" in result.get("ambiguous", []) and slots.get("time"):
            h = int(slots["time"][:2])
            mer = self.suggest_meridiem(h % 12 or 12)
            if mer:
                h24 = (h % 12) + (12 if mer == "pm" else 0)
                slots["time"] = f"{h24:02d}:{slots['time'][3:]}"
                result["ambiguous"] = [a for a in result["ambiguous"] if a != "am_pm"]
                notes.append(f"your usual {mer.upper()}")
        if "time" in result.get("missing", []) and not slots.get("time"):
            t = self.suggest_daypart_time(result.get("original", ""))
            if t:
                slots["time"] = t
                result["missing"] = [m for m in result["missing"] if m != "time"]
                notes.append("your usual time")
        if notes:
            result["_suggested"] = notes
        return notes

    def vocabulary(self, n=20):
        return [w for w, _ in Counter(self.state["vocab"]).most_common(n)]

    # ---------- explicit user controls ----------
    @property
    def style(self):
        return self.state.get("style", "normal")

    def set_style(self, style):
        with self._lock:
            self.state["style"] = "brief" if style == "brief" else "normal"
            self._save()

    def reset(self):
        with self._lock:
            self.state = _empty()
            self._save()

    def summary(self):
        s = self.state
        habits = [f"{h} usually {self._confident(c).upper()}" for h, c in sorted(s["meridiem"].items(), key=lambda kv: int(kv[0]))
                  if self._confident(c)]
        parts = [f"{p} usually {self._confident(c)}" for p, c in s["daypart"].items() if self._confident(c)]
        return {"confirmed_actions": s["confirmed"], "corrections": s["corrections"], "meridiem_habits": habits,
                "daypart_habits": parts, "top_words": self.vocabulary(5), "style": s["style"]}
