"""Dialogue manager: scripted lines + MIMI's comment on each composition (proposal 4.2).

Every line MIMI says is scripted below (pre-rendered with tools/prerender_tts.py), EXCEPT the one comment
on the whole row in the GROUP condition. That comment comes from the LLM under a child-appropriate system
prompt (short, grade-6 words, about the music never the child, never judging); if the reply is late, too
long or breaks a rule, MIMI says a template comment built from the same facts. Every comment is logged
with its source.

Conditions (RQ1), now about who MIMI talks to after a row is played back:
    directed  MIMI turns to each seat and says one short thing about that seat's measure
    group     MIMI faces the group and says one thing about the whole row
"""

import concurrent.futures as futures
import re
import time

from . import config as C
from .models import LLM_MODEL, ask
from .music import in_measure, seat_measure

# ---------------------------------------------------------------- scripted lines

SCRIPT = {
    "greet": "Hello, composers! I am Maestro MIMI. Welcome to my concert hall!",
    "intro_1": "This plate is our score. Each row is a note. Up is higher!",
    "note_tour_start": "Let me play every note for you, from low to high.",
    "note_tour": "{Pitch} is {color}.",
    "intro_2": "A longer brick is a longer note. Short brick, one beat. Long brick, four beats.",
    "intro_3": "Today you write the music! We will fill three rows, one row each round.",
    "intro_4": "In each row, every seat owns one measure. Seat one has the first measure, and so on.",
    "intro_bricks": "Take bricks from the box in front of you. Put each color in its own row, like the labels show.",
    "intro_baton": "Each round has a conductor. When your row is ready, the conductor puts the baton in the "
                   "baton spot on the right side of the board.",
    "intro_baton_off": "Then take the baton off again before the next round begins.",
    "baton_out": "Conductor, please take the baton out of the baton spot.",
    "round_intro": "Round {n}! Compose your music in row {n}.",
    "conductor": "Seat {seat}, you are the conductor. Put the baton in when row {n} is ready.",
    "round_go": "Ready, set, compose!",
    "time_warning": "Fifteen seconds left!",
    "times_up": "Time is up! Let's hear it.",
    "reading": "Let me read the score.",
    "hands": "Hands off the score, please, so I can read it.",
    "cannot_read": "I cannot read the score. Let me look again.",
    "playing_row": "Here is row {n}!",
    "quiet_row": "Row {n} is quiet. Silence is part of music too!",
    "finale_intro": "Time for the finale! Here is your whole song.",
    "finale_done": "You composed a whole song! Bravo, composers!",
    "goodbye": "Thank you, orchestra! Take a bow!",
    "failsafe": "Let's take a short break. My helper will check on me.",
    "resume": "I'm back! Let's keep playing.",
    "seat_comment": "Seat {seat}, your measure {phrase}!",
}


def line(key, **kwargs):
    return SCRIPT[key].format(**kwargs)


def note_tour_line(lane):
    """'Low C is red.', 'D is orange.' ... one per row, said in the intro before the note plays."""
    word = C.PITCH_WORDS[lane]
    return line("note_tour", Pitch=word[0].upper() + word[1:], color=C.LANE_COLORS[lane])


# ---------------------------------------------------------------- describing a composition

def shape(notes):
    """The melody's shape: 'empty', 'one', 'same', 'up', 'down', 'up_back', 'down_back'."""
    if not notes:
        return "empty"
    lanes = [n.lane for n in sorted(notes)]
    if len(lanes) == 1:
        return "one"
    first, last = lanes[0], lanes[-1]
    if last > first:
        return "up"
    if last < first:
        return "down"
    if max(lanes) > first:
        return "up_back"
    if min(lanes) < first:
        return "down_back"
    return "same"


ROW_SHAPE_LINES = {
    "one": "Just one note, simple and bold!",
    "same": "Your melody stays on one note, like a drum!",
    "up": "Your melody climbs up!",
    "down": "Your melody walks down!",
    "up_back": "Your melody goes up and comes back home!",
    "down_back": "Your melody dips down and comes back home!",
}
SEAT_SHAPE_PHRASES = {
    "empty": "is a quiet rest",
    "one": "has one strong note",
    "same": "repeats one note",
    "up": "goes up",
    "down": "goes down",
    "up_back": "goes up and back",
    "down_back": "dips down and back",
}


def row_feature(notes):
    """One more thing worth noticing in a row, as a scripted sentence (or None)."""
    longest = max(notes, key=lambda n: n.beats)
    if longest.beats >= 3:
        return f"I love the long {C.LANE_COLORS[longest.lane]} note!"
    top, bottom = max(n.lane for n in notes), min(n.lane for n in notes)
    if top >= 5:
        return f"It reaches up to {C.PITCH_WORDS[top]}!"
    if bottom <= 1:
        return f"It goes down deep to {C.PITCH_WORDS[bottom]}!"
    if len(notes) >= 8:
        return "So many notes, it dances!"
    return None


def template_row_comment(notes):
    """Two short scripted sentences about a non-empty row: its shape and one feature."""
    parts = [ROW_SHAPE_LINES[shape(notes)], row_feature(notes)]
    return " ".join(p for p in parts if p)


def seat_comments(notes, staff):
    """DIRECTED: [(seat, line)] - one short line per seat about its measure of the row."""
    return [(seat, line("seat_comment", seat=seat,
                        phrase=SEAT_SHAPE_PHRASES[shape(in_measure(notes, seat_measure(staff, seat)))]))
            for seat in range(1, C.SEATS + 1)]


def facts(notes):
    """Deterministic facts about a row for the LLM: the notes in order and what they do."""
    words = [C.PITCH_WORDS[n.lane] + ("" if n.beats == 1 else f" ({n.beats} beats)") for n in sorted(notes)]
    return (f"The students composed {len(notes)} notes over 16 beats: {', '.join(words)}. "
            f"Shape: {shape(notes).replace('_', ' and ')}. Highest note: {C.PITCH_WORDS[max(n.lane for n in notes)]}. "
            f"Lowest note: {C.PITCH_WORDS[min(n.lane for n in notes)]}.")


def all_scripted_lines():
    """Every fixed sentence MIMI can say (for tools/prerender_tts.py)."""
    lines = [v for v in SCRIPT.values() if "{" not in v]
    lines += [line(key, n=n) for key in ("round_intro", "playing_row", "quiet_row") for n in (1, 2, 3)]
    lines += [line("conductor", seat=s, n=n) for s in range(1, C.SEATS + 1) for n in (1, 2, 3)]
    lines += [note_tour_line(lane) for lane in range(len(C.PITCHES))]
    lines += [line("seat_comment", seat=s, phrase=p) for s in range(1, C.SEATS + 1) for p in SEAT_SHAPE_PHRASES.values()]
    lines += list(ROW_SHAPE_LINES.values())
    lines += [f"I love the long {c} note!" for c in C.LANE_COLORS]
    lines += [f"It reaches up to {C.PITCH_WORDS[lane]}!" for lane in range(5, len(C.PITCHES))]
    lines += [f"It goes down deep to {C.PITCH_WORDS[lane]}!" for lane in (0, 1)]
    lines += ["So many notes, it dances!"]
    return sorted(set(lines))


# ---------------------------------------------------------------- LLM comment (group condition)

SYSTEM_PROMPT = (
    "You are Maestro MIMI, a friendly robot orchestra conductor. A group of four 11 to 14 year olds just "
    "composed a 16-beat melody with LEGO bricks (rows are pitches, brick length is duration), and you played it "
    "back to them.\n"
    "Write ONE or TWO short sentences reacting to their melody. Rules:\n"
    f"- at most {C.MAX_COMMENT_WORDS} words in total, simple words a 6th grader knows\n"
    "- be warm and specific: notice something real about the music (its shape, a high or low note, a long note)\n"
    "- talk about the music, never about a person; never say wrong, mistake, bad, fail or better\n"
    "- address the group as 'composers' if you address anyone\n"
    "- no emojis, no quotes, no lists, no questions. Reply with the sentences only."
)
BANNED = re.compile(r"\b(wrong|mistake|bad|fail\w*|stupid|incorrect|better|worse|messed)\b", re.IGNORECASE)


def acceptable(text):
    words = text.split()
    return 2 <= len(words) <= C.MAX_COMMENT_WORDS and not BANNED.search(text) and "\n" not in text.strip()


_pool = futures.ThreadPoolExecutor(max_workers=2)


class PendingComment:
    """Start the LLM call early (while the row plays back) and collect it after the playback, waiting at
    most LLM_TIMEOUT_S more. Late, unusable or failed replies fall back to the template comment."""

    def __init__(self, notes):
        self.notes, self.started, self.finished = notes, time.time(), None
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": facts(notes) + " Write your reaction."}]
        self.future = _pool.submit(self._ask, messages)

    def _ask(self, messages):
        try:
            return ask(LLM_MODEL, messages, C.LLM_TIMEOUT_S + 15)
        finally:
            self.finished = time.time()

    def result(self):
        """(comment text, source, raw LLM reply, LLM latency in s or None if it never answered)."""
        raw, source = "", "template:timeout"
        try:
            raw = self.future.result(timeout=C.LLM_TIMEOUT_S)
            text = re.sub(r"\s+", " ", raw.strip().strip('"').strip())
            if acceptable(text):
                return text, "llm", raw, round(self.finished - self.started, 2)
            source = "template:rejected"
        except futures.TimeoutError:
            pass
        except Exception as error:
            source = f"template:error:{type(error).__name__}"
        latency = round(self.finished - self.started, 2) if self.finished else None
        return template_row_comment(self.notes), source, raw, latency
