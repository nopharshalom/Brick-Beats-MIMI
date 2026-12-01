"""Melodies on the plate and the note synthesizer.

A melody is a list of Note(start, lane, beats). `start` counts beats across the whole plate, staff after
staff: staff s, measure m of that staff (0-3), beat b (0-3) -> start = 16*s + 4*m + b. So a whole-plate
read, one staff and one measure all use the same type, and playing staffs 1-3 in a row is the song.
"""

from dataclasses import dataclass

import numpy as np

from . import config as C


@dataclass(frozen=True, order=True)
class Note:
    start: int  # beat index across the plate (staff after staff)
    lane: int   # 0 = low C ... 7 = high C
    beats: int  # 1 quarter, 2 half, 3 dotted half, 4 whole

    def __str__(self):
        return f"{C.PITCHES[self.lane]}@{self.start}x{self.beats}"

    @property
    def staff(self):
        return self.start // C.BEATS_PER_STAFF

    @property
    def measure(self):
        """Measure across the plate, 0-11."""
        return self.start // C.BEATS_PER_MEASURE


def staff_first_beat(staff):
    return staff * C.BEATS_PER_STAFF


def in_staff(notes, staff):
    lo = staff_first_beat(staff)
    return sorted(n for n in notes if lo <= n.start < lo + C.BEATS_PER_STAFF)


def in_measure(notes, measure):
    lo = measure * C.BEATS_PER_MEASURE
    return sorted(n for n in notes if lo <= n.start < lo + C.BEATS_PER_MEASURE)


def seat_measure(staff, seat):
    """The measure (across the plate) that seat 1-4 composes in this staff."""
    return staff * C.MEASURES_PER_STAFF + seat - 1


def to_text(notes):
    return " ".join(str(n) for n in sorted(notes)) or "(empty)"


def parse_wizard_notes(text, staff):
    """Wizard correction of a whole staff, notes in order across its 16 beats: 'E1 D1 C2 R4 G4 ...'.
    'R' or 'R2' = rest beats, 'C' = low C, 'C5' or 'HC' = high C, digits = beats (1-4).
    Returns a list of Notes, or None if it does not parse or runs past the staff."""
    names = {"C": 0, "C4": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6, "C5": 7, "HC": 7}
    notes, beat = [], 0
    for token in text.upper().split():
        if token.startswith("R"):
            beat += int(token[1:] or 1)
            continue
        pitch, digits = token.rstrip("0123456789"), token[len(token.rstrip("0123456789")):]
        if pitch == "C" and digits == "5":  # "C5" alone = high C quarter
            pitch, digits = "C5", ""
        if pitch not in names:
            return None
        beats = int(digits or 1)
        if not 1 <= beats <= 4:
            return None
        notes.append(Note(staff_first_beat(staff) + beat, names[pitch], beats))
        beat += beats
    return notes if beat <= C.BEATS_PER_STAFF else None


# ---------------------------------------------------------------- synthesizer

def frequency(lane):
    semitones_from_c4 = [0, 2, 4, 5, 7, 9, 11, 12][lane]
    return 261.63 * 2 ** (semitones_from_c4 / 12)


def synthesize(notes, sample_rate, tempo=C.TEMPO_BPM, first_beat=None, total_beats=None):
    """Mono float32 audio for the notes: soft marimba-like tone, 90 BPM by default.
    first_beat: beat that maps to t=0 (default: the first note's measure start)."""
    if first_beat is None:
        first_beat = min((n.start for n in notes), default=0)
        first_beat -= first_beat % C.BEATS_PER_MEASURE
    if total_beats is None:
        last = max((n.start + n.beats for n in notes), default=first_beat + C.BEATS_PER_MEASURE)
        total_beats = max(C.BEATS_PER_MEASURE, last - first_beat)
    beat_s = 60.0 / tempo
    out = np.zeros(int((total_beats * beat_s + 0.4) * sample_rate), dtype=np.float32)
    for n in notes:
        dur = n.beats * beat_s * 0.92  # small gap so repeated notes are heard as separate
        t = np.arange(int(dur * sample_rate)) / sample_rate
        f = frequency(n.lane)
        tone = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) + 0.12 * np.sin(6 * np.pi * f * t)
        attack = np.minimum(1.0, t / 0.015)
        release = np.minimum(1.0, (dur - t) / 0.08)
        decay = np.exp(-t * 1.2)
        wave = (0.28 * tone * attack * release * decay).astype(np.float32)
        i = int((n.start - first_beat) * beat_s * sample_rate)
        if i < 0:
            continue
        out[i:i + len(wave)] += wave[: len(out) - i]
    return np.clip(out, -1.0, 1.0)
