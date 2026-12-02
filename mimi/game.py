"""The game FSM (deliberative layer, proposal 4.1), free compose for 4 students in about 8 minutes:

    GREET (note tour) -> [ROUND_INTRO -> COMPOSE -> READ_PLATE -> PLAYBACK -> COMMENT] x3 -> FINALE
    + FAILSAFE (Wizard 'f'), from anywhere; Wizard 'g' resumes at the start of the interrupted stage.

Each round has its own staff (row) on the plate; seat i composes measure i of it. The conductor puts the
baton in the PLAY slot when the row is ready (or the build time runs out), MIMI reads the row, plays it back
and comments on it. The finale plays all three rows as one song while MIMI dances.

Every round gets ROUND_BUILD_S (90 s) to compose. The clock only runs down while the students are building:
it pauses while MIMI talks, so slow reads or speech never cost the team building time.
"""

import time

from . import config as C
from .dialogue import PendingComment, all_scripted_lines, line, note_tour_line, seat_comments
from .display import Display
from .music import Note, in_measure, in_staff, parse_wizard_notes, seat_measure, staff_first_beat, synthesize, to_text
from .plate_reader import PlateRead, PlateReader, annotate, vlm_second_opinion
from .robot import Body, Speaker, connect
from .session_log import SessionLog
from .wizard import Wizard


class Failsafe(Exception):
    pass


class Quit(Exception):
    pass


class Game:
    def __init__(self, args):
        self.args = args
        self.condition = args.condition
        self.log = SessionLog(args.session, args.condition)
        self.display = Display(port=getattr(args, "display_port", 8765),
                               enabled=not getattr(args, "no_display", False),
                               open_browser=not getattr(args, "no_browser", False))
        self.mini = connect(args.dry_run, args.plate_image, args.sim, args.webcam)
        laptop_media = args.dry_run or args.sim  # frames from --plate-image, sound on the laptop, no mic
        self.body = Body(self.mini, laptop_media)
        self.speaker = Speaker(self.mini, laptop_media)
        # put every pre-rendered voice clip on the robot in the background, the first lines of the game first
        first = [line(k) for k in ("greet", "intro_1", "note_tour_start")]
        first += [note_tour_line(lane) for lane in range(len(C.PITCHES))]
        first += [line(k) for k in ("intro_2", "intro_3", "intro_4", "intro_bricks", "intro_baton", "intro_baton_off",
                                    "round_go", "reading")]
        first += [line("round_intro", n=1), line("conductor", seat=1, n=1), line("playing_row", n=1)]
        self.speaker.preload(first + all_scripted_lines())
        # one reader per head pose: the homography is only valid for the pose it was found in
        self.readers = {"read": PlateReader(), "listen": PlateReader()}
        self.wizard = Wizard(self.log)
        self.plate = {}           # staff -> last accepted notes (finale fallback)
        self.last_line = ""
        self.t0 = time.time()     # game clock, reset when run() starts

    # ------------------------------------------------------------ helpers

    def say(self, text, remember=True):
        if remember:
            self.last_line = text
        self.log.event("say", text=text)
        self.display.say(text)
        # Talking to the group or a seat: follow faces. Looking at the plate (reading, watching for the baton)
        # the head must stay put, and those poses switch tracking off (Body.reading_look / listening_tilt).
        if self.body.anchor.pitch == C.LOOK_GROUP_PITCH:
            self.body.face_tracking(True)
        self.speaker.say(text)
        self.check_wizard()

    def stage(self, state, phase, active=None):
        """FSM state for the log, and the phase label on the display."""
        self.log.transition(state)
        self.display.phase(phase, active)

    def note_tour(self):
        """Intro: every row from low C to high C - say the note and its brick color, then play it."""
        self.say(line("note_tour_start"))
        for lane in range(len(C.PITCHES)):
            self.say(note_tour_line(lane))
            audio = synthesize([Note(0, lane, 1)], self.speaker.sample_rate, first_beat=0, total_beats=1)
            self.log.event("playback", what="note tour", notes=C.PITCHES[lane])
            self.body.goto(antennas=(0.5, 0.5), duration=0.15, method="cartoon")  # perk up with the note
            self.speaker.play(audio)
            self.body.goto(antennas=(0.0, 0.0), duration=0.2)

    def check_wizard(self, *wanted):
        """Handle FAILSAFE / quit / repeat anywhere; return a wanted command (key, arg) or None."""
        cmd = self.wizard.poll(*wanted, "r")
        if cmd is None:
            return None
        key = cmd[0]
        if key == "f":
            raise Failsafe()
        if key == "q":
            raise Quit()
        if key == "r":
            if self.last_line:
                self.speaker.say(self.last_line)
            return self.check_wizard(*wanted)
        return cmd

    def play(self, notes, staffs, label, motion="bob"):
        """Play whole staffs (in order) while moving to them: the conducting "bob", or the finale "dance"."""
        first = staff_first_beat(staffs[0])
        total = len(staffs) * C.BEATS_PER_STAFF
        audio = synthesize(notes, self.speaker.sample_rate, first_beat=first, total_beats=total)
        self.log.event("playback", what=label, notes=to_text(notes))
        self.body.look_at_group()
        self.body.face_tracking(False)  # the bob / dance owns the head while the music plays
        self.body.set_mode(motion)
        self.display.play(first, total)
        try:
            self.speaker.play(audio)
        finally:
            self.display.stop_play()
            self.body.set_mode("idle")
            if motion == "dance":
                self.body.look_at_group()  # the dance swings the body: face the group again
        self.check_wizard()

    def frame(self):
        for _ in range(20):
            frame = self.mini.media.get_frame()
            if frame is not None:
                return frame
            time.sleep(0.1)
        return None

    def peek(self, staffs):
        """A quick single-frame look from the listening pose: (PlateRead or None)."""
        frame = self.frame()
        if frame is None:
            return None
        return self.readers["listen"].read(frame, staffs)

    def read_plate(self, staffs, active=None):
        """Look down and read until two frames agree with no hand in the way (proposal 4.2).
        Low confidence -> VLM second opinion for the active staff. Wizard 'c' overrides.
        Returns a PlateRead, or None if the plate could not be read (Wizard can then correct)."""
        self.body.reading_look()
        self.say(line("reading"), remember=False)
        start = time.time()
        reader, warned, result = self.readers["read"], False, None
        for _ in range(8):
            cmd = self.check_wizard("c")
            if cmd and active is not None:
                return self.wizard_read(cmd[1], active, start)
            f1 = self.frame()
            if f1 is None:
                break
            r1 = reader.read(f1, staffs)
            time.sleep(0.3)
            f2 = self.frame()
            r2 = reader.read(f2, staffs, previous_warped=r1.warped) if f2 is not None else r1
            if r2.hand_in_way or r1.hand_in_way:
                if not warned:
                    self.body.goto(pitch=C.LOOK_GROUP_PITCH, duration=0.6)
                    self.say(line("hands"), remember=False)
                    self.body.reading_look()
                    warned = True
                time.sleep(1.0)
                continue
            if r1.notes == r2.notes:
                result = r2
                break
        if result is None:
            self.log.event("read_failed", latency_s=round(time.time() - start, 2))
            self.body.look_at_group()
            self.body.set_mode("idle")
            self.say(line("cannot_read"))
            return None
        if active is not None and result.confidence < C.READ_CONFIDENCE_MIN:
            vlm_notes = vlm_second_opinion(result.warped, active)
            if vlm_notes is not None:
                keep = [n for n in result.notes if n.staff != active]
                result.notes, result.source = sorted(keep + vlm_notes), "vlm"
        for s in staffs:
            self.display.staff(s, in_staff(result.notes, s))
        image = self.log.save_image(annotate(result.warped, result.notes, active), "read")
        shown = in_staff(result.notes, active) if active is not None else result.notes
        self.log.event("read", source=result.source, notes=to_text(shown), all_notes=to_text(result.notes),
                       confidence=round(result.confidence, 3), issues=result.issues,
                       latency_s=round(time.time() - start, 2), image=image,
                       seat_notes=self.seat_notes(result.notes, active) if active is not None else None)
        print(f"  read ({result.source}, conf {result.confidence:.2f}): {to_text(shown)}")
        self.body.set_mode("idle")
        return result

    @staticmethod
    def seat_notes(notes, staff):
        """Notes each seat placed in its measure of this staff (participation, analyze.py)."""
        return {s: len(in_measure(notes, seat_measure(staff, s))) for s in range(1, C.SEATS + 1)}

    def wizard_read(self, text, staff, start):
        notes = parse_wizard_notes(text, staff)
        if notes is None:
            print("[wizard] could not parse that; the whole row in order, e.g. E1 D1 C2 R4 G4 F1 E1 D2 C4")
            return None
        others = [n for s, ns in self.plate.items() if s != staff for n in ns]
        self.log.event("read", source="wizard", notes=to_text(notes), confidence=1.0,
                       latency_s=round(time.time() - start, 2), seat_notes=self.seat_notes(notes, staff))
        self.display.staff(staff, notes)
        self.body.set_mode("idle")
        return PlateRead(notes=sorted(others + notes), confidence=1.0, markers_ok=True, source="wizard")

    def build_seconds(self, n):
        """Build time for round n: every row gets the same ROUND_BUILD_S."""
        return C.ROUND_BUILD_S

    # ------------------------------------------------------------ stages

    def greet(self):
        self.stage("GREET", "Welcome")
        self.body.look_at_group()
        self.body.happy_wiggle()
        self.say(line("greet"))
        self.body.bow()
        self.say(line("intro_1"))
        self.display.phase("Meet the notes")
        self.note_tour()
        self.display.phase("Welcome")
        for key in ("intro_2", "intro_3", "intro_4", "intro_bricks", "intro_baton", "intro_baton_off"):
            self.say(line(key))

    def compose_round(self, n):
        """Round n: the team composes row n (staff n-1), one measure per seat."""
        self.log.round = n
        staff = n - 1
        conductor = (n - 1) % C.SEATS + 1
        build_s = self.build_seconds(n)
        self.log.event("round_start", staff=staff + 1, conductor_seat=conductor, build_s=round(build_s, 1))

        self.stage("ROUND_INTRO", f"Round {n} · get ready", staff)
        self.body.look_at_group()
        self.say(line("round_intro", n=n))
        self.body.look_at_seat(conductor)
        self.say(line("conductor", seat=conductor, n=n))
        self.body.look_at_group()
        self.say(line("round_go"))

        # COMPOSE: students build; MIMI watches the row fill in and waits for the baton (or Wizard keys)
        self.stage("COMPOSE", f"Round {n} · compose", staff)
        self.body.listening_tilt()
        seen = self.peek([staff])
        baton_was_in = bool(seen and seen.baton)
        if baton_was_in:  # left in from last round: it only counts once it is taken out and put back
            self.log.event("baton_left_in")
            self.say(line("baton_out"), remember=False)
        built_so_far = []
        trigger, build_time, warned = None, 0.0, build_s <= 2 * C.TIME_WARNING_S
        self.display.timer(build_s)
        last = time.time()
        while trigger is None:
            now = time.time()
            build_time += now - last
            last = now
            if build_time >= build_s:
                trigger = ("timeout", "")
                break
            if not warned and build_time >= build_s - C.TIME_WARNING_S:
                warned = True
                self.say(line("time_warning"), remember=False)
                last = time.time()  # speaking time does not count
                self.display.timer(build_s - build_time)
            cmd = self.check_wizard("p", "c", "n")
            if cmd:
                trigger = cmd
                break
            seen = self.peek([staff])
            if seen and seen.markers_ok:
                built_so_far = in_staff(seen.notes, staff)
                self.display.staff(staff, built_so_far)  # the row fills in on the display as they build
            baton = bool(seen and seen.baton)
            if baton and not baton_was_in:
                trigger = ("baton", "")
            baton_was_in = baton
            time.sleep(0.3)
        self.display.timer(None)
        self.log.event("trigger", by=trigger[0], build_time_s=round(build_time, 1))
        if trigger[0] == "timeout":
            self.body.look_at_group()
            self.say(line("times_up"))

        # READ_PLATE
        self.stage("READ_PLATE", f"Round {n} · reading", staff)
        if trigger[0] == "c":
            result = self.wizard_read(trigger[1], staff, time.time())
        else:
            result = self.read_plate([staff], active=staff) or self.read_plate([staff], active=staff)
        if result is None:  # two failed reads: go on with what MIMI saw while they built
            self.log.event("read_fallback", notes=to_text(built_so_far))
            built = built_so_far
        else:
            built = in_staff(result.notes, staff)
        self.plate[staff] = built
        self.display.staff(staff, built)
        self.log.event("composition", staff=staff + 1, notes=to_text(built), n_notes=len(built),
                       seat_notes=self.seat_notes(built, staff), build_time_s=round(build_time, 1))

        if not built:
            self.body.look_at_group()
            self.say(line("quiet_row", n=n))
            return

        # PLAYBACK (start the LLM comment now so it is ready when the music ends)
        pending = PendingComment(built) if self.condition == "group" else None
        self.stage("PLAYBACK", f"Round {n} · listen", staff)
        self.body.look_at_group()
        self.say(line("playing_row", n=n), remember=False)
        self.play(built, [staff], f"row {n} playback")

        # COMMENT
        self.stage("COMMENT", f"Round {n} · listen", staff)
        if pending is not None:
            text, source, raw, latency = pending.result()
            self.log.event("comment", text=text, source=source, raw=raw, llm_latency_s=latency)
            self.body.look_at_group()
            self.say(text)
        else:
            for seat, text in seat_comments(built, staff):
                self.log.event("comment", text=text, source="template:seat", seat=seat)
                self.body.look_at_seat(seat)
                self.say(text)
            self.body.look_at_group()
        self.body.happy_wiggle()

    def finale(self):
        self.log.round = C.STAFFS + 1
        self.stage("FINALE", "Finale")
        self.body.look_at_group()
        self.say(line("finale_intro"))
        staffs = list(range(C.STAFFS))
        result = self.read_plate(staffs)
        notes = result.notes if result else [n for s in staffs for n in self.plate.get(s, [])]
        self.display.phase("Finale · your song")
        self.play(notes, staffs, "finale song", motion="dance")
        self.log.event("game_result", notes=len(notes), per_staff={s + 1: len(in_staff(notes, s)) for s in staffs},
                       game_s=round(time.time() - self.t0, 1))
        self.body.happy_wiggle()
        self.say(line("finale_done"))
        self.body.bow()
        self.say(line("goodbye"))
        self.display.phase("Thank you!")

    def failsafe(self):
        self.stage("FAILSAFE", "Short break")
        self.body.face_tracking(False)
        self.display.timer(None)
        try:
            self.display.say(line("failsafe"))
            self.speaker.say(line("failsafe"))
        except Exception as error:
            print(f"  (could not speak: {error})")
        self.body.neutral()
        print("[wizard] FAILSAFE. Type g + Enter to resume this stage, q + Enter to quit.")
        while True:
            cmd = self.wizard.poll("g", "q")
            if cmd and cmd[0] == "q":
                raise Quit()
            if cmd and cmd[0] == "g":
                self.display.say(line("resume"))
                self.speaker.say(line("resume"))
                return
            time.sleep(0.2)

    # ------------------------------------------------------------ main loop

    def run(self):
        self.wizard.start()
        self.t0 = time.time()
        stages = [("greet", self.greet)]
        stages += [(f"round{n}", lambda n=n: self.compose_round(n)) for n in range(1, C.STAFFS + 1)]
        stages += [("finale", self.finale)]
        i = [name for name, _ in stages].index(self.args.start)
        try:
            while i < len(stages):
                try:
                    stages[i][1]()
                    i += 1
                except Failsafe:
                    self.failsafe()  # then re-run the interrupted stage from its start
        except (Quit, KeyboardInterrupt):
            print("\nStopped.")
            self.log.event("quit", stage=stages[min(i, len(stages) - 1)][0])
        finally:
            try:
                self.body.neutral()
            finally:
                self.body.stop()
            print(f"Game took {time.time() - self.t0:.0f} s. Log saved to {self.log.path}")
