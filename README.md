# Brick Beats with Maestro MIMI

Code for Brick Beats with Maestro MIMI, an individual project by Nophar Shalom for INFO 5356 (Introduction
to Human-Robot Interaction, Cornell Tech). A white Lego baseplate holds three music staffs stacked on top
of each other: in each staff a row is a pitch, a column is a beat, and brick length is the note's duration.
Students **compose their own music**, one staff per round, each seat writing one measure of it. When the
row is ready, the round's conductor puts the baton brick in the PLAY slot; MIMI, a Reachy Mini dressed as a
conductor, reads the row with its camera, plays it back and comments on it. The finale plays all three rows
(12 measures) as one song while MIMI dances. A whole game takes about 8 minutes.

The game ran at a K-12 event with middle school students in groups of three. The final report, with the
study and its results, is in
[docs/Brick_Beats_with_Maestro_MIMI_Final_Report.pdf](docs/Brick_Beats_with_Maestro_MIMI_Final_Report.pdf),
and a demo video is [here](https://drive.google.com/file/d/179C2PBoMXjTB5VzoqB42cMlZo70x1dfW/view?usp=sharing).

## Photos and videos

<p align="center">
  <img src="docs/photos/MIMIEmbodiment.png" width="48%" alt="Maestro MIMI, a Reachy Mini dressed as a conductor">
  <img src="docs/photos/LiveDisplayMIMI.png" width="48%" alt="Students playing Brick Beats with MIMI and the live display at the event">
</p>

MIMI in costume (left) and students playing at the K-12 event with the live display behind MIMI (right).

<p align="center">
  <img src="docs/photos/MIMIBirdsEye.jpg" width="48%" alt="Bird's-eye view of a student building on the score board">
  <a href="https://drive.google.com/file/d/1Z7fXykEjs3xKDe0ZlSCf4OeK6_GDnhrb/view"><img src="https://drive.google.com/thumbnail?id=1Z7fXykEjs3xKDe0ZlSCf4OeK6_GDnhrb&sz=w1000" width="48%" alt="MIMI at the head of the score board with the live display behind it"></a>
</p>

A student composing on the score board (left), and MIMI at the head of the board with the live display
showing a directed comment, "Seat 3, your measure goes up!" (right).

<p align="center">
  <img src="docs/photos/BlockSetupSketch.jpg" width="32%" alt="Game ideation sketch">
  <img src="docs/photos/MIMIEmbodimentSketch.jpg" width="32%" alt="Sketch of MIMI's conductor embodiment options">
  <img src="docs/photos/MIMIParts.jpg" width="32%" alt="Laser-cut plywood glasses, bow tie, name tag and baton">
</p>

From ideation to fabrication: the first game sketch, the conductor embodiment sketch and the laser-cut
plywood parts (glasses, bow tie, name tag and baton).

<p align="center">
  <img src="docs/photos/MIMIWebApp.jpg" width="70%" alt="The live display with MIMI's caption and the three rows">
</p>

The live display: MIMI's caption, the three rows in brick colors as MIMI reads them, the build timer and a
playhead during playback.

Videos from the event (click to play on Google Drive):

| Round 1 | Final round | Finale dance |
|---|---|---|
| [![Round 1](https://drive.google.com/thumbnail?id=179C2PBoMXjTB5VzoqB42cMlZo70x1dfW&sz=w400)](https://drive.google.com/file/d/179C2PBoMXjTB5VzoqB42cMlZo70x1dfW/view) | [![Final round](https://drive.google.com/thumbnail?id=103piNdOuTiW8gyIwHMAgVNF9CtTt1aBx&sz=w400)](https://drive.google.com/file/d/103piNdOuTiW8gyIwHMAgVNF9CtTt1aBx/view) | [![Finale dance](https://drive.google.com/thumbnail?id=1PuHcJ1Sxpq5zlSNhccTezWsx7h9jiSQD&sz=w400)](https://drive.google.com/file/d/1PuHcJ1Sxpq5zlSNhccTezWsx7h9jiSQD/view) |

All photos and videos are also in the [project's Drive folder](https://drive.google.com/drive/folders/1-anvwq-gzG71jcOh_svmh9Nqvv7pU_Hx).

A **live display** opens in the laptop's browser (http://localhost:8765): MIMI's captions, the three rows
filling in with brick colors as the students build, the build timer, a playhead while MIMI plays, and the
note-color legend. Put it full-screen on the laptop or a projector next to the robot.

The LLM/VLM setup (Ollama by default, OpenAI with `--api`) is the same as
[Lab 3](https://github.com/nopharshalom/Lab-3-GenAI-for-HRI). Perception is deterministic; the **VLM** only
gives a second opinion on low-confidence plate reads, and the **LLM** only words MIMI's comment on a row
in the group condition, with a template fallback.

![Fig. 1: top-down setting and plate-as-staff mapping](docs/fig1_setting_and_staff.png)

Pitches from low C to high C are red, orange, yellow, light green, dark green, light blue, dark blue and
black. The baton is **any brick** placed in the PLAY slot. A to-scale build sheet of the plate (markers,
three staffs, PLAY slot) is in [docs/plate_layout.png](docs/plate_layout.png). Both figures are drawn from
`mimi/config.py` by `python tools/make_figures.py`, which also saves PDFs for Overleaf.

### A game (≈ 8 minutes, designed for 4 students)

| Part | What happens | Time |
|---|---|---|
| Greeting | MIMI introduces the score, then plays every note: "Low C is red." … "High C is black." | ~1 min |
| Rounds 1–3 | MIMI names the row and the conductor; the team composes (seat *i* builds measure *i*); baton → MIMI reads, plays the row back and comments | 90 s building + ~30 s each |
| Finale | MIMI reads all three rows and plays the whole song while dancing | ~45 s |

Every round gets `ROUND_BUILD_S` = 90 s to compose (in `mimi/config.py`). The team can finish early by
putting the baton in; the clock pauses while MIMI talks.

## How the code matches the report (Robot Control Architecture and its diagram)

MIMI runs on a hybrid control architecture: a finite state machine sequences the game, a reactive layer
keeps the robot moving between steps, and a behavior arbiter lets the state machine's poses always win.

| Report | Code |
|---|---|
| Plate reader: ArUco homography → three stacked staffs → color runs → notes + confidence | `mimi/plate_reader.py` |
| VLM second opinion on low-confidence reads | `plate_reader.vlm_second_opinion` |
| Game FSM: Greet (note tour), [RoundIntro → Compose → ReadPlate → Playback → Comment]×3, Finale (dance), Failsafe | `mimi/game.py` |
| Notes on the plate, synthesized notes at 90 BPM | `mimi/music.py` |
| Dialogue manager: scripted lines + comment on each row (LLM in the group condition, ≤18 words, 2 s template fallback) | `mimi/dialogue.py` |
| Behavior arbiter (deliberative poses override reactive ones) and reactive layer (breathing, beat bob, finale dance, turning toward voices, face tracking while speaking) | `mimi/robot.py` (`Body`) |
| Speaker: pre-rendered TTS clips and synthesized notes, streamed to the robot | `mimi/robot.py` (`Speaker`), `tools/prerender_tts.py` |
| Live display: captions, the three rows, timer, playhead | `mimi/display.py`, `mimi/web/index.html` |
| Wizard-of-Oz keyboard: correct a read, repeat, stop building, FAILSAFE | `mimi/wizard.py` |
| Time-stamped CSV logging, plate images | `mimi/session_log.py` → `logs/`, `captures/` |
| DVs: game length, notes per row, how rounds ended, Wizard interventions, read latency/accuracy, Gini of notes per seat | `analyze.py` |
| All game variables (game length, build times, tempo, thresholds, LLM timeout) | `mimi/config.py` |

## Setup

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

Free models (same as Lab 3): install [Ollama](https://ollama.com), then pull the two models:

```bash
ollama pull llama3.2
```

```bash
ollama pull gemma3:4b
```

OpenAI models: put `OPENAI_API_KEY=...` in `.env` and add `--api` to any command.
Set `ROBOT_IP` in `mimi/config.py`.

## Before the event

1. Print the markers with `python tools/make_markers.py` and glue them at the plate corners (see that file for where).
2. Pre-render the voice once with `python tools/prerender_tts.py --api`. After that the game plays these
   clips on the robot even with the free models.
3. On the day, under the event lighting:
   - `python calibrate.py view` saves `calib_rectified.jpg`. The grid lines of all three rows must sit on
     the stud rows. Tune `READ_PITCH`, `GRID_X0` and `STAFF_Y0` in `mimi/config.py` until they do.
   - `python calibrate.py view --listen` checks the PLAY slot is still visible at the listening pose
     (`LISTEN_PITCH`, `PLAY_SLOT_STUDS`).
   - Build the color staircase in row 1 (one 1×1 brick per color, lane *i* on beat *i+1*), then run
     `python calibrate.py colors` to write `calibration.json`.
   - Fill all three rows and run `python calibrate.py test`.
   - Check `SEAT_YAW` by watching MIMI turn to each seat (directed condition, after a row is played back).

## Running a session

```bash
python run_mimi.py --session S01 --condition directed
```

```bash
python run_mimi.py --session S02 --condition group --api
```

To test RQ1, alternate `--condition` by session (the event sessions all used `directed`). `--start round2`
resumes after a crash. The live display opens
by itself; `--no-display` turns it off, `--no-browser` serves it without opening a browser.

**Wizard keys** (type the key in the terminal, then press Enter): `p` = play (use when the baton
isn't detected), `c` = correct the read with the whole row in order (e.g. `c E1 D1 C2 R4 G4 ...`, where
`R` is a rest and digits are beats), `x` = mark the last read as wrong, `r` = repeat, `n` = stop building
now, `f` = FAILSAFE, `g` = resume, `q` = quit.

After the sessions, run `python analyze.py` to write `session_summary.csv`.

### Without the robot

```bash
python tools/make_test_plate.py "C1 D1 E2 G1 F1 E1 D1 E1 G1 C5 R1 G2 C2 / A4 R2 B1 HC1 G2 E2 D3 C1 / E1 F1 G1 A1 G2 E2 D1 E1 F1 G1 C4" test_plate.jpg --baton
```

Rows are separated by `/`, each written across its 16 beats like a Wizard correction. The image draws
each brick with its side smeared past it, the way MIMI's camera sees bricks.

```bash
python run_mimi.py --session T --condition directed --dry-run --plate-image test_plate.jpg
```

In a dry run there is no motion, and the notes play on the laptop. Press `p` to request a playback.
Leave out `--plate-image` to type every read with `c`.

### In the simulator

The SDK's MuJoCo simulator shows MIMI's motion (looking down, turning to seats, the beat bob) without
the robot. Install it once, then start it in its own terminal and leave it running:

```bash
pip install "reachy-mini[mujoco]==1.11.0"
```

```bash
reachy-mini-daemon --sim --no-media
```

In a second terminal:

```bash
python run_mimi.py --session SIM --condition directed --sim --plate-image test_plate.jpg
```

The simulated robot moves in the MuJoCo window. The sim scene has no plate, so the camera frames come
from `--plate-image`, sound plays on the laptop, and turning toward voices is off. The simulator log may
say "Backend is not ready after 2 seconds" while the window opens; it still works.

## Study data and fabrication files

- `data/survey_results.csv`: the post-game survey from the K-12 event (5 students, anonymous ids S1 to S5,
  playing in groups of three). It has the 18 RoSAS items rated 1 (not at all) to 7 (very much so) and two
  learning outcome questions rated 1 (strongly disagree) to 5 (strongly agree): "After playing Brick Beats, I can
  recognize the sound of music notes" and "...I can make a melody from music notes".
- `fabrication/ReachyNameTag.ai`: the laser-cut file (Adobe Illustrator) for MIMI's plywood name tag. MIMI's
  glasses, bow tie and baton are also laser-cut plywood, the conducting hands are 3D printed in PLA and the
  tuxedo lapels are cardboard paper.

Session logs and plate images (`logs/`, `captures/`) stay off GitHub to protect participants.

## Design choices

- **Free compose, no right or wrong.** MIMI never judges a row. It plays it back and notices something
  about it (its shape, a high, low or long note), and the LLM is told never to say wrong, mistake, bad or
  better. An empty measure is played as a rest. An earlier version had students copy MIMI's melody for
  stars; I moved to free composition so every row is the group's own music.
- **A conductor character.** MIMI wears laser-cut plywood glasses, a bow tie and a baton, 3D-printed PLA
  conducting hands and cardboard-paper tuxedo lapels, and its gestures (nodding to the beat, perking its
  antennas on each note, the finale dance and the bow) build on that role.
- **RQ1 conditions differ in who MIMI talks to after a row.** Directed: MIMI turns to each seat with one
  short line about that seat's measure. Group: MIMI faces the group with one comment on the whole row.
- **The build clock only runs while students build.** It pauses while MIMI talks, so a slow read or
  model call never costs the team time. A round also ends when its 90 s run out; MIMI then reads whatever
  is on the row.
- **The comment request starts while the row plays back** (about 11 s), and MIMI waits at most 2 s more
  for it; otherwise it says the template comment built from the same facts. Each comment's source is logged.
- **Three staffs on one 32×32 plate, 3 studs apart.** From MIMI's camera a brick's side smears 3–5 studs
  past it, so the reader scans each beat column through all three staffs at once and gives every brick to
  the staff its edge is in, and places the edge where the solid color starts. A low brick's smear into the
  next staff is never read as a brick there.
- **The baton has to be lifted and put back** to trigger another read, so a baton left in the slot
  doesn't keep triggering; MIMI asks the conductor to take it out if it is still there when a round starts.
- **The finale plays what is on the plate**, read again, so late changes are heard.

## Results and known limitations

At the event, five middle school students played in groups of three and filled in the survey after the
game (`data/survey_results.csv`). On the RoSAS (1 to 7) they rated MIMI highest as interactive (M = 5.40),
happy (4.60) and capable (4.40), and lowest as dangerous (1.00, every student), scary (1.20) and awful
(1.20). The factor means were competence 3.73, warmth 3.47 and discomfort 1.67. Students agreed that they
could recognize the sound of music notes (4.20 of 5) and make a melody from music notes (3.80 of 5). In the
logged sessions, every finished round ended with the conductor's baton and no read needed the VLM. The
full analysis is in the report.

- **The shared Wi-Fi was the weakest part of the setup.** The robot is reached over the lab network, and
  with many robots on it, round trips of several seconds made speech and motion lag and sometimes timed
  out moves ("Lost connection with the server"). Students rated MIMI low on responsive (M = 2.80), which
  likely reflects these delays. Running the controller on the robot's own computer, or on a dedicated
  network, would remove this dependency.
- **RQ1 was not tested.** Every event session used the directed condition, so there is no group
  condition to compare participation balance against.
- **Small, post-only sample.** Five students, one survey after the game and no baseline, with
  self-reported learning outcomes. Students also played in groups of three, while the game was designed for
  four seats.
- **Color reading depends on lighting.** Colors are calibrated on the day with one brick per color, and
  yellow and light green were the hardest pair to tell apart. Two same-colored bricks side by side look
  like one long brick, so a repeated note is heard as one longer note.
- **Hands on the plate.** A hand is detected only when it hides a marker or moves between the two frames;
  a hand held still over the plate shows up as unknown cells, which lowers the confidence.
- **Future work:** more groups in both conditions, a survey before and after the game, a learning
  measure beyond self-report (such as asking students to play a written row), and letting students save
  and share their songs.
