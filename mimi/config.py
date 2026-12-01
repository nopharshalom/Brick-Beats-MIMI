"""Every number the study protocol (proposal 6.2, "FSM variables") or the testbed calibration can change.

Edit this file, not the code. Calibration values that are measured on the day (HSV color centers)
live in calibration.json, written by calibrate.py.
"""

# ---------------------------------------------------------------- robot connection
ROBOT_IP = "192.168.8.187"  # same robot as Lab 3; change if it moved

# ---------------------------------------------------------------- game (free compose, 4 students, 6 minutes)
# Three rounds, one staff each. Seat i composes measure i of that round's staff; MIMI reads the staff,
# plays it back and comments on it. The finale plays all three staffs (12 measures) with the dance.
GAME_LENGTH_S = 360        # target length of the whole game, greeting to goodbye
FINALE_RESERVE_S = 50      # kept free at the end for the finale (reading + 32 s of music + goodbye)
ROUND_OVERHEAD_S = 30      # per round, outside building: intro, reading, 11 s playback, comment
BUILD_MIN_S, BUILD_MAX_S = 35, 75  # each round's build time is the time left, shared, kept in this range
TIME_WARNING_S = 15        # "15 seconds left!" (only when the round's build time is longer than twice this)
TEMPO_BPM = 90
READ_CONFIDENCE_MIN = 0.80  # below this, the plate read goes to the VLM for a second opinion
VLM_TIMEOUT_S = 15.0        # no VLM answer by then: keep the color read (local gemma3 took 50-70 s)
LLM_TIMEOUT_S = 2.0        # MIMI's comment must be ready this long after the playback ends, else the template
MAX_COMMENT_WORDS = 18

# ---------------------------------------------------------------- music
# Pitch lanes from the bottom of a staff (lane 0) to its top (lane 7). Fig. 1b.
PITCHES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
PITCH_WORDS = ["low C", "D", "E", "F", "G", "A", "B", "high C"]  # how MIMI says them
# Brick color per lane (the vision pipeline and the students both use it).
LANE_COLORS = ["red", "orange", "yellow", "light green", "dark green", "light blue", "dark blue", "black"]
BEATS_PER_MEASURE = 4
STAFFS = 3                 # rows of music stacked on the plate, one per round
MEASURES_PER_STAFF = 4     # one per seat
BEATS_PER_STAFF = BEATS_PER_MEASURE * MEASURES_PER_STAFF
MEASURES = STAFFS * MEASURES_PER_STAFF  # 12, all kept on the plate and played in the finale
SEATS = 4
# Bricks are 1 stud wide and 1-4 studs long: brick length in studs = beats.
DURATION_WORDS = {1: "quarter", 2: "half", 3: "dotted half", 4: "whole"}

# ---------------------------------------------------------------- plate geometry (studs)
# The rectified ("top-down") image is in stud units, in the STUDENTS' view of the plate:
# x to the right along the beats, y down, so the top pitch lane (high C) has the smallest y.
PX_PER_STUD = 20
PLATE_STUDS = 32
# ArUco DICT_4X4_50 ids 0-3, glued at the plate corners. Value = marker CENTER in stud coordinates.
# 0 = top-left, 1 = top-right, 2 = bottom-right, 3 = bottom-left (students' view; MIMI sits at the top).
ARUCO_DICT = "DICT_4X4_50"
# Planned: 2.5 studs (20 mm) out from each corner. These values are MEASURED from the current table setup
# (calib_raw.jpg, 2026-11-23, plate on the white board); if the markers are moved, measure again.
MARKER_CENTERS_STUDS = {0: (-3.39, -3.77), 1: (35.37, -3.77), 2: (35.37, 35.66), 3: (-3.39, 35.66)}
# Warped canvas: the plate plus a margin so the markers and the PLAY slot fit.
CANVAS_MARGIN_STUDS = 8
# Note grid: three staffs stacked down the plate, staff 1 nearest MIMI. Each staff is 4 measures x 4 beats =
# 16 beat columns (1 stud per beat) and 8 lanes (1 stud each; bricks are 1 stud wide). Beat 1 of every staff
# starts at GRID_X0; STAFF_Y0 is the top of each staff's high-C lane. The 3-stud gaps keep a brick's side,
# which the camera sees smeared over the next ~3-5 studs, from running deep into the staff below.
# The middle staff sits where the single staff of the earlier game was (GRID_Y0 = 12).
GRID_X0 = 8
STAFF_Y0 = [1, 12, 23]
STUDS_PER_BEAT = 1
STUDS_PER_LANE = 1
# PLAY slot where the conductor puts the baton: (x, y, w, h) in studs, may be off the plate.
# The baton can be ANY brick (black is a pitch color): mark the slot with an outline of white or light-gray
# tape only, never filled with colored tape, so an empty slot reads as empty.
PLAY_SLOT_STUDS = (33.75, 13.25, 2.4, 6.0)  # measured: the black pad right of the plate on the current table
BATON_FILL_FRACTION = 0.5  # light slot: share of pixels that must be colored or dark to count as "baton in"
# The current setup has a BLACK pad as the PLAY slot. Then the baton is any colored (not black) brick
# placed on the pad, and this share of the pad must be colored. Set False for a white-outline slot.
PLAY_SLOT_BLACK_PAD = True
BATON_ON_PAD_FRACTION = 0.2

# ---------------------------------------------------------------- vision thresholds
MOTION_PIXEL_FRACTION = 0.02  # share of plate pixels changing between two frames = a hand is moving over it
CELL_MIN_COLOR_SAT = 70     # below this saturation a cell is white baseplate (empty)
# The camera sees the bricks at an angle, so each brick's side spills over the cells beyond it in the
# flattened image (~2 studs with the webcam set up on 2026-11-23). The reader scans each beat column for
# color runs: the run's end nearest the camera is the brick's cell, and its far end is the brick's top
# (used for the color). CAMERA_SIDE is where the camera is in the students' view of the plate:
# "top" = MIMI's side (the robot, and the webcam behind the plate), "bottom" = the students' side.
CAMERA_SIDE = "top"
BRICK_SPILL_STUDS = 3.5     # longest side spill to scan for beyond a brick
LONGEST_ONE_BRICK_RUN_STUDS = 6.5  # longer = two bricks touching in a column (one brick + spill: 4.0-6.0 on the robot)
MIN_BRICK_RUN_STUDS = 2.4  # shortest color run that is a brick (1 stud + its spill; measured ~3.4 on the robot)
HUE_SPLIT = 20              # hue jump (OpenCV units) that separates two touching bricks in one column
FACE_FROM_SOLID = True      # brick color from the solid stud just past its edge (not the blurry far end)
SOLID_SAT_FRACTION = 0.6   # a brick's "solid" color: saturation at least this share of its peak
NEAR_FACE_OFFSET_STUDS = 0.6 # solid color starts this far past the brick's cell edge (measured on the robot, 4 colors)
MARKER_STILL_STUDS = 0.4   # 3 markers within this of their last position = plate unmoved, 4th just missed
COLOR_ROW_MISMATCH_IS_MISREAD = False  # a brick a whole row from its color's row is a building mistake (the
                                       # reader snaps blur-sized offsets): log it, but do not lower confidence
                                       # and send a correct read to the slow VLM
LANE_SNAP_STUDS = 0.6     # a brick this close to its color's row is read in that row (blur moves edges ~0.4)
BLACK_MAX_VALUE = 35       # darker than this (HSV value) = a black brick; measured: black 11, dark green 62
CELL_MAX_COLOR_DIST = 40.0  # farther than this from every calibrated color = unknown cell
FRAMES_THAT_MUST_AGREE = 2

# ---------------------------------------------------------------- motion (degrees; SDK limits are ±40 pitch/roll, ±65 head-body yaw)
YAW_LIMIT = 45
TILT_LIMIT = 25
LOOK_GROUP_PITCH = -5      # head slightly up, toward the standing students
READ_PITCH = 28            # downward "reading" look: whole plate + markers in view (calibrate!)
LISTEN_PITCH = 18          # while students build: can still see the PLAY slot (calibrate!)
LISTEN_ROLL = 10           # the "listening" tilt
# Where each seat is, as body yaw in degrees (+ = MIMI turns to its left). Seat 1 is on MIMI's right.
SEAT_YAW = {1: -30, 2: -10, 3: 10, 4: 30}
BREATH_PITCH_DEG = 1.5     # idle breathing amplitude
BREATH_PERIOD_S = 4.0
# Finale dance while MIMI plays the whole symphony (robot.dance_pose): a new move each measure, on the beat
DANCE_BOUNCE_DEG = 8        # head dip on every beat
DANCE_ROLL_DEG = 12         # head sway side to side
DANCE_YAW_DEG = 10          # head looks against the body sway
DANCE_BODY_YAW_DEG = 20     # body sway left and right
DANCE_ANTENNA_RAD = 0.7     # antenna flaps
BOB_PITCH_DEG = 7         # conducting head bob amplitude during playback
DOA_TURN_GAIN = 0.5        # how much of the sound direction MIMI turns toward (0 = ignore sound)
DOA_TURN_WHILE_LISTENING = False  # turning to voices while waiting for the baton moves the camera off the
                                  # plate and smears the video: the baton was missed with several people talking
DOA_HOLD_S = 2.5          # how long MIMI keeps looking toward a voice before drifting back
FACE_TRACKING_WHILE_SPEAKING = True  # daemon face tracking blended in while addressing the group
FACE_TRACKING_WEIGHT = 0.5

# ---------------------------------------------------------------- speech
TTS_VOICE = "alloy"
TTS_CACHE_DIR = "tts_cache"
