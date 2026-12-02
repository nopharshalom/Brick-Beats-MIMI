"""MIMI's body: the behavior arbiter, the reactive layer, and the speaker (proposal 4.1, Fig. 2).

Deliberative code (the game FSM) calls `body.goto(...)` for poses with meaning ("read the plate",
"turn to Seat 3"). That pose becomes the ANCHOR. The reactive layer runs in a background thread and
streams small offsets around the anchor with `set_target`: idle breathing, conducting head bob at the
tempo, and turning toward a voice (microphone direction of arrival). While a deliberative move runs,
the arbiter lock keeps the reactive layer out, so deliberative poses always win.
"""

import hashlib
import json
import math
import os
import sys
import threading
import time
import urllib.request
import wave
from dataclasses import dataclass, replace

import numpy as np

from . import config as C
from .models import TTS_MODEL, client

# Hide GStreamer's harmless RTCP spam from the camera stream (as in Lab 3). Before reachy_mini starts it.
os.environ.setdefault("GST_DEBUG", "rtpsession:0")


def clamp(value, limit):
    return max(-limit, min(limit, value))


@dataclass(frozen=True)
class Pose:
    yaw: float = 0.0        # head yaw relative to body, degrees, + = left
    pitch: float = C.LOOK_GROUP_PITCH  # + = look down
    roll: float = 0.0       # + = tilt
    body_yaw: float = 0.0   # degrees, + = left
    antennas: tuple = (0.0, 0.0)  # radians, (right, left), 0 = straight up


# ---------------------------------------------------------------- connection

def connect(dry_run=False, plate_image=None, sim=False, webcam=None):
    """The real robot; --sim: the MuJoCo simulator on this laptop (`reachy-mini-daemon --sim --no-media`),
    which moves like the robot while frames come from --webcam or --plate-image and sound plays on the
    laptop; --dry-run: no robot at all."""
    if dry_run:
        return FakeMini(plate_image, webcam)
    from reachy_mini import ReachyMini
    if sim:
        try:
            sim_robot = ReachyMini(host="localhost", connection_mode="localhost_only", media_backend="no_media",
                                   automatic_body_yaw=False)
        except ConnectionError:
            raise SystemExit("The simulator is not running. In a second terminal (venv active) run:\n"
                             "    reachy-mini-daemon --sim --no-media\n"
                             "wait for its window to open, then run this again. Or use --dry-run instead of --sim.")
        mini = SimMini(sim_robot, plate_image, webcam)
    else:
        mini = ReachyMini(host=C.ROBOT_IP, connection_mode="network", media_backend="default",
                          automatic_body_yaw=False)  # MIMI turns its body to seats on purpose
    mini.enable_motors()
    return mini


def head_matrix(pose):
    try:
        from reachy_mini.utils import create_head_pose
    except ImportError:  # --dry-run on a laptop without the SDK
        return None
    return create_head_pose(yaw=clamp(pose.yaw, C.YAW_LIMIT), pitch=clamp(pose.pitch, C.TILT_LIMIT + 15),
                            roll=clamp(pose.roll, C.TILT_LIMIT), degrees=True)


def dance_pose(anchor, beat):
    """The finale dance at `beat` (beats since the music started, fractional): (head Pose, body yaw in degrees).
    A new move each measure, all on the beat: 1 head bounce + antenna flaps, 2 head sway side to side,
    3 body sway with a look along, 4 everything together for the big finish (then it repeats)."""
    move = int(beat // C.BEATS_PER_MEASURE) % 4
    bounce = C.DANCE_BOUNCE_DEG * (1 - abs(math.sin(math.pi * beat)))  # dips on every beat
    sway = math.sin(math.pi * beat / 2)                                   # one side every 2 beats
    flap = C.DANCE_ANTENNA_RAD * math.sin(math.pi * beat)
    roll = C.DANCE_ROLL_DEG * sway if move in (1, 3) else 0.0
    turn = sway if move in (2, 3) else 0.0
    pose = replace(anchor, pitch=anchor.pitch + bounce, roll=anchor.roll + roll,
                   yaw=anchor.yaw - C.DANCE_YAW_DEG * turn,  # head looks back the other way: a bigger groove
                   antennas=(flap, -flap) if move in (0, 3) else (abs(flap), abs(flap)))
    return pose, anchor.body_yaw + C.DANCE_BODY_YAW_DEG * turn


# ---------------------------------------------------------------- sound direction

class DoaPoller(threading.Thread):
    """Polls the daemon's /api/state/doa: angle 0 = MIMI's left, pi/2 = front, pi = right."""

    def __init__(self, enabled):
        super().__init__(daemon=True)
        self.enabled = enabled
        self.yaw = None      # degrees toward the last voice, + = left
        self.heard_at = 0.0

    def run(self):
        url = f"http://{C.ROBOT_IP}:8000/api/state/doa"
        while self.enabled:
            try:
                with urllib.request.urlopen(url, timeout=0.3) as response:
                    data = json.loads(response.read() or b"null")
                if data and data.get("speech_detected"):
                    self.yaw = math.degrees(math.pi / 2 - float(data["angle"]))
                    self.heard_at = time.time()
            except Exception:
                pass
            time.sleep(0.25)


# ---------------------------------------------------------------- arbiter + reactive layer

class Body:
    def __init__(self, mini, dry_run=False):
        self.mini = mini
        self.dry_run = dry_run
        self.lock = threading.RLock()
        self.anchor = Pose()
        self.mode = "idle"   # idle | listen | bob | still
        self.bob_start = 0.0
        self.tracking = False
        self.doa = DoaPoller(enabled=not dry_run and C.DOA_TURN_GAIN > 0)
        self.doa.start()
        self._stop = False
        self._thread = threading.Thread(target=self._reactive_loop, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ deliberative poses (win over reactive)

    def goto(self, duration=0.6, method="minjerk", **changes):
        """Move to a new anchor pose. Fields not given keep their current value."""
        target = replace(self.anchor, **changes)
        with self.lock:
            for attempt in range(2):  # the daemon occasionally rejects a move: retry once (Lab 3)
                try:
                    self.mini.goto_target(head=head_matrix(target), antennas=list(target.antennas),
                                          body_yaw=math.radians(target.body_yaw), duration=duration, method=method)
                    break
                except Exception as error:
                    if attempt == 1:
                        print(f"  (robot skipped a move: {error})")
            self.anchor = target

    def set_mode(self, mode):
        if mode in ("bob", "dance"):
            self.bob_start = time.time()
        self.mode = mode

    def face_tracking(self, on):
        """Daemon-side face following, blended with our motion, while MIMI talks to the group."""
        if not C.FACE_TRACKING_WHILE_SPEAKING or self.dry_run or on == self.tracking:
            return
        try:
            if on:
                self.mini.start_head_tracking(weight=C.FACE_TRACKING_WEIGHT)
            else:
                self.mini.stop_head_tracking()
            self.tracking = on
        except Exception as error:
            print(f"  (face tracking unavailable: {error})")

    # named poses used by the FSM -------------------------------------------------

    def look_at_group(self):
        self.goto(yaw=0, pitch=C.LOOK_GROUP_PITCH, roll=0, body_yaw=0, antennas=(0, 0), duration=0.8)

    def look_at_seat(self, seat):
        self.goto(yaw=0, pitch=C.LOOK_GROUP_PITCH, roll=0, body_yaw=C.SEAT_YAW[seat], duration=0.8)

    def reading_look(self):
        self.face_tracking(False)  # the camera must stay on the plate
        self.set_mode("still")
        self.goto(yaw=0, pitch=C.READ_PITCH, roll=0, body_yaw=0, antennas=(0.3, 0.3), duration=0.9)

    def listening_tilt(self):
        self.face_tracking(False)  # the camera must stay on the PLAY slot
        self.goto(yaw=0, pitch=C.LISTEN_PITCH, roll=C.LISTEN_ROLL, body_yaw=0, antennas=(-0.2, 0.2), duration=0.9)
        self.set_mode("listen")

    def happy_wiggle(self):
        """Antenna wiggle on a match."""
        for a in [(0.7, -0.7), (-0.7, 0.7), (0.7, -0.7), (0.0, 0.0)]:
            self.goto(antennas=a, duration=0.18, method="cartoon")

    def curious_tilt(self):
        """Curious tilt on a mismatch: the build sounds different, nothing is 'wrong'."""
        self.goto(roll=-12, antennas=(0.9, -0.2), duration=0.6, method="cartoon")

    def droop(self):
        self.goto(roll=0, pitch=self.anchor.pitch + 5, antennas=(1.2, -1.2), duration=0.8)

    def bow(self):
        self.goto(pitch=25, antennas=(0.6, -0.6), duration=1.0, method="ease_in_out")
        self.goto(pitch=C.LOOK_GROUP_PITCH, antennas=(0, 0), duration=1.0, method="ease_in_out")

    def neutral(self):
        self.face_tracking(False)
        self.set_mode("still")
        self.goto(yaw=0, pitch=0, roll=0, body_yaw=0, antennas=(0, 0), duration=1.0)

    # ------------------------------------------------------------ reactive layer

    def _reactive_loop(self):
        beat_s = 60.0 / C.TEMPO_BPM
        while not self._stop:
            time.sleep(0.04)  # 25 Hz
            if self.mode == "still" or not self.lock.acquire(blocking=False):
                continue
            try:
                t = time.time()
                a = self.anchor
                pitch = a.pitch + C.BREATH_PITCH_DEG * math.sin(2 * math.pi * t / C.BREATH_PERIOD_S)
                yaw, antennas = a.yaw, a.antennas
                if self.mode == "dance":
                    pose, body_yaw = dance_pose(a, (t - self.bob_start) / beat_s)
                    self.mini.set_target(head=head_matrix(pose), antennas=list(pose.antennas),
                                         body_yaw=math.radians(body_yaw))
                    continue
                if self.mode == "bob":
                    phase = (t - self.bob_start) / beat_s
                    pitch = a.pitch + C.BOB_PITCH_DEG * (1 - abs(math.sin(math.pi * phase)))  # down on each beat
                    sway = 0.25 if int(phase) % 2 == 0 else -0.25
                    antennas = (sway, -sway)
                elif (self.mode == "idle" or (self.mode == "listen" and C.DOA_TURN_WHILE_LISTENING)) \
                        and self.doa.yaw is not None \
                        and t - self.doa.heard_at < C.DOA_HOLD_S:
                    yaw = a.yaw + C.DOA_TURN_GAIN * clamp(self.doa.yaw - a.body_yaw, C.YAW_LIMIT)
                pose = replace(a, yaw=yaw, pitch=pitch, antennas=antennas)
                self.mini.set_target(head=head_matrix(pose), antennas=list(antennas))
            except Exception:
                pass
            finally:
                self.lock.release()

    def stop(self):
        self._stop = True
        self.doa.enabled = False


# ---------------------------------------------------------------- speaker: notes and speech

class Speaker:
    """Notes are streamed to the robot (push_audio_sample). Speech clips are uploaded to the robot ONCE and then
    played from its own copy: streaming speech over busy Wi-Fi cut in and out, and the SDK's play_sound with a
    local path uploads (and checks) the whole file again before every line, which took seconds per line.
    Uploaded clips stay in the robot's /tmp/reachy_mini_sounds until it reboots; cache file names are a hash of
    the text, so a name already on the robot is always the same clip."""

    def __init__(self, mini, dry_run=False):
        self.mini = mini
        self.dry_run = dry_run
        rate = -1 if dry_run else mini.media.get_output_audio_samplerate()
        self.sample_rate = rate if rate and rate > 0 else 16000
        if not dry_run:
            mini.media.start_playing()
        self._laptop_voice = None
        self._client = None if dry_run else getattr(mini.media, "audio", None)  # the SDK's WebRTC client
        self._on_robot = {}  # cache file name -> path of the uploaded copy on the robot
        self._upload_lock = threading.Lock()
        os.makedirs(C.TTS_CACHE_DIR, exist_ok=True)

    def preload(self, lines):
        """Upload the cached clips of these lines (in this order) in the background, skipping clips the robot
        already has. Call at the start of the game with every scripted line, the first ones said first."""
        if self._client is None or not hasattr(self._client, "upload_sound"):
            return

        def work():
            try:
                for name in self._client.list_sounds():
                    self._on_robot.setdefault(name, f"{ROBOT_SOUNDS_DIR}/{name}")
            except Exception as error:
                print(f"  (could not list the robot's sounds: {error})")
            todo = [p for p in (cache_path(t) for t in lines) if os.path.exists(p)]
            todo = [p for p in dict.fromkeys(todo) if os.path.basename(p) not in self._on_robot]
            if todo:
                print(f"  (uploading {len(todo)} voice clips to the robot in the background)")
            for path in todo:
                self._upload(path)

        threading.Thread(target=work, daemon=True).start()

    def _upload(self, path):
        """Path of this clip on the robot, uploading it first if needed (None if the upload failed)."""
        name = os.path.basename(path)
        with self._upload_lock:
            if name not in self._on_robot:
                try:
                    self._on_robot[name] = self._client.upload_sound(path)
                except Exception as error:
                    print(f"  (voice upload failed for {name}: {error})")
                    return None
        return self._on_robot[name]

    def play(self, audio):
        """Play float32 mono audio on the robot speaker and wait until it has finished."""
        seconds = len(audio) / self.sample_rate
        if self.dry_run:
            _laptop_play(audio, self.sample_rate)
        else:
            self.mini.media.push_audio_sample(audio)
        time.sleep(seconds)

    def say(self, text):
        print("MIMI>", text)
        path = cache_path(text)
        if not os.path.exists(path) and TTS_MODEL is not None:
            render_tts(text, path)
        if os.path.exists(path):
            if self.dry_run:
                _laptop_play_file(path)
                time.sleep(wav_seconds(path) + 0.2)
            else:
                remote = self._upload(path) if self._client is not None and hasattr(self._client, "upload_sound") else None
                # a path that is not a file on this laptop makes play_sound play the robot's copy, without uploading
                self.mini.media.play_sound(remote or path)
                time.sleep(wav_seconds(path) + 0.2)  # play_sound returns when playback STARTS (Lab 3)
        else:
            voice = self.laptop_voice()
            if voice:
                voice(text)

    def laptop_voice(self):
        if self._laptop_voice is None:
            try:
                if sys.platform == "win32":
                    import comtypes.client
                    sapi = comtypes.client.CreateObject("SAPI.SpVoice")
                    self._laptop_voice = lambda text: sapi.Speak(text)
                else:
                    import pyttsx3
                    engine = pyttsx3.init()

                    def voice(text):
                        engine.say(text)
                        engine.runAndWait()
                    self._laptop_voice = voice
            except Exception as error:
                print(f"(no laptop voice: {error})")
                self._laptop_voice = False
        return self._laptop_voice


ROBOT_SOUNDS_DIR = "/tmp/reachy_mini_sounds"  # where the robot's daemon keeps uploaded sounds


def cache_path(text):
    key = hashlib.sha1(f"{C.TTS_VOICE}|{text}".encode()).hexdigest()[:16]
    return os.path.join(C.TTS_CACHE_DIR, f"{key}.wav")


def render_tts(text, path):
    """OpenAI text-to-speech into the cache (pre-render scripted lines with prerender_tts.py)."""
    try:
        with client().audio.speech.with_streaming_response.create(
                model=TTS_MODEL, voice=C.TTS_VOICE, input=text, response_format="wav",
                instructions="Warm, playful orchestra conductor talking to 12-year-olds. Clear and not too fast.",
        ) as response:
            response.stream_to_file(path)
    except Exception as error:
        print(f"  (TTS failed, using laptop voice: {error})")
        if os.path.exists(path):
            os.remove(path)


def wav_seconds(path):
    """Length of a WAV from its file size: streamed WAVs often have a placeholder header length (Lab 3)."""
    with wave.open(path) as w:
        bytes_per_second = w.getframerate() * w.getnchannels() * w.getsampwidth()
    return max(0.0, (os.path.getsize(path) - 44) / bytes_per_second)


def write_wav(path, audio, sample_rate):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def _laptop_play(audio, sample_rate):
    path = os.path.abspath("last_notes.wav")
    write_wav(path, audio, sample_rate)
    _laptop_play_file(path)


def _laptop_play_file(path):
    if sys.platform == "win32":
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)


# ---------------------------------------------------------------- dry run (no robot)

class _FakeMedia:
    """Frames for --dry-run / --sim: the laptop camera (--webcam), a photo (--plate-image), or none."""

    def __init__(self, plate_image=None, webcam=None):
        self.plate_image = plate_image
        self.webcam = webcam
        self._capture = None
        self._latest = None
        self._error = None
        self._lock = threading.Lock()
        if webcam is not None:
            # The camera gets its own thread, which opens it and keeps reading it. On Windows, opening it on
            # the main thread failed once the robot SDK and the voice had set up COM there (DirectShow cannot
            # start in that thread). A camera read continuously also always gives a current image.
            opened = threading.Event()
            threading.Thread(target=self._camera_thread, args=(opened,), daemon=True).start()
            opened.wait(30)
            if self._error:
                raise SystemExit(self._error)

    def _camera_thread(self, opened):
        try:
            self._capture = open_webcam(self.webcam)
        except SystemExit as error:
            self._error = str(error)
            opened.set()
            return
        opened.set()
        while True:
            ok, frame = self._capture.read()
            if ok:
                with self._lock:
                    self._latest = frame
            else:
                time.sleep(0.05)

    def get_frame(self):
        import cv2
        if self.webcam is not None:
            for _ in range(40):  # up to 2 s for the first frame
                with self._lock:
                    if self._latest is not None:
                        return self._latest.copy()
                time.sleep(0.05)
            return None
        if self.plate_image:
            return cv2.imread(self.plate_image)
        return None


def open_webcam(index):
    """A laptop or USB camera at the highest resolution it supports (more pixels per stud).
    Index 0 is usually the built-in camera, 1 a USB webcam."""
    import cv2
    api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    # Largest first. 1280 x 960 before 1280 x 720: on a 4:3 camera like the Logitech C270, 720 is a crop of
    # the full picture and can cut off the markers.
    for size in ((1920, 1080), (1280, 960), (1280, 720), None):
        capture = cv2.VideoCapture(index, api)
        for _ in range(5):  # another program may be releasing the camera: retry for a few seconds
            if capture.isOpened():
                break
            time.sleep(1.0)
            capture = cv2.VideoCapture(index, api)
        if not capture.isOpened():
            raise SystemExit(f"Could not open camera {index}. Close other programs using it (another "
                             "calibrate.py or run_mimi.py, Zoom, Teams, the Camera app), or try another --webcam number.")
        if size:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        ok = False
        for _ in range(10):  # first frames are dark while the exposure settles
            ok, frame = capture.read()
        if ok and size and (frame.shape[1], frame.shape[0]) != size and size != (1920, 1080):
            ok = False  # the camera silently gave another size (e.g. 720 for 960): try the next one
        if ok:
            print(f"camera {index}: {frame.shape[1]} x {frame.shape[0]}")
            return capture
        capture.release()
    raise SystemExit(f"Camera {index} opens but sends no image. Try another --webcam number.")



class SimMini:
    """--sim: the simulated robot's motion, with frames from --plate-image (the sim scene has no plate)."""

    def __init__(self, mini, plate_image=None, webcam=None):
        self._mini = mini
        self.media = _FakeMedia(plate_image, webcam)

    def __getattr__(self, name):  # motion and every other SDK call go to the simulator
        return getattr(self._mini, name)


class FakeMini:
    """Stands in for ReachyMini with --dry-run: no motion, frames from --plate-image, sound on the laptop."""

    def __init__(self, plate_image=None, webcam=None):
        self.media = _FakeMedia(plate_image, webcam)

    def goto_target(self, **kwargs):
        time.sleep(min(kwargs.get("duration", 0.5), 0.3))

    def set_target(self, **kwargs):
        pass

    def __getattr__(self, name):  # any other SDK call is a no-op
        return lambda *args, **kwargs: None
