"""Pre-render every scripted line to tts_cache/ with OpenAI text-to-speech (proposal 4.2:
"Scripted lines are pre-rendered TTS clips"). Run once with an API key; afterwards the game plays the
cached clips on the robot even with the free Ollama models, and only runtime LLM comments need live TTS.

    python tools/prerender_tts.py --api             # render the clips on this laptop
    python tools/prerender_tts.py --api --upload    # ...and copy them to the robot (do this before a session)

--upload puts every clip on the robot (ROBOT_IP in mimi/config.py), so MIMI plays its own copy and never
waits for an upload mid-game. One clip takes a few seconds on busy Wi-Fi, so the first upload can take
several minutes; clips already on the robot are skipped. They stay there until the robot reboots.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mimi import config as C  # noqa: E402
from mimi.dialogue import all_scripted_lines  # noqa: E402
from mimi.models import TTS_MODEL  # noqa: E402
from mimi.robot import cache_path, render_tts  # noqa: E402


def upload(paths):
    import requests
    url = f"http://{C.ROBOT_IP}:8000/api/media"
    try:
        on_robot = set(requests.get(f"{url}/sounds", timeout=10).json().get("files", []))
    except Exception as error:
        raise SystemExit(f"Cannot reach the robot at {C.ROBOT_IP}: {error}")
    todo = [p for p in paths if os.path.basename(p) not in on_robot]
    print(f"{len(paths) - len(todo)} clips already on the robot, uploading {len(todo)}")
    for i, path in enumerate(todo, 1):
        with open(path, "rb") as f:
            response = requests.post(f"{url}/sounds/upload", files={"file": (os.path.basename(path), f)}, timeout=60)
        response.raise_for_status()
        print(f"  [{i}/{len(todo)}] {os.path.basename(path)}")
    print("all voice clips are on the robot")


def main():
    if TTS_MODEL is None:
        raise SystemExit("Run with --api (OpenAI TTS needs OPENAI_API_KEY in .env).")
    lines = all_scripted_lines()
    for i, text in enumerate(lines, 1):
        path = cache_path(text)
        if os.path.exists(path):
            continue
        print(f"[{i}/{len(lines)}] {text}")
        render_tts(text, path)
    print(f"{len(lines)} lines in tts_cache/")
    if "--upload" in sys.argv:
        upload([p for p in (cache_path(t) for t in lines) if os.path.exists(p)])


if __name__ == "__main__":
    main()
