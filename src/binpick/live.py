"""Watch one bin being emptied, live (Space pauses). On macOS: uv run mjpython -m binpick.live --seed 1240 [--speed 2] [--planner random]"""

import sys

from binpick.cli import run_main

if __name__ == "__main__":
    sys.exit(run_main(["--live", *sys.argv[1:]]))
