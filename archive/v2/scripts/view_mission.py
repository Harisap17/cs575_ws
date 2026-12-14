"""Run the forward-walking cooperative mission in a real-time MuJoCo viewer."""

import sys

from verify_mission import main


if __name__ == "__main__":
    sys.argv.append("--render")
    raise SystemExit(main())
