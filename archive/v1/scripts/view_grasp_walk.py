"""Show the stabilized grasp-and-walk verification in the MuJoCo viewer."""

import sys

from verify_grasp_walk import main


if __name__ == "__main__":
    sys.argv.append("--render")
    raise SystemExit(main())
