import sys
from datetime import timedelta

from hyperdrive.TimeMachine import TimeTraveller

# GitHub cancels a job after six hours. A run that starts most of a day late
# goes ahead at once, because it would be cancelled during a longer wait.
MAX_WAIT = timedelta(hours=5)

time = sys.argv[1] if len(sys.argv) > 1 else "00:00"
traveller = TimeTraveller()

traveller.sleep_until(time, max_wait=MAX_WAIT)
