import sys
from datetime import timedelta

from hyperdrive.TimeMachine import TimeTraveller

# GitHub starts the runs of predict.yml hours late. One that starts this close to
# midnight waits for it, and any other goes ahead at once. GitHub ends a job after
# six hours, so half an hour is left for the setup and the signal.
MAX_WAIT = timedelta(hours=5.5)

time = next(filter(None, sys.argv[1:]), "00:00")
traveller = TimeTraveller()

traveller.sleep_until(time, max_wait=MAX_WAIT)
