import sys
from datetime import timedelta

from hyperdrive.TimeMachine import TimeTraveller

# predict.yml asks for a start two hours before midnight. A run with longer to
# wait is a late one of the day before and goes ahead at once. It would wait for
# the same midnight as the next run, or until GitHub cancels it after six hours.
MAX_WAIT = timedelta(hours=2)

time = next(filter(None, sys.argv[1:]), "00:00")
traveller = TimeTraveller()

traveller.sleep_until(time, max_wait=MAX_WAIT)
