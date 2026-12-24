"""Tell a planned run of predict.yml whether the day's signal is already saved.

predict.yml saves one signal a day, after midnight UTC, so a save with today's
date is the day's signal. The last row cannot tell, because its date depends on
when the data sources close a day. The answer goes to the file that GITHUB_OUTPUT
names, as saved=true or saved=false.
"""

import os
from datetime import UTC, datetime

from hyperdrive.Storage import Store


def main() -> None:
    """Compare the date of the last save with today's, both in UTC."""
    store = Store()
    last_save = store.last_modified(store.finder.get_signals_path())
    saved = last_save.date() == datetime.now(UTC).date()
    print(f"The signal was last saved at {last_save:%Y-%m-%d %H:%M:%S} UTC.")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as file:
        file.write(f"saved={str(saved).lower()}\n")


if __name__ == "__main__":
    main()
