# Private Runtime

Some jobs can run code from a private repository in place of the files in
`encrypted/`. Two settings turn this on:

- `PRIVATE_CODE`, a secret: the repository as `owner/name`. The Renovate App
  whose ID and key are already in the secrets must be installed on it.
- `PRIVATE_JOBS`, a variable: the jobs that use it, separated by spaces. A job
  that is not named keeps its encrypted script, or does nothing if it has none.

| Name                 | Workflow        | Without it               |
| -------------------- | --------------- | ------------------------ |
| `forward`            | `predict.yml`   | nothing                  |
| `rebalance`          | `rebalance.yml` | nothing                  |
| `create_model`       | `model.yml`     | the encrypted script     |
| `optimize_portfolio` | `optimize.yml`  | the encrypted script     |
| `predict_signal`     | `predict.yml`   | the encrypted script     |

## Each Run

`scripts/run_private.py NAME` clones the latest commit of the default branch
into a temporary folder and starts `runtime/NAME.py` with the repository's root
as working folder and import path. Whatever is merged there runs next, so test
it first. The clone uses a token that reads this one repository. It is revoked
before the script starts, or ends by itself after an hour if that fails.

The script gets the settings of its workflow step, except the App's key, the
live account's keys and the files that pass values to later steps (`WITHHELD` in
`hyperdrive/PrivateRun.py`). The steps around it stay as they are: the wait
for midnight, the check for a saved signal and the order in `predict.yml`, and
the market clock in `optimize.yml`.

The workflow's log is public, so it shows only that a step started, finished or
failed. The commit and all output of the script are saved in the bucket under
`private/logs/`. The files a script saves belong in the bucket's `private/`
folder too.

A failed script fails its run, and so does a log that cannot be saved.
`forward` comes after the signal and the order, so its failure stops neither.
A run that waits for midnight starts it before the wait too.

## Rebalance

After the market's close, `rebalance` runs `runtime/decide.py` for that session.
If that decision is missing, the next run before the following close makes it,
even on a weekend, a holiday or during trading hours. It makes up only the latest
completed session. The completion object records the Eastern session date.

The script may write a target to the path in `TARGET_FILE`:

```json
{
  "id": "2026-01-02",
  "time": "2026-01-02T21:05:00+00:00",
  "weights": { "AAA": 0.6, "BBB": 0.3, "CCC": 0 }
}
```

Use the decision's Eastern session date as the `id` and a UTC `time`. A failed
run can call the script again for the same session. Keep the same `time` when
returning the same allocation and emit a target only while it can still trade.
The weights add up to at most 1. What they leave stays in cash. Every holding
must be covered, unless the last target named it (see below). A target is used
while it is at most five days old, and only once. The runner reserves the
`replaces` field for tracking missed allocations.

A run while the market is open brings the account to the latest target. It sells
first, waits up to a minute before each buy for the proceeds, buys with the cash that
is there, and records each order in the bucket. An account that owes at most 1% of its
equity has no cash to spend until its sales have paid that back. Whole shares and the
$1 minimum of an order can leave a part of it unpaid. A larger debit fails the run
before its next order, and each later one that would trade, until the debit is inside
the limit. The log in `private/logs/` then says that the account owes a loan, and a
person has to sell enough of a holding by hand.
If a run stops halfway, the next one finds its orders at the broker by their IDs
and finishes that target before it takes a newer one. Nothing else may trade in
the account, so `rebalance` switches off the pull request job that trades in the
same paper account.

A target that is wrong or does not fit the account fails the run. So does an order
that the broker refuses or does not fill completely, and a buy that buying power
leaves more than 1% of the account short. A failed catch-up still allows trading
of the saved target, and a failed trade still allows the evening decision. The
first error fails the run and any later errors are named in `private/logs/`.
A saved target that gets replaced before trading starts leaves a receipt and
fails one run. A target older than five days that lacks a trade receipt also
fails one run, even when the market is closed. This includes unfinished
allocations. The receipt retires the target so later runs can continue. If the
trade journal is unreadable, the decision can still publish and the runner can
check the displaced target again when the journal is readable.
An asset named by the last target alone is sold if the account still holds it.
An unrelated holding must be named by the new target before trading can proceed.

The schedule plans hourly starts from 11:19 UTC through 03:19 UTC on the same
Eastern weekday, and on Sunday from 15:19 UTC, so that a start hours late still
reaches Monday's session. GitHub serializes runs. A run can wait up to 90 minutes
plus one second for the bell near its actual start. Later runs read the current
clock and saved records when they leave the queue. Each job has a 240-minute
limit.

It trades Alpaca's paper account (`ALPACA_PAPER`, `ALPACA_PAPER_SECRET`). A live
account needs the variable `REBALANCE_LIVE` set to `true` and keys of its own
(`REBALANCE_ALPACA`, `REBALANCE_ALPACA_SECRET`).
