import pandas as pd

from hyperdrive import Constants as C
from hyperdrive.DataSource import MarketData
from hyperdrive.Exchange import Binance, Kraken
from hyperdrive.OrderGuard import OrderGuard

test = C.TEST or C.DEV

md = MarketData()
md.provider = "polygon"

signals_path = md.finder.get_signals_path()
orders_path = md.finder.get_orders_path()

# A date that was saved twice counts once
signals_df = md.reader.load_csv(signals_path).drop_duplicates(C.TIME, keep="last")
last_two_signals = signals_df[C.SIG].tail(2).to_numpy()
num_unique_signals = len(set(last_two_signals))
signal = last_two_signals[-1]
should_order = num_unique_signals > 1
# Read before switching trading on: OrderGuard lets an order leave only when the
# bucket holds the alert record of the last signal. Without it the run fails.
should_order = False  # disable trading

if should_order:
    date = signals_df[C.TIME].iloc[-1]
    side = C.BUY if signal else C.SELL
    guard = OrderGuard()
    if C.PREF_EXCHANGE == C.BINANCE:
        # Built here rather than up top because the Binance client pings on
        # construction, and that call is refused from the regions CI runs in.
        bn = Binance(testnet=test)
        base = "BTC"
        quote = "USDT" if test else "USD"
        if test:
            order = bn.order(base, quote, side, C.BINANCE_TEST_SPEND, test)
        else:
            order = guard.order_once(bn, date, base, quote, side)
        order["exchange"] = C.BINANCE
    else:
        kr = Kraken(test=test)
        base = "XXBT"
        quote = "ZUSD"
        if test:
            side = kr.get_test_side(base, quote)
            order = kr.order(base, quote, side, C.KRAKEN_TEST_SPEND, test)
        else:
            placed = guard.order_once(kr, date, base, quote, side)
            order = kr.await_order(placed["txid"][0])
        order["exchange"] = C.KRAKEN

    # The exchange only checks a test order, so there is nothing to save
    if not test:
        order_df = pd.json_normalize(order)
        # to keep track of multiple orders (from multiple exchanges),
        # order_df = pd.concat(bin_order_df, kr_order_df)
        order_df[C.TIME] = date

        orders = md.reader.update_df(orders_path, order_df, C.TIME, C.DATE_FMT)
        md.writer.update_csv(orders_path, orders)
