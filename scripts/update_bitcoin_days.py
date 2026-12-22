"""Rebuild the compiled table of days and print the checkpoint that ends it.

Reads every header since the genesis block, about 80 MB, and holds each one to
the consensus rules, so the table rests on nothing but those rules. Paste the
printed checkpoint over CHECKPOINT in hyperdrive/Bitcoin.py.

No schedule needs this. A run without saved headers reads all of them since the
checkpoint, 27 messages for each year of its age, so moving it only saves time.
"""

from hyperdrive import Constants as C
from hyperdrive.Bitcoin import GENESIS, Chain, HeaderClient, HeaderError

SETTLED_BLOCKS = 100  # nodes let new coins move at this depth


def main() -> int:
    """Read the whole chain, save its settled days, and print the last block."""
    client = HeaderClient()
    chain = Chain(GENESIS)
    for address in client.find_nodes():
        try:
            chain = client.ask_node(address, chain)
        except (OSError, HeaderError) as e:
            print(f"Block {chain.height}: trying another node because {e}")
        if chain.is_current():
            break
    else:
        print("No node had the whole chain.")
        return 1

    days = chain.get_days()
    days = days[days[C.BLOCKS] <= chain.height - SETTLED_BLOCKS]
    after_genesis = days[C.BLOCKS].iloc[-1] - 1
    settled = Chain(GENESIS).extend(chain.headers[:after_genesis])
    days.to_csv(client.finder.get_bitcoin_days_path(), index=False)
    print(f"CHECKPOINT = {settled.get_checkpoint()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
