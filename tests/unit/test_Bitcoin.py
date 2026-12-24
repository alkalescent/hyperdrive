"""Unit tests for the Bitcoin header client.

Real headers cover the halving of 2024, a difficulty change, and UTC midnight.
The other chains are mined here, at a target half of all hashes meet. No test
touches the network: every node refuses until a test sets one up.
"""

import json
import socket
import struct
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests
import responses

from hyperdrive import Bitcoin
from hyperdrive import Constants as C
from hyperdrive.Bitcoin import (
    CHECKPOINT,
    GENESIS,
    MAGIC,
    RPC_URL,
    Chain,
    Checkpoint,
    HeaderClient,
    HeaderError,
    Peer,
    get_difficulty,
    get_next_bits,
    get_supply,
    get_target,
    hash_twice,
)

# ============================================================
# Real Headers
# ============================================================


def split(text: str) -> list[bytes]:
    """Turn hex text into headers of 80 bytes."""
    data = bytes.fromhex(text)
    return [data[start : start + 80] for start in range(0, len(data), 80)]


BEFORE_HALVING = Checkpoint(
    height=839996,
    hash="00000000000000000002f0e845056295149baee9225da1c73995adc323b06b2e",
    bits=0x17034219,
    period_start=1712783853,
    times=(
        1713563348,
        1713563860,
        1713564405,
        1713565365,
        1713565582,
        1713566049,
        1713567412,
        1713568092,
        1713568594,
        1713570208,
        1713570326,
    ),
    work=36280621344388436401687609599,
)
# Blocks 839,997 to 840,001. The third is the first one dated April 20, 2024,
# and the fourth is the first one to pay half as much.
HALVING_HEADERS = split("""
    000000202e6bb023c3ad9539c7a15d22e9ae9b1495620545e8f0020000000000
    00000000ebcabb3c8b6ef47578cead9166e7c215d0d3bd6cd2bd1379b40978ce
    cb67e4520c052366194203173d9e8748
    00606328ab6a395aefddcc05c3c273e500fe2c34ab450df2cba3000000000000
    000000000bc4bd16717ffa1c30829282c5360be43fa6170b8d4100d0a6d3b1ee
    e1a937ce3205236619420317b244e557
    04000028912583914aa147b43247b01ffdca7258a4c8e76ccedc010000000000
    000000004804ada53646b8f4ac9dec0db880daac185f20ad5c0e62aa35ea34fa
    7a27db5ccd06236619420317ae7e11bf
    00e05f2aab948491071265ad552351d0ad625745668da54b0172010000000000
    000000004f89a5d73bd4d4887f25981fe81892ccafda10c27f52d6f3dd28183a
    7c411b03b7072366194203177d9863ea
    04002020a583da1c3ff29b687248ff737822f8ce4827033a2820030000000000
    00000000bcc07f8618b7b063f833100724e2b40d6ee9dfa78087bfbe5d344105
    8a63de380e082366194203176d9026cc
""")

BEFORE_RETARGET = Checkpoint(
    height=899133,
    hash="0000000000000000000049fc17a7f4733f8c812634bff80c655ac1bede9d67ab",
    bits=0x17025049,
    period_start=1747490516,
    times=(
        1748645405,
        1748645593,
        1748645863,
        1748646148,
        1748646772,
        1748647377,
        1748647448,
        1748647693,
        1748647695,
        1748648149,
        1748648967,
    ),
    work=61651370261814951119332287850,
)
# Blocks 899,134 to 899,137. The third is the first one at a new difficulty and
# the first one dated May 31, 2025.
RETARGET_HEADERS = split("""
    00000034ab679ddebec15a650cf8bf3426818c3f73f4a717fc49000000000000
    00000000adc287f95c4d616a3a3c8471ea201b573efaa638485496f10eba124b
    1a31019a63443a684950021784fc642f
    00202122c7400b3ac1df22943d7c114e8676a9e45794e3f1dc35010000000000
    00000000b2854b12d1cd58611f0129a1c879b0ea029931a74afe70a7c0479f1e
    a72138e2bc453a68495002179f168885
    0440ac2a2c4d7aff73cb182ee2316c7f9af1c2838032b031d5a4000000000000
    000000003368abaf97124bf136da6dc33ba787083cadfef3b0fbea35acaa39e2
    e9e221bdda463a6874370217c06e6876
    00209a25813c88790acacc39f37c4e081044a2a4466ba0bfd516000000000000
    00000000c294c402fc201bb88f0187ec52eb28237e7821fb87fa5d75605a5096
    9ada6f02a5503a6874370217951aee23
""")


# ============================================================
# Mined Headers
# ============================================================


def get_seconds(moment: str) -> int:
    """Turn a UTC time into the seconds a header states."""
    return int(datetime.fromisoformat(moment).replace(tzinfo=UTC).timestamp())


NOW = get_seconds("2026-06-15 12:00")
EASY_BITS = 0x207FFFFF
START = Checkpoint(
    height=500_000,
    hash="ab" * 32,
    bits=EASY_BITS,
    period_start=NOW - 900_000,
    times=(NOW - 100_000,) * 11,
    work=1000,
)


def mine(times: Iterable[int], parent: bytes = b"", label: int = 0) -> list[bytes]:
    """Make headers that pass every rule.

    Args:
        times: Time of each block.
        parent: Header the first one follows (default: the start block).
        label: Number that tells one branch from another.

    Returns:
        Raw headers, oldest first.
    """
    previous = hash_twice(parent) if parent else bytes.fromhex(START.hash)[::-1]
    root = label.to_bytes(32, "little")
    headers = []
    for moment in times:
        attempts = (
            struct.pack("<i32s32sIII", 4, previous, root, moment, EASY_BITS, nonce)
            for nonce in count()
        )
        header = next(
            attempt
            for attempt in attempts
            if int.from_bytes(hash_twice(attempt), "little") <= get_target(EASY_BITS)
        )
        headers.append(header)
        previous = hash_twice(header)
    return headers


def mine_until_now(size: int, label: int = 0) -> list[bytes]:
    """Make headers ten minutes apart, the last one from ten minutes ago."""
    return mine(range(NOW - 600 * size, NOW, 600), label=label)


# ============================================================
# Fake Network
# ============================================================


def pack_message(command: str, payload: bytes) -> bytes:
    """Wrap a payload the way the protocol does."""
    head = struct.pack("<12sI", command.encode(), len(payload))
    return MAGIC + head + hash_twice(payload)[:4] + payload


def pack_headers(headers: list[bytes]) -> bytes:
    """Make the payload of a headers message."""
    size = len(headers)
    marker = bytes([size]) if size < 0xFD else b"\xfd" + size.to_bytes(2, "little")
    return marker + b"".join(header + b"\0" for header in headers)


class FakeNode:
    """A Bitcoin node behind the socket methods the client uses.

    Attributes:
        headers: Headers the node has after the start block, oldest first.
        sent: Name and payload of each message the client sent.
        outbox: Bytes on their way to the client.
    """

    def __init__(self, headers: list[bytes], outbox: bytes = b"") -> None:
        """Start a node.

        Args:
            headers: Headers the node has after the start block.
            outbox: Bytes the client reads before any answer.
        """
        self.headers = headers
        self.sent: list[tuple[str, bytes]] = []
        self.outbox = outbox

    def __enter__(self) -> "FakeNode":
        """Open the connection."""
        return self

    def __exit__(self, *details: object) -> None:
        """Close the connection."""

    def settimeout(self, seconds: float) -> None:
        """Accept a time limit, which is never zero or less."""
        assert seconds > 0

    def recv(self, size: int) -> bytes:
        """Hand over a piece of what is on its way, or nothing at the end."""
        piece = self.outbox[: min(size, 1000)]
        self.outbox = self.outbox[len(piece) :]
        return piece

    def sendall(self, data: bytes) -> None:
        """Take a message and answer it."""
        command = data[4:16].rstrip(b"\0").decode()
        payload = data[24:]
        assert data == pack_message(command, payload)
        self.sent.append((command, payload))
        self.outbox += self.answer(command, payload)

    def answer(self, command: str, payload: bytes) -> bytes:
        """Answer the messages a node answers."""
        if command == "version":
            return pack_message("version", bytes(86)) + pack_message("wtxidrelay", b"")
        if command == "verack":
            return pack_message("verack", b"") + pack_message("ping", bytes(8))
        hashes = [hash_twice(header) for header in self.headers]
        locator = [payload[start : start + 32] for start in range(5, len(payload), 32)]
        first = next((hashes.index(name) + 1 for name in locator if name in hashes), 0)
        found = self.headers[first : first + Bitcoin.MAX_HEADERS]
        return pack_message("headers", pack_headers(found))


class ScriptedNode(FakeNode):
    """A node that sends the same bytes to whoever asks for headers."""

    def __init__(self, reply: bytes) -> None:
        """Start a node.

        Args:
            reply: Bytes to send.
        """
        super().__init__([])
        self.reply = reply

    def answer(self, command: str, payload: bytes) -> bytes:
        """Answer the messages a node answers."""
        if command == "getheaders":
            return self.reply
        return super().answer(command, payload)


def open_peer(connection: Any) -> Peer:
    """Let a fake node stand in for a socket."""
    return Peer(connection)


@pytest.fixture(autouse=True)
def nodes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, FakeNode]:
    """Replace the network, the clock, the checkpoint, and the data folder.

    Returns:
        Nodes by address, empty at first. Other addresses refuse to connect.
    """
    nodes: dict[str, FakeNode] = {}

    def look_up(seed: str, port: int, *kinds: int) -> list[tuple[Any, ...]]:
        if seed == Bitcoin.DNS_SEEDS[0] and nodes:
            return [(*kinds, 6, "", (address, port)) for address in nodes]
        raise socket.gaierror("no such host")

    def connect(address: tuple[str, int], timeout: float) -> FakeNode:
        if address[0] in nodes:
            return nodes[address[0]]
        raise ConnectionRefusedError("connection refused")

    monkeypatch.setattr(socket, "getaddrinfo", look_up)
    monkeypatch.setattr(socket, "create_connection", connect)
    monkeypatch.setattr(Bitcoin, "time", lambda: float(NOW))
    monkeypatch.setattr(Bitcoin, "CHECKPOINT", START)
    monkeypatch.chdir(tmp_path)
    return nodes


@pytest.fixture
def set_time(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    """Get a function that sets the clock to a UTC time."""

    def _set_time(moment: str) -> None:
        seconds = float(get_seconds(moment))
        monkeypatch.setattr(Bitcoin, "time", lambda: seconds)

    return _set_time


@pytest.fixture
def fallback() -> Iterable[responses.RequestsMock]:
    """Replace the fallback node's HTTP endpoint, which fails until set up."""
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        yield mock


def serve(fallback: responses.RequestsMock, headers: list[bytes]) -> None:
    """Have the fallback node answer from a list of headers."""
    by_name = {hash_twice(header)[::-1].hex(): header.hex() for header in headers}
    names = list(by_name)
    methods: dict[str, Callable[..., Any]] = {
        "getblockcount": lambda: START.height + len(names),
        "getblockhash": lambda height: names[height - START.height - 1],
        "getblockheader": lambda name, verbose: by_name[name],
    }

    def answer(request: requests.PreparedRequest) -> tuple[int, dict[str, str], str]:
        assert isinstance(request.body, bytes)
        replies = [
            {"id": call["id"], "result": methods[call["method"]](*call["params"])}
            for call in json.loads(request.body)
        ]
        # The protocol lets a batch come back in any order.
        return 200, {}, json.dumps(replies[::-1])

    fallback.add_callback(responses.POST, RPC_URL, callback=answer)


# ============================================================
# Test Classes
# ============================================================


class TestRules:
    """Tests for the consensus arithmetic."""

    @pytest.mark.parametrize(
        ("bits", "first", "last", "expected"),
        [
            # Block 32,256 brought the first change of difficulty.
            (0x1D00FFFF, 1261130161, 1262152739, 0x1D00D86A),
            # Block 2,016 would have been easier than the rules allow.
            (0x1D00FFFF, 1231006505, 1233061996, 0x1D00FFFF),
            # Block 68,544 came after less than a quarter of the planned time.
            (0x1C05A3F4, 1279008237, 1279297671, 0x1C0168FD),
            # No block did this: more than four times the planned time.
            (0x1C387F6F, 1263163443, 1269211443, 0x1D00E1FD),
            # Block 74,592 has a target whose top bit would read as a sign.
            (0x1C00BA18, 1281037595, 1281869965, 0x1C00800E),
        ],
    )
    def test_get_next_bits(
        self, bits: int, first: int, last: int, expected: int
    ) -> None:
        """Follow the retarget rule, its limits included."""
        assert get_next_bits(bits, last - first) == expected

    def test_get_difficulty(self) -> None:
        """Match the difficulty explorers print for the first block and 899,136."""
        assert get_difficulty(GENESIS.bits) == 1
        bits = int.from_bytes(RETARGET_HEADERS[2][72:76], "little")
        assert round(get_difficulty(bits) / 1e12, 2) == 126.98

    def test_get_supply(self) -> None:
        """Issue half as many coins per block after each 210,000 blocks."""
        blocks = pd.Series([0, 1, 209_999, 210_000, 210_001, 840_000, 840_001])
        assert get_supply(blocks).tolist() == [
            0,
            50,
            10_499_950,
            10_500_000,
            10_500_025,
            19_687_500,
            19_687_503.125,
        ]


class TestChain:
    """Tests for the checks on headers and the daily counts."""

    def test_accept_real_headers(self) -> None:
        """Accept the blocks around the halving and rebuild their public totals."""
        chain = Chain(BEFORE_HALVING).extend(HALVING_HEADERS[:4])
        checkpoint = chain.get_checkpoint()
        assert checkpoint.height == 840_000
        assert checkpoint.hash == (
            "0000000000000000000320283a032748cef8227873ff4872689bf23f1cda83a5"
        )
        assert checkpoint.work == 0x753BDAB0E0D745453677442B
        assert checkpoint.period_start == BEFORE_HALVING.period_start
        assert checkpoint.times[-1] == 1713571767
        assert len(checkpoint.times) == 11

    def test_checkpoint_carries_on(self) -> None:
        """Reach the same state from a checkpoint in the middle."""
        whole = Chain(BEFORE_RETARGET).extend(RETARGET_HEADERS)
        half = Chain(BEFORE_RETARGET).extend(RETARGET_HEADERS[:3])
        rest = Chain(half.get_checkpoint()).extend(RETARGET_HEADERS[3:])
        assert rest.get_checkpoint() == whole.get_checkpoint()

    def test_accept_retarget(self) -> None:
        """Hold the first block of a period to the new target."""
        chain = Chain(BEFORE_RETARGET).extend(RETARGET_HEADERS)
        assert chain.height == 899_137
        assert chain.bits != BEFORE_RETARGET.bits
        assert chain.period_start == 1748649690
        assert chain.work == 0xC73695BEDC3C149B0F9C6C78

    def test_refuse_wrong_retarget(self) -> None:
        """Refuse the real target when the period lasted an hour longer."""
        earlier = BEFORE_RETARGET.period_start - 3600
        chain = Chain(BEFORE_RETARGET._replace(period_start=earlier))
        with pytest.raises(HeaderError, match="899136 breaks the difficulty rule"):
            chain.extend(RETARGET_HEADERS)
        assert chain.height == 899_135

    def test_refuse_easier_target(self) -> None:
        """Refuse a target that changes in the middle of a period."""
        header = HALVING_HEADERS[0]
        easier = header[:72] + struct.pack("<I", GENESIS.bits) + header[76:]
        with pytest.raises(HeaderError, match="839997 breaks the difficulty rule"):
            Chain(BEFORE_HALVING).append(easier)

    def test_refuse_wrong_proof_of_work(self) -> None:
        """Refuse a real header with another nonce."""
        header = HALVING_HEADERS[0][:76] + bytes(4)
        chain = Chain(BEFORE_HALVING)
        with pytest.raises(HeaderError, match="839997 has no valid proof of work"):
            chain.append(header)
        assert chain.get_checkpoint() == BEFORE_HALVING

    def test_refuse_broken_link(self) -> None:
        """Refuse a header that skips the block before it."""
        chain = Chain(BEFORE_HALVING)
        with pytest.raises(HeaderError, match="839997 does not follow the block"):
            chain.extend(HALVING_HEADERS[1:])

    def test_refuse_other_chain(self) -> None:
        """Refuse a valid chain that never passes the checkpoint."""
        with pytest.raises(HeaderError, match="500001 does not follow the block"):
            Chain(START).extend(HALVING_HEADERS)

    def test_refuse_short_header(self) -> None:
        """Refuse a header with a byte missing."""
        with pytest.raises(HeaderError, match="839997 has a header of 79 bytes"):
            Chain(BEFORE_HALVING).append(HALVING_HEADERS[0][:79])

    def test_refuse_old_date(self) -> None:
        """Refuse a date that is not past the median of the last 11."""
        block_time = struct.unpack_from("<I", HALVING_HEADERS[0], 68)[0]
        early = BEFORE_HALVING.times[:5]
        late = Chain(BEFORE_HALVING._replace(times=(*early, *[block_time] * 6)))
        with pytest.raises(HeaderError, match="839997 is dated before the blocks"):
            late.append(HALVING_HEADERS[0])
        just = Chain(BEFORE_HALVING._replace(times=(*early, *[block_time - 1] * 6)))
        just.append(HALVING_HEADERS[0])

    def test_refuse_future_date(self, set_time: Callable[[str], None]) -> None:
        """Refuse a date more than two hours ahead."""
        set_time("2024-04-19 21:58:03")
        with pytest.raises(HeaderError, match="839997 is dated in the future"):
            Chain(BEFORE_HALVING).append(HALVING_HEADERS[0])
        set_time("2024-04-19 21:58:04")
        Chain(BEFORE_HALVING).append(HALVING_HEADERS[0])

    def test_extend_skips_known_headers(self) -> None:
        """Add only the headers that are new."""
        headers = mine_until_now(5)
        chain = Chain(START).extend(headers[:3])
        assert chain.extend(headers) is chain
        assert chain.headers == headers

    def test_extend_follows_a_fork(self) -> None:
        """Switch to other blocks without touching the chain they leave."""
        headers = mine_until_now(5)
        chain = Chain(START).extend(headers)
        others = mine([NOW - 1000, NOW - 500], parent=headers[2], label=1)
        fork = chain.extend(others)
        assert fork.headers == headers[:3] + others
        assert fork.height == chain.height
        assert chain.headers == headers

        first = mine([NOW - 100], label=2)
        assert chain.extend(first).headers == first

    def test_get_locator(self) -> None:
        """List the last ten blocks and the checkpoint, newest first."""
        assert Chain(START).get_locator()[0] == bytes.fromhex(START.hash)
        headers = mine_until_now(12)
        locator = Chain(START).extend(headers).get_locator()
        newest_first = [hash_twice(header) for header in headers[::-1]]
        assert locator == [*newest_first[:10], bytes.fromhex(START.hash)]

    def test_is_current(self) -> None:
        """Call a chain current for six hours after its last block."""
        assert Chain(START).extend(mine([NOW - 21_599])).is_current()
        assert not Chain(START).extend(mine([NOW - 21_600])).is_current()

    def test_get_days_ends_yesterday(self, set_time: Callable[[str], None]) -> None:
        """Count each day's blocks up to UTC midnight and leave out today."""
        chain = Chain(BEFORE_HALVING).extend(HALVING_HEADERS)
        set_time("2024-04-20 23:59:59")
        days = chain.get_days()
        assert days.to_dict("records") == [
            {C.TIME: pd.Timestamp("2024-04-19"), C.BLOCKS: 839_999, C.BITS: 0x17034219}
        ]
        set_time("2024-04-21 00:00:00")
        days = chain.get_days()
        assert days[C.TIME].iloc[-1] == pd.Timestamp("2024-04-20")
        assert days[C.BLOCKS].tolist() == [839_999, 840_002]

    def test_get_days_uses_the_last_target(
        self, set_time: Callable[[str], None]
    ) -> None:
        """Give each day the target of its last block."""
        set_time("2025-06-01 08:00")
        days = Chain(BEFORE_RETARGET).extend(RETARGET_HEADERS).get_days()
        assert days[C.BLOCKS].tolist() == [899_136, 899_138]
        assert days[C.BITS].tolist() == [0x17025049, 0x17023774]

    def test_get_days_without_blocks(self, set_time: Callable[[str], None]) -> None:
        """Repeat the count and the target on a day nobody found a block."""
        start = get_seconds("2026-06-11 23:50")
        chain = Chain(START._replace(times=(start,) * 11))
        # The second block is dated before the first one, on the day before.
        chain.extend(mine([start + 1200, start + 300, start + 3 * 86_400]))
        set_time("2026-06-15 12:00")
        days = chain.get_days()
        assert days[C.TIME].dt.day.tolist() == [11, 12, 13, 14]
        first = START.height + 1
        assert days[C.BLOCKS].tolist() == [first + 1, first + 2, first + 2, first + 3]
        assert days[C.BITS].tolist() == [EASY_BITS] * 4


class TestPeer:
    """Tests for the peer-to-peer messages."""

    def test_shake_hands_sends_nothing_private(self) -> None:
        """Send a version with a generic agent and no address, then a verack."""
        node = FakeNode([])
        open_peer(node).shake_hands()
        assert [command for command, _ in node.sent] == ["version", "verack"]
        version = node.sent[0][1]
        assert struct.unpack_from("<iQq", version) == (70015, 0, NOW)
        assert version[20:72] == bytes(52)
        assert version[80:] == b"\x0d/headers:1.0/" + bytes(5)

    @pytest.mark.parametrize("size", [0, 1, 252, 253, 300])
    def test_get_headers(self, size: int) -> None:
        """Read lists whose length takes one byte or three."""
        headers = [bytes([index % 256]) * 80 for index in range(size)]
        node = FakeNode(headers)
        locator = [bytes([1]) * 32, bytes([2]) * 32]
        assert open_peer(node).get_headers(locator) == headers
        request = struct.pack("<IB", 70015, 2) + b"".join(locator) + bytes(32)
        assert node.sent == [("getheaders", request)]

    @pytest.mark.parametrize(
        ("message", "error"),
        [
            (b"HTTP/1.1 400 Bad Request\r\n\r\n", "does not speak the Bitcoin"),
            # The same message on the test network.
            (
                b"\x0b\x11\x09\x07" + pack_message("headers", b"\0")[4:],
                "does not speak",
            ),
            (MAGIC + struct.pack("<12sII", b"tx", 4_000_001, 0), "does not speak"),
            (pack_message("verack", b"")[:-1] + b"\0", "wrong checksum"),
            (pack_message("headers", b"\x01" + bytes(81))[:60], "closed the conn"),
            (pack_message("headers", b"\x02" + bytes(81)), "incomplete list"),
            (pack_message("headers", b""), "incomplete list"),
            (b"", "closed the connection"),
        ],
    )
    def test_refuse_broken_messages(self, message: bytes, error: str) -> None:
        """Refuse what is not a whole list of headers."""
        with pytest.raises(HeaderError, match=error):
            open_peer(ScriptedNode(message)).get_headers([])

    def test_silent_node(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Stop waiting for a node that accepts the connection and says nothing."""
        monkeypatch.setattr(Bitcoin, "MESSAGE_TIMEOUT", 0.05)
        ours, theirs = socket.socketpair()
        with ours, theirs, pytest.raises(TimeoutError):
            Peer(ours).shake_hands()

    def test_talkative_node(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Stop waiting for a node that sends everything but the answer."""
        clock = count()
        monkeypatch.setattr(Bitcoin, "monotonic", lambda: next(clock))
        node = FakeNode([], outbox=pack_message("ping", bytes(8)) * 1000)
        with pytest.raises(TimeoutError, match="too long"):
            open_peer(node).wait_for("headers")
        assert node.outbox


class TestHeaderClient:
    """Tests for the sync and the saved headers."""

    def test_load_without_a_file(self) -> None:
        """Start at the checkpoint when nothing was saved."""
        assert HeaderClient().load().get_checkpoint() == START

    def test_save_and_load(self) -> None:
        """Read back what an earlier run saved."""
        chain = Chain(START).extend(mine_until_now(5))
        HeaderClient().save(chain)
        assert Path("data", "bitcoin", "headers.bin").stat().st_size == 400
        assert HeaderClient().load().get_checkpoint() == chain.get_checkpoint()

    @pytest.mark.parametrize("damage", ["cut short", "overwritten"])
    def test_load_damaged_file(
        self, damage: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Keep the headers before the damage."""
        client = HeaderClient()
        headers = mine_until_now(5)
        client.save(Chain(START).extend(headers))
        path = Path(client.finder.get_headers_path())
        data = path.read_bytes()
        path.write_bytes(data[:-1] if damage == "cut short" else data[:320] + bytes(80))
        assert client.load().headers == headers[:4]
        assert "only good up to a point" in caplog.text

    def test_find_nodes(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Take turns between the seeds that answer."""
        answers = {
            Bitcoin.DNS_SEEDS[1]: ["10.0.0.1", "10.0.0.2", "10.0.0.2"],
            Bitcoin.DNS_SEEDS[4]: ["10.0.1.1"],
        }

        def look_up(seed: str, port: int, *kinds: int) -> list[tuple[Any, ...]]:
            if seed in answers:
                return [(*kinds, 6, "", (address, port)) for address in answers[seed]]
            raise socket.gaierror("no such host")

        monkeypatch.setattr(socket, "getaddrinfo", look_up)
        found = list(HeaderClient().find_nodes())
        assert sorted(found) == ["10.0.0.1", "10.0.0.2", "10.0.1.1"]
        assert "10.0.1.1" in found[:2]
        assert caplog.text.count("gave no nodes") == len(Bitcoin.DNS_SEEDS) - 2

    def test_ask_node_until_the_end(
        self, nodes: dict[str, FakeNode], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ask again while the node sends full messages."""
        monkeypatch.setattr(Bitcoin, "MAX_HEADERS", 4)
        headers = mine_until_now(10)
        nodes["10.0.0.1"] = FakeNode(headers)
        chain = HeaderClient().ask_node("10.0.0.1", Chain(START))
        assert chain.headers == headers
        commands = [command for command, _ in nodes["10.0.0.1"].sent]
        assert commands == ["version", "verack"] + ["getheaders"] * 3

    def test_ask_node_stops_without_progress(
        self, nodes: dict[str, FakeNode], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Leave a node that repeats headers the chain already has."""
        monkeypatch.setattr(Bitcoin, "MAX_HEADERS", 4)
        headers = mine_until_now(4)
        node = ScriptedNode(pack_message("headers", pack_headers(headers)))
        nodes["10.0.0.1"] = node
        chain = HeaderClient().ask_node("10.0.0.1", Chain(START))
        assert chain.headers == headers
        assert len(node.sent) == 4

    def test_sync_passes_dead_and_dishonest_nodes(
        self, nodes: dict[str, FakeNode], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Take the headers from the one node that works, and save them."""
        headers = mine_until_now(5)
        nodes["10.0.0.1"] = FakeNode(headers)
        nodes["10.0.0.2"] = FakeNode(headers[1:])
        nodes["10.0.0.3"] = FakeNode([], outbox=b"HTTP/1.1 400 Bad Request\r\n\r\n")
        alive = list(nodes)
        dead = ["10.0.0.8", "10.0.0.9"]
        monkeypatch.setattr(HeaderClient, "find_nodes", lambda self: dead + alive[::-1])
        assert HeaderClient().sync().headers == headers
        assert HeaderClient().load().headers == headers

    def test_sync_keeps_the_most_work(self, nodes: dict[str, FakeNode]) -> None:
        """Prefer the longer of two valid branches, whoever answers first."""
        shorter = mine_until_now(5)
        longer = mine_until_now(6, label=1)
        nodes["10.0.0.1"] = FakeNode(shorter)
        nodes["10.0.0.2"] = FakeNode(longer)
        client = HeaderClient()
        client.save(Chain(START).extend(shorter))
        assert client.sync().headers == longer

    def test_sync_asks_three_nodes(self, nodes: dict[str, FakeNode]) -> None:
        """Stop once three nodes have answered."""
        headers = mine_until_now(3)
        nodes.update({f"10.0.0.{index}": FakeNode(headers) for index in range(8)})
        HeaderClient().sync()
        assert sum(bool(node.sent) for node in nodes.values()) == 3

    def test_sync_falls_back(
        self,
        nodes: dict[str, FakeNode],
        fallback: responses.RequestsMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Ask the fallback node when no other has current headers."""
        headers = mine_until_now(150)
        nodes["10.0.0.1"] = FakeNode(headers[:100])
        serve(fallback, headers)
        assert HeaderClient().sync().headers == headers
        assert "No Bitcoin node had current headers" in caplog.text
        # One request for the height, then hashes and headers for 56 blocks.
        assert len(fallback.calls) == 3

    def test_fallback_replaces_last_blocks(
        self, fallback: responses.RequestsMock
    ) -> None:
        """Follow the fallback node when it has other last blocks."""
        headers = mine_until_now(8)
        others = mine([NOW - 900, NOW - 600, NOW - 300], parent=headers[5], label=1)
        serve(fallback, headers[:6] + others)
        chain = HeaderClient().ask_rpc(Chain(START).extend(headers))
        assert chain.headers == headers[:6] + others

    def test_sync_without_any_source(self, fallback: responses.RequestsMock) -> None:
        """Pass on the fallback's error when nothing answers."""
        fallback.add(responses.POST, RPC_URL, status=429)
        with pytest.raises(requests.HTTPError):
            HeaderClient().sync()

    def test_sync_refuses_old_headers(self, fallback: responses.RequestsMock) -> None:
        """Fail when every source stopped hours ago, and save nothing."""
        serve(fallback, mine([NOW - 30_000]))
        with pytest.raises(HeaderError, match="for block 500001, is too old"):
            HeaderClient().sync()
        assert not Path("data", "bitcoin").exists()

    @pytest.mark.parametrize(
        "reply",
        [
            {"error": {"code": -32601, "message": "Method not found"}, "id": 0},
            [{"id": 0, "result": None, "error": {"code": -8, "message": "no block"}}],
            [],
        ],
    )
    def test_refuse_rpc_errors(
        self, reply: Any, fallback: responses.RequestsMock
    ) -> None:
        """Refuse a reply that lacks a result."""
        fallback.add(responses.POST, RPC_URL, json=reply)
        with pytest.raises(HeaderError, match="gave no result for getblockhash"):
            HeaderClient().call_rpc("getblockhash", [[1]])

    def test_get_days_shares_a_sync(
        self, nodes: dict[str, FakeNode], set_time: Callable[[str], None]
    ) -> None:
        """Sync once for the metrics of a run, and again ten minutes later."""
        node = nodes["10.0.0.1"] = FakeNode(mine_until_now(3))
        client = HeaderClient()
        client.get_days()
        messages = len(node.sent)
        client.get_days()
        assert len(node.sent) == messages
        set_time("2026-06-15 12:10:01")
        client.get_days()
        assert len(node.sent) == 2 * messages


class TestCompiledDays:
    """Tests for the table of days that ends at the checkpoint."""

    @pytest.fixture
    def days(self) -> pd.DataFrame:
        """Read the table the package ships."""
        path = HeaderClient().finder.get_bitcoin_days_path()
        return pd.read_csv(path, parse_dates=[C.TIME])

    def test_table_ends_at_the_checkpoint(self, days: pd.DataFrame) -> None:
        """Keep the table and the checkpoint in step."""
        last = days.iloc[-1]
        assert last[C.BLOCKS] == CHECKPOINT.height + 1
        assert last[C.BITS] == CHECKPOINT.bits
        seconds = CHECKPOINT.times[-1]
        assert last[C.TIME].timestamp() == seconds - seconds % 86_400

    def test_table_has_every_day(self, days: pd.DataFrame) -> None:
        """Hold one row per day since the first block, with no count falling."""
        every_day = pd.date_range("2009-01-03", days[C.TIME].iloc[-1])
        assert days[C.TIME].tolist() == every_day.tolist()
        assert days[C.BLOCKS].is_monotonic_increasing
        assert days[C.BLOCKS].iloc[0] == 1

    def test_table_matches_real_headers(self, days: pd.DataFrame) -> None:
        """Agree with the headers around the halving and the retarget."""
        table = days.set_index(C.TIME)
        assert table.loc["2024-04-19", C.BLOCKS] == 839_999
        assert table.loc["2025-05-30", C.BLOCKS] == 899_136
        assert table.loc["2025-05-30", C.BITS] == 0x17025049
        assert table.loc["2025-05-31", C.BITS] == 0x17023774

    def test_get_days_continues_the_table(
        self,
        days: pd.DataFrame,
        nodes: dict[str, FakeNode],
        monkeypatch: pytest.MonkeyPatch,
        set_time: Callable[[str], None],
    ) -> None:
        """Add the days after the checkpoint to the compiled ones."""
        easy = CHECKPOINT._replace(bits=EASY_BITS)
        monkeypatch.setattr(Bitcoin, "CHECKPOINT", easy)
        next_day = CHECKPOINT.times[-1] - CHECKPOINT.times[-1] % 86_400 + 86_400
        times = range(next_day + 600, next_day + 2 * 86_400, 600)
        parent = bytes.fromhex(CHECKPOINT.hash)[::-1]
        monkeypatch.setitem(mine.__globals__, "START", easy)
        nodes["10.0.0.1"] = FakeNode(mine(times))
        assert mine(times[:1])[0][4:36] == parent
        set_time(str(pd.Timestamp(next_day + 2 * 86_400, unit="s")))
        result = HeaderClient().get_days()
        assert len(result) == len(days) + 2
        assert result[C.TIME].is_unique
        # The 144th block of the first day is dated the second day's midnight.
        blocks = CHECKPOINT.height + 1
        assert result[C.BLOCKS].tolist()[-3:] == [blocks, blocks + 143, blocks + 287]
        assert result[C.BITS].tolist()[-3:] == [EASY_BITS] * 3
