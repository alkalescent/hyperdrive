"""Daily Bitcoin block counts and difficulty from the network's own headers.

A block header is 80 bytes that prove themselves. It names the header before it,
its double SHA-256 falls under the target it states, and that target follows the
retarget rule. Headers can therefore come from any node, with no account, key, or
license. This module asks a few nodes for the headers after a compiled checkpoint,
holds each one to those rules, and counts blocks per UTC day.
"""

import logging
import os
import random
import socket
import struct
from collections.abc import Iterable, Iterator
from hashlib import sha256
from itertools import islice, zip_longest
from operator import attrgetter
from statistics import median_high
from time import monotonic, time
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import requests

from . import Constants as C
from .Constants import PathFinder

LOGGER = logging.getLogger(__name__)

# Main network values from Bitcoin Core's src/kernel/chainparams.cpp
MAGIC = bytes.fromhex("f9beb4d9")
PORT = 8333
DNS_SEEDS = (
    "dnsseed.bluematt.me",
    "dnsseed.emzy.de",
    "seed.bitcoin.jonasschnelli.ch",
    "seed.bitcoin.sprovoost.nl",
    "seed.bitcoin.wiz.biz",
    "seed.btc.petertodd.net",
    "seed.mainnet.achownodes.org",
)
DAY = 24 * 60 * 60
HALVING_BLOCKS = 210_000
RETARGET_BLOCKS = 2016
RETARGET_SECONDS = 14 * DAY
BLOCKS_PER_DAY = RETARGET_BLOCKS // 14  # the pace the difficulty rule aims for
EASIEST_TARGET = 0xFFFF << 208  # difficulty 1
HASHES_PER_DIFFICULTY = 2**32  # tries a block takes on average at difficulty 1
FIRST_SUBSIDY = 50  # coins per block before the first halving

# Peer-to-peer protocol
PROTOCOL_VERSION = 70015
USER_AGENT = b"/headers:1.0/"
HEADER_SIZE = 80
MAX_HEADERS = 2000  # a node sends no more in one message
MAX_PAYLOAD = 4_000_000  # the size limit nodes hold each other to
HEADER_FIELDS = np.dtype(
    [
        ("version", "<i4"),
        ("previous", "V32"),
        ("merkle_root", "V32"),
        ("time", "<u4"),
        ("bits", "<u4"),
        ("nonce", "<u4"),
    ]
)

# Used when no node answers. The terms allow automated production use without
# an account: https://www.publicnode.com/terms
RPC_URL = "https://bitcoin-rpc.publicnode.com"
RPC_BATCH = 100
RPC_OVERLAP = 6  # blocks read again, in case the last ones were replaced

CONNECT_TIMEOUT = 5
MESSAGE_TIMEOUT = 10
MAX_NODES = 12
ENOUGH_NODES = 3
MAX_CLOCK_DRIFT = 2 * 60 * 60  # how far ahead nodes let a block's time run
MAX_TIP_AGE = 6 * 60 * 60  # a chain that ends earlier is missing blocks
MAX_SYNC_AGE = 10 * 60  # metrics read within this time share one sync


class HeaderError(Exception):
    """A header breaks a consensus rule, or a node sent something else."""


class Checkpoint(NamedTuple):
    """A block in the chain and what the rules need to judge the next one.

    Attributes:
        height: Number of blocks before this one.
        hash: Block hash, as explorers print it.
        bits: Target of the block, in compact form.
        period_start: Time of the first block in the block's difficulty period.
        times: Times of the last 11 blocks, this one included.
        work: Expected number of hashes behind the chain up to this block.
    """

    height: int
    hash: str
    bits: int
    period_start: int
    times: tuple[int, ...]
    work: int


GENESIS = Checkpoint(
    height=0,
    hash="000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f",
    bits=0x1D00FFFF,
    period_start=1231006505,
    times=(1231006505,),
    work=0x100010001,
)

# The last block of bitcoin_days.csv. scripts/update_bitcoin_days.py prints it.
CHECKPOINT = Checkpoint(
    height=980994,
    hash="00000000000000000001446835414080a4cdb1d41bb9757b99a4d53d13b16aac",
    bits=386012937,
    period_start=1797059800,
    times=(
        1797803707,
        1797807014,
        1797807525,
        1797807664,
        1797807957,
        1797808321,
        1797808969,
        1797809608,
        1797810218,
        1797810521,
        1797811045,
    ),
    work=109638150681049305687679907028,
)


def hash_twice(data: bytes) -> bytes:
    """Hash data the way Bitcoin does, with SHA-256 applied twice."""
    return sha256(sha256(data).digest()).digest()


def get_target(bits: int) -> int:
    """Expand a compact target into the number a block hash must not exceed."""
    return (bits & 0x007FFFFF) << 8 * ((bits >> 24) - 3)


def get_difficulty(bits: int) -> float:
    """Express a compact target as a multiple of the easiest one's difficulty."""
    return EASIEST_TARGET / get_target(bits)


def get_next_bits(bits: int, seconds: int) -> int:
    """Get the compact target that follows a finished difficulty period.

    Args:
        bits: Compact target of the finished period.
        seconds: Time between the period's first and last blocks.

    Returns:
        The compact target every block of the next period has to state.
    """
    seconds = min(max(seconds, RETARGET_SECONDS // 4), RETARGET_SECONDS * 4)
    target = min(get_target(bits) * seconds // RETARGET_SECONDS, EASIEST_TARGET)
    size = (target.bit_length() + 7) // 8
    digits = target >> 8 * (size - 3)
    if digits & 0x00800000:
        # The top bit is a sign, so the number moves down one byte.
        digits >>= 8
        size += 1
    return size << 24 | digits


def get_supply(blocks: pd.Series) -> pd.Series:
    """Get the coins issued by the time the chain has a number of blocks.

    Args:
        blocks: Number of blocks in the chain, the genesis block included.

    Returns:
        Coins the subsidy schedule has issued.
    """
    subsidy = FIRST_SUBSIDY / 2.0 ** (blocks // HALVING_BLOCKS)
    finished_eras = 2 * HALVING_BLOCKS * (FIRST_SUBSIDY - subsidy)
    return finished_eras + blocks % HALVING_BLOCKS * subsidy


class Chain:
    """Headers after a checkpoint, each held to the consensus rules.

    Attributes:
        headers: Raw headers, oldest first.
        heights: Height of each block, by its hash.
        height: Height of the last block.
        times: Times of the checkpoint's last blocks and of every header.
        work: Expected number of hashes behind the whole chain.
    """

    def __init__(self, checkpoint: Checkpoint) -> None:
        """Start a chain that ends at the checkpoint.

        Args:
            checkpoint: Block the first header has to follow.
        """
        self.checkpoint = checkpoint
        self.headers: list[bytes] = []
        self.tip = bytes.fromhex(checkpoint.hash)[::-1]
        self.heights = {self.tip: checkpoint.height}
        self.height = checkpoint.height
        self.bits = checkpoint.bits
        self.period_start = checkpoint.period_start
        self.times = list(checkpoint.times)
        self.work = checkpoint.work

    def append(self, header: bytes) -> None:
        """Check one header against the rules and add it to the end.

        Args:
            header: Raw header of the next block.

        Raises:
            HeaderError: If the header breaks a rule.
        """
        height = self.height + 1
        if len(header) != HEADER_SIZE:
            raise HeaderError(f"Block {height} has a header of {len(header)} bytes.")
        block_hash = hash_twice(header)
        block_time, bits = struct.unpack_from("<II", header, 68)
        starts_period = height % RETARGET_BLOCKS == 0
        if starts_period:
            seconds = self.times[-1] - self.period_start
            expected_bits = get_next_bits(self.bits, seconds)
        else:
            expected_bits = self.bits

        if header[4:36] != self.tip:
            raise HeaderError(f"Block {height} does not follow the block before it.")
        if bits != expected_bits:
            raise HeaderError(f"Block {height} breaks the difficulty rule.")
        if int.from_bytes(block_hash, "little") > get_target(bits):
            raise HeaderError(f"Block {height} has no valid proof of work.")
        if block_time <= median_high(self.times[-11:]):
            raise HeaderError(f"Block {height} is dated before the blocks behind it.")
        if block_time > time() + MAX_CLOCK_DRIFT:
            raise HeaderError(f"Block {height} is dated in the future.")

        self.headers.append(header)
        self.tip = block_hash
        self.heights[block_hash] = self.height = height
        self.bits = bits
        self.times.append(block_time)
        self.work += 2**256 // (get_target(bits) + 1)
        if starts_period:
            self.period_start = block_time

    def extend(self, headers: Iterable[bytes]) -> "Chain":
        """Add headers where they attach and skip the ones already here.

        Args:
            headers: Raw headers, oldest first.

        Returns:
            This chain, or a new one when the headers leave it before its end.

        Raises:
            HeaderError: If a header breaks a rule or attaches to no known block.
        """
        chain = self
        for header in headers:
            if hash_twice(header) in chain.heights:
                continue
            parent = chain.heights.get(header[4:36])
            if parent is not None and parent < chain.height:
                kept = chain.headers[: parent - chain.checkpoint.height]
                chain = Chain(chain.checkpoint).extend(kept)
            chain.append(header)
        return chain

    def get_locator(self) -> list[bytes]:
        """Get recent block hashes and the checkpoint's, newest first.

        A node answers with the headers after the first one it knows, so a chain
        whose last blocks were replaced still gets the ones that replaced them.
        """
        hashes = list(self.heights)
        return hashes[:-11:-1] + hashes[:1]

    def is_current(self) -> bool:
        """Check that the last block is recent enough for no day to be missing."""
        return time() - self.times[-1] < MAX_TIP_AGE

    def get_checkpoint(self) -> Checkpoint:
        """Get the checkpoint that lets another chain start where this one ends."""
        return Checkpoint(
            height=self.height,
            hash=self.tip[::-1].hex(),
            bits=self.bits,
            period_start=self.period_start,
            times=tuple(self.times[-11:]),
            work=self.work,
        )

    def get_days(self) -> pd.DataFrame:
        """Count the blocks of every finished UTC day since the checkpoint's day.

        A block belongs to the day its header states. A new block can still be
        dated yesterday until six of the last 11 are dated today, so yesterday's
        count may grow for about an hour after midnight.

        Returns:
            DataFrame with the number of blocks in the chain at the end of each
            day and the compact target of the day's last block.
        """
        fields = np.frombuffer(b"".join(self.headers), dtype=HEADER_FIELDS)
        times = np.append(self.checkpoint.times[-1], fields["time"])
        bits = np.append(self.checkpoint.bits, fields["bits"])
        blocks = pd.Series(bits, index=pd.to_datetime(times, unit="s"))
        days = blocks.resample("D").agg(**{C.BLOCKS: "size", C.BITS: "last"})
        midnight = pd.Timestamp(time() // DAY * DAY, unit="s")
        days = days[days.index < midnight]
        days[C.BLOCKS] = days[C.BLOCKS].cumsum() + self.checkpoint.height
        days[C.BITS] = days[C.BITS].ffill().astype("int64")
        return days.reset_index(names=C.TIME)


class Peer:
    """A connection to one Bitcoin node that asks it for headers only."""

    def __init__(self, connection: socket.socket) -> None:
        """Wrap an open connection.

        Args:
            connection: Socket connected to the node's peer-to-peer port.
        """
        self.connection = connection

    def send(self, command: str, payload: bytes) -> None:
        """Send one protocol message.

        Args:
            command: Name of the message.
            payload: Content of the message.
        """
        head = struct.pack("<12sI", command.encode(), len(payload))
        self.connection.sendall(MAGIC + head + hash_twice(payload)[:4] + payload)

    def read(self, size: int, deadline: float) -> bytes:
        """Read an exact number of bytes.

        Args:
            size: Number of bytes to read.
            deadline: Monotonic time by which they have to arrive.

        Returns:
            The bytes read.

        Raises:
            HeaderError: If the node closes the connection before then.
            TimeoutError: If the deadline passes.
        """
        data = b""
        while len(data) < size:
            seconds = deadline - monotonic()
            if seconds <= 0:
                raise TimeoutError("The node took too long to answer.")
            self.connection.settimeout(seconds)
            piece = self.connection.recv(size - len(data))
            if not piece:
                raise HeaderError("The node closed the connection mid-message.")
            data += piece
        return data

    def wait_for(self, command: str) -> bytes:
        """Read messages until one has the wanted name.

        Args:
            command: Name of the message to wait for.

        Returns:
            Content of that message.

        Raises:
            HeaderError: If the node sends something other than whole messages.
            TimeoutError: If the message does not arrive in time.
        """
        deadline = monotonic() + MESSAGE_TIMEOUT
        while True:
            head = self.read(24, deadline)
            magic, name, size, checksum = struct.unpack("<4s12sI4s", head)
            if magic != MAGIC or size > MAX_PAYLOAD:
                raise HeaderError("The node does not speak the Bitcoin protocol.")
            payload = self.read(size, deadline)
            if hash_twice(payload)[:4] != checksum:
                raise HeaderError("The node sent a message with a wrong checksum.")
            if name.rstrip(b"\0") == command.encode():
                return payload

    def shake_hands(self) -> None:
        """Trade version messages, which a node wants before any request."""
        no_address = bytes(26)
        version = struct.pack("<iQq", PROTOCOL_VERSION, 0, int(time()))
        nonce = random.randbytes(8)
        agent = bytes([len(USER_AGENT)]) + USER_AGENT
        # No blocks to offer, and no wish to hear about transactions.
        height_and_relay = bytes(5)
        self.send(
            "version", version + no_address * 2 + nonce + agent + height_and_relay
        )
        self.wait_for("version")
        self.send("verack", b"")
        self.wait_for("verack")

    def get_headers(self, locator: list[bytes]) -> list[bytes]:
        """Ask for the headers after the newest block both sides know.

        Args:
            locator: Block hashes to look for, newest first.

        Returns:
            Up to 2,000 raw headers, oldest first.

        Raises:
            HeaderError: If the reply is not a whole list of headers.
        """
        request = struct.pack("<IB", PROTOCOL_VERSION, len(locator))
        no_stop = bytes(32)
        self.send("getheaders", request + b"".join(locator) + no_stop)
        payload = self.wait_for("headers")
        if payload[:1] == b"\xfd":
            # A count above 252 takes the two bytes after this marker.
            count, start = int.from_bytes(payload[1:3], "little"), 3
        else:
            count, start = int.from_bytes(payload[:1], "little"), 1
        # An empty transaction count, one byte long, follows each header.
        step = HEADER_SIZE + 1
        if len(payload) != start + count * step:
            raise HeaderError("The node sent an incomplete list of headers.")
        return [
            payload[index : index + HEADER_SIZE]
            for index in range(start, len(payload), step)
        ]


class HeaderClient:
    """Keeps a checked copy of the network's headers up to date.

    Attributes:
        finder: Path builder for the saved headers and the compiled days.
        chain: Headers from the last sync, or None before the first.
        synced: Time of the last sync.
    """

    def __init__(self) -> None:
        """Initialize the client without contacting the network."""
        self.finder = PathFinder()
        self.chain: Chain | None = None
        self.synced = 0.0

    def load(self) -> Chain:
        """Read the headers saved by an earlier run.

        Returns:
            The saved chain, or an empty one that starts at the checkpoint.
        """
        chain = Chain(CHECKPOINT)
        path = self.finder.get_headers_path()
        if os.path.exists(path):
            with open(path, "rb") as file:
                data = file.read()
            headers = (
                data[index : index + HEADER_SIZE]
                for index in range(0, len(data), HEADER_SIZE)
            )
            try:
                chain = chain.extend(headers)
            except HeaderError as e:
                # The headers before the bad one passed and stay in the chain.
                LOGGER.warning("%s is only good up to a point: %s", path, e)
        return chain

    def save(self, chain: Chain) -> None:
        """Write a chain's headers for the next run.

        Args:
            chain: Chain to save.
        """
        path = self.finder.get_headers_path()
        self.finder.make_path(path)
        with open(path, "wb") as file:
            file.write(b"".join(chain.headers))

    def find_nodes(self) -> Iterator[str]:
        """Look up node addresses, taking turns between the DNS seeds.

        Yields:
            IPv4 addresses, in random order.
        """
        found = []
        for seed in random.sample(DNS_SEEDS, len(DNS_SEEDS)):
            try:
                answers = socket.getaddrinfo(
                    seed, PORT, socket.AF_INET, socket.SOCK_STREAM
                )
            except OSError as e:
                LOGGER.warning("%s gave no nodes: %s", seed, e)
                continue
            addresses = sorted({str(answer[4][0]) for answer in answers})
            found.append(random.sample(addresses, len(addresses)))
        for turn in zip_longest(*found):
            yield from filter(None, turn)

    def ask_node(self, address: str, chain: Chain) -> Chain:
        """Extend a chain with the headers one node has.

        Args:
            address: IP address of the node.
            chain: Chain to extend.

        Returns:
            The extended chain, or a new one if the node's blocks leave it.

        Raises:
            HeaderError: If the node sends a bad header or a broken message.
            OSError: If the node cannot be reached or stops answering.
        """
        with socket.create_connection((address, PORT), CONNECT_TIMEOUT) as connection:
            peer = Peer(connection)
            peer.shake_hands()
            while True:
                height = chain.height
                headers = peer.get_headers(chain.get_locator())
                chain = chain.extend(headers)
                if len(headers) < MAX_HEADERS or chain.height <= height:
                    return chain

    def call_rpc(self, method: str, params: list[list[Any]]) -> list[Any]:
        """Call a method of the fallback node several times in one request.

        Args:
            method: Name of the method.
            params: Parameters of each call.

        Returns:
            Result of each call, in order.

        Raises:
            HeaderError: If a call has no result.
            requests.RequestException: If the request fails.
        """
        calls = [
            {"jsonrpc": "1.0", "id": index, "method": method, "params": values}
            for index, values in enumerate(params)
        ]
        response = requests.post(RPC_URL, json=calls, timeout=C.API_TIMEOUT)
        response.raise_for_status()
        replies = response.json()
        if isinstance(replies, list):
            results = {reply["id"]: reply.get("result") for reply in replies}
            if all(results.get(index) is not None for index in range(len(calls))):
                return [results[index] for index in range(len(calls))]
        raise HeaderError(f"{RPC_URL} gave no result for {method}.")

    def ask_rpc(self, chain: Chain) -> Chain:
        """Extend a chain with the headers the fallback node has.

        Args:
            chain: Chain to extend.

        Returns:
            The extended chain, or a new one if the node's blocks leave it.
        """
        last = self.call_rpc("getblockcount", [[]])[0]
        first = max(chain.height - RPC_OVERLAP, chain.checkpoint.height) + 1
        for start in range(first, last + 1, RPC_BATCH):
            heights = range(start, min(start + RPC_BATCH, last + 1))
            hashes = self.call_rpc("getblockhash", [[height] for height in heights])
            headers = self.call_rpc(
                "getblockheader", [[name, False] for name in hashes]
            )
            chain = chain.extend(bytes.fromhex(header) for header in headers)
        return chain

    def sync(self) -> Chain:
        """Bring the saved headers up to date with the network.

        Returns:
            The valid chain with the most work behind it.

        Raises:
            HeaderError: If neither a node nor the fallback has current headers.
        """
        best = self.load()
        errors = []
        answers = 0
        for address in islice(self.find_nodes(), MAX_NODES):
            try:
                chain = self.ask_node(address, best)
            except (OSError, HeaderError) as e:
                errors.append(str(e))
                continue
            best = max(best, chain, key=attrgetter("work"))
            answers += best.is_current()
            if answers == ENOUGH_NODES:
                break

        if not best.is_current():
            LOGGER.warning("No Bitcoin node had current headers: %s", errors)
            chain = self.ask_rpc(best)
            best = max(best, chain, key=attrgetter("work"))
        if not best.is_current():
            raise HeaderError(
                f"The newest header found, for block {best.height}, is too old."
            )
        self.save(best)
        return best

    def get_days(self) -> pd.DataFrame:
        """Get the chain's length and target at the end of every finished day.

        Returns:
            DataFrame with one row per UTC day since the genesis block.
        """
        if self.chain is None or time() - self.synced > MAX_SYNC_AGE:
            self.chain = self.sync()
            self.synced = time()
        path = self.finder.get_bitcoin_days_path()
        compiled = pd.read_csv(path, parse_dates=[C.TIME])
        days = pd.concat([compiled, self.chain.get_days()])
        return days.drop_duplicates(C.TIME, keep="last", ignore_index=True)
