"""Sample data layer: the ``Blocks_0`` stream.

The stream is a 4-byte magic (``55 55 03 aa``) followed by a chain of
*sub-blocks*.  A sub-block holds the samples of one channel for one 16000-tick
block of one record; sub-blocks are stored block-major (block 0: channel 1,
channel 2, ...; block 1: ...).

Sub-block header (16 bytes)::

    int32 n        the sub-block occupies n + 4 bytes in total
    int32 check    0 for packed sub-blocks, a checksum(?) for unpacked ones
    int32 -n       redundant length (self-check)
    int32 flags    0x100 | FLAG_32BIT | FLAG_PACKED | FLAG_UNPACKED

followed by the *body* (``n - 12`` bytes).  For packed sub-blocks the body
starts with ``int32 raw_size`` (= samples * bytes per sample) and continues
with the PackBits-compressed bit planes; for unpacked sub-blocks the body is
the little-endian sample array itself.  Unpacked sub-blocks do *not* carry
FLAG_32BIT even for float32 channels: their data type is the channel's
(:class:`SubBlockIndex` fixes this up from the Map stream or from the
channel's packed sub-blocks).

Bit-plane coding (see ``docs/FORMAT.md`` for the full description):

* the buffer holds P planes of ``4 * ceil(samples / 32)`` bytes; plane p holds
  bit p of the per-sample symbol, sample i at bit ``i % 8`` of byte ``i // 8``;
* int16 channels: P = 17, symbol = ``2 * |d| + (d < 0)`` where ``d`` is the
  difference to the previous sample (the first sample is stored as-is);
* float32 channels: P = 32, symbol = IEEE-754 bit pattern of a float32
  *difference* to the previous sample (the first sample of the block is
  stored as-is), planes stored from bit 31 down to bit 0, and the samples
  of every 32-sample word in *reverse* order (sample ``32k + j`` sits at bit
  ``31 - j`` of word ``k``).  A float32 block is therefore self-contained.

All decoders are pure numpy and stateless; :class:`SubBlockIndex` maps the
sub-blocks of a file to ``(record, block, channel)`` without decoding anything.
"""
from __future__ import annotations

from .errors import AdichtionError

import struct
from dataclasses import dataclass, replace
from typing import Iterator, Optional, Sequence

import numpy as np

MAGIC = bytes.fromhex("555503aa")
HEADER_SIZE = 16
BLOCK_TICKS = 16000

FLAG_32BIT = 0x1
FLAG_PACKED = 0x4
FLAG_BASE = 0x100
FLAG_UNPACKED = 0x80000000

INT16_PLANES = 17
FLOAT32_PLANES = 32
WORD_SAMPLES = 32  # samples per 32-bit word of a bit plane


class BlocksFormatError(AdichtionError):
    pass


@dataclass(frozen=True)
class SubBlock:
    """Location of one sub-block inside the ``Blocks_0`` stream (nothing decoded)."""

    index: int          # running index in the stream
    offset: int         # offset of the 16-byte header within the stream
    body_offset: int    # offset of the body (after the header)
    body_size: int
    flags: int
    n_samples: int

    @property
    def is_float(self) -> bool:
        return bool(self.flags & FLAG_32BIT)

    @property
    def is_packed(self) -> bool:
        return bool(self.flags & FLAG_PACKED) and not (self.flags & FLAG_UNPACKED)

    @property
    def dtype(self) -> str:
        return "float32" if self.is_float else "int16"

    @property
    def sample_size(self) -> int:
        return 4 if self.is_float else 2


# -- stream walking ------------------------------------------------------------
def iter_subblocks(stream: bytes | memoryview) -> Iterator[SubBlock]:
    """Walk the sub-block chain of a ``Blocks_0`` stream (headers only)."""
    view = memoryview(stream)
    try:                # release the view even when the walk fails: it may be a window on a mapping
        if bytes(view[:4]) != MAGIC:
            raise BlocksFormatError("Blocks stream does not start with 55 55 03 aa")
        pos = 4
        idx = 0
        total = len(view)
        while pos + HEADER_SIZE <= total:
            n, _check, negn, flags = struct.unpack_from("<iiii", view, pos)
            if negn != -n or n < 12:
                raise BlocksFormatError(f"bad sub-block header at stream offset {pos}")
            body_offset = pos + HEADER_SIZE
            body_size = n - 12
            ssize = 4 if flags & FLAG_32BIT else 2
            if flags & FLAG_PACKED and not flags & FLAG_UNPACKED:
                if body_offset + 4 > total:
                    raise BlocksFormatError(f"the sub-block at stream offset {pos} is cut short")
                raw, = struct.unpack_from("<i", view, body_offset)
                if raw < 0:
                    raise BlocksFormatError(f"the sub-block at stream offset {pos} has a negative size ({raw})")
                n_samples = raw // ssize
            else:
                n_samples = body_size // ssize
            yield SubBlock(index=idx, offset=pos, body_offset=body_offset, body_size=body_size,
                           flags=flags, n_samples=n_samples)
            idx += 1
            pos += n + 4
    finally:
        view.release()


# -- PackBits ------------------------------------------------------------------
def packbits_decode(src: bytes | memoryview) -> bytes:
    """PackBits as LabChart writes it: header ``k``: 0..127 copy ``k+1`` literal
    bytes, 128..255 repeat the next byte ``257-k`` times.  Unlike Apple's
    TN1023, ``k = 128`` is *not* a no-op but a run of 129 (a signed count of
    -128 -> ``1 - n`` repeats); LabChart emits it, and treating it as a no-op
    loses 129 bytes and corrupts the upper bit planes of the block."""
    src = bytes(src)
    out = bytearray()
    i, n = 0, len(src)
    while i < n:
        k = src[i]
        i += 1
        if k < 128:
            out += src[i:i + k + 1]
            i += k + 1
        else:
            out += src[i:i + 1] * (257 - k)
            i += 1
    return bytes(out)


def packbits_encode(data: bytes) -> bytes:
    """Straightforward PackBits encoder (used by the test-suite writer)."""
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        # run?
        run = 1
        while i + run < n and run < 128 and data[i + run] == data[i]:
            run += 1
        if run >= 3:
            out.append(257 - run)
            out.append(data[i])
            i += run
            continue
        # literal until the next run of >= 3 or 128 bytes
        j = i
        while j < n and j - i < 128:
            if j + 2 < n and data[j] == data[j + 1] == data[j + 2]:
                break
            j += 1
        out.append(j - i - 1)
        out += data[i:j]
        i = j
    return bytes(out)


# -- bit planes ----------------------------------------------------------------
def plane_bytes(n_samples: int) -> int:
    return 4 * ((n_samples + 31) // 32)


def unpack_planes(buf: bytes, n_planes: int, n_samples: int, word_reversed: bool = False) -> np.ndarray:
    """Return an ``(n_planes, n_samples)`` uint8 array of bits.  Plane order is
    the storage order (the caller decides what plane 0 means).  With
    ``word_reversed`` sample ``32k + j`` is read from bit ``31 - j`` of the
    k-th little-endian 32-bit word (the float32 convention), otherwise from
    bit ``j`` (the int16 convention)."""
    pb = plane_bytes(n_samples)
    if len(buf) % n_planes == 0 and len(buf) // n_planes != pb:
        pb = len(buf) // n_planes  # trust the buffer if the padding rule ever differs
    need = n_planes * pb
    if len(buf) < need:
        buf = buf + bytes(need - len(buf))
    planes = np.frombuffer(buf, dtype=np.uint8, count=need).reshape(n_planes, pb)
    bits = np.unpackbits(planes, axis=1, bitorder="little")
    if word_reversed:
        n_words = bits.shape[1] // WORD_SAMPLES
        bits = bits[:, : n_words * WORD_SAMPLES].reshape(n_planes, n_words, WORD_SAMPLES)[:, :, ::-1].reshape(n_planes, -1)
    if bits.shape[1] < n_samples:   # the buffer's own plane size is too small for the sample count
        raise BlocksFormatError(f"{n_planes} bit planes of {pb} bytes cannot hold {n_samples} samples")
    return bits[:, :n_samples]


def decode_int16_planes(buf: bytes, n_samples: int) -> np.ndarray:
    """Decode a 17-plane sign-magnitude delta buffer to int16 counts (as int32)."""
    bits = unpack_planes(buf, INT16_PLANES, n_samples).astype(np.int64)
    m = np.zeros(n_samples, dtype=np.int64)
    for p in range(INT16_PLANES):
        m |= bits[p] << p
    d = np.where(m & 1, -(m >> 1), m >> 1)
    x = (np.cumsum(d) + 32768) % 65536 - 32768  # int16 arithmetic wraps
    return x.astype(np.int32)


def decode_float32_deltas(buf: bytes, n_samples: int) -> np.ndarray:
    """Return the stored float32 differences of a 32-plane buffer (plane 0 = bit
    31; samples reversed within each 32-bit word).  ``d[0]`` is the first
    sample itself."""
    bits = unpack_planes(buf, FLOAT32_PLANES, n_samples, word_reversed=True).astype(np.uint32)[::-1]
    v = np.zeros(n_samples, dtype=np.uint32)
    for p in range(FLOAT32_PLANES):
        v |= bits[p] << np.uint32(p)
    return v.view(np.float32)


def decode_float32(deltas: np.ndarray, prev_last: float = 0.0) -> np.ndarray:
    """Turn stored float32 differences into sample values: a running sum in
    float32 arithmetic, as LabChart does it (the values are bit-exact to the
    stored block minima/maxima).  ``prev_last`` is accepted for backwards
    compatibility and ignored: a block starts with its first sample stored
    as-is."""
    return np.cumsum(deltas.astype(np.float32), dtype=np.float32)


# -- sub-block decoding ----------------------------------------------------------
def decode_subblock(body: bytes | memoryview, sb: SubBlock, prev_last: float = 0.0) -> np.ndarray:
    """Decode one sub-block.  Returns int32 counts (int16 channels) or float32."""
    body = bytes(body)
    if not sb.is_packed:
        width = 4 if sb.is_float else 2
        if len(body) < sb.n_samples * width:
            raise BlocksFormatError(f"sub-block {sb.index}: {len(body)} bytes for {sb.n_samples} unpacked samples")
        arr = np.frombuffer(body, dtype="<f4" if sb.is_float else "<i2", count=sb.n_samples)
        return arr.astype(np.float32) if sb.is_float else arr.astype(np.int32)
    planes = FLOAT32_PLANES if sb.is_float else INT16_PLANES
    # PackBits expands at most 2 bytes into 129, so a sample count the body cannot hold is damage, found
    # before anything the size of that count is allocated
    if sb.n_samples < 0 or planes * plane_bytes(sb.n_samples) > 65 * len(body) + 129:
        raise BlocksFormatError(f"sub-block {sb.index}: {len(body)} packed bytes cannot hold {sb.n_samples} samples")
    buf = packbits_decode(body[4:])
    if sb.is_float:
        return decode_float32(decode_float32_deltas(buf, sb.n_samples), prev_last)
    return decode_int16_planes(buf, sb.n_samples)


# -- mapping sub-blocks to records/blocks/channels --------------------------------
class SubBlockIndex:
    """Maps ``(record, block, channel)`` to sub-blocks.

    ``blocks_per_record`` gives the tick count of every block of every record
    (from the Map stream). A sequential Map also gives the active channel slots
    of each record. The legacy scan falls back to a fixed channel count derived
    from the total number of sub-blocks.
    """

    def __init__(self, subblocks: Sequence[SubBlock], blocks_per_record: Sequence[Sequence[int]],
                 channel_dtypes: Optional[Sequence[str]] = None, *, n_channels: Optional[int] = None,
                 record_dtypes: Optional[Sequence[dict[int, str]]] = None):
        self.subblocks = list(subblocks)
        self.blocks_per_record = [list(b) for b in blocks_per_record]
        if n_channels is None:
            total_blocks = sum(len(b) for b in self.blocks_per_record)
            if total_blocks == 0 or len(self.subblocks) % total_blocks:
                raise BlocksFormatError(
                    f"{len(self.subblocks)} sub-blocks cannot be divided over {total_blocks} blocks")
            n_channels = len(self.subblocks) // total_blocks
        self.n_channels = n_channels
        dense = {ch: ch for ch in range(n_channels)}
        self._record_slots = ([{ch: i for i, ch in enumerate(dtypes)} for dtypes in record_dtypes]
                              if record_dtypes is not None else [dense] * len(self.blocks_per_record))
        self._stored_channels = {
            ch for blocks, slots in zip(self.blocks_per_record, self._record_slots) if blocks for ch in slots
        }
        self._record_base: list[int] = []
        base = 0
        for blocks, slots in zip(self.blocks_per_record, self._record_slots):
            self._record_base.append(base)
            base += len(blocks) * len(slots)
        if base != len(self.subblocks):
            raise BlocksFormatError("channel slots do not match the number of stored sub-blocks")
        self._fix_unpacked_dtypes(channel_dtypes, record_dtypes)
        self._check_sample_counts()

    def _fix_unpacked_dtypes(self, channel_dtypes: Optional[Sequence[str]],
                             record_dtypes: Optional[Sequence[dict[int, str]]]) -> None:
        """Unpacked float32 sub-blocks carry no 32-bit flag. Use the record's
        Map type, or the channel's packed blocks on a legacy parse."""
        if record_dtypes is None:
            dtypes = {}
            for ch in self._stored_channels:
                if channel_dtypes is not None and ch < len(channel_dtypes):
                    dtypes[ch] = channel_dtypes[ch]
                else:
                    packed = (sb for r in range(len(self.blocks_per_record))
                              for sb in self.channel_subblocks(r, ch) if sb.is_packed)
                    first = next(packed, None)
                    if first is not None:
                        dtypes[ch] = first.dtype
            record_dtypes = [dtypes] * len(self.blocks_per_record)
        for r, dtypes in enumerate(record_dtypes):
            slots = self._record_slots[r]
            for ch, dtype in dtypes.items():
                if dtype != "float32":
                    continue
                i0 = self._record_base[r] + slots[ch]
                for b in range(len(self.blocks_per_record[r])):
                    i = i0 + b * len(slots)
                    sb = self.subblocks[i]
                    if not sb.is_packed and not sb.is_float:
                        self.subblocks[i] = replace(sb, flags=sb.flags | FLAG_32BIT, n_samples=sb.body_size // 4)

    def _check_sample_counts(self) -> None:
        for r, blocks in enumerate(self.blocks_per_record):
            slots = self._record_slots[r]
            for b, ticks in enumerate(blocks):
                base = self._record_base[r] + b * len(slots)
                for ch, position in slots.items():
                    sb = self.subblocks[base + position]
                    if sb.n_samples <= 0 or ticks <= 0 or (sb.n_samples % ticks and ticks % sb.n_samples):
                        raise BlocksFormatError(
                            f"record {r} block {b} channel {ch}: {sb.n_samples} samples for {ticks} ticks")

    def get(self, record: int, block: int, channel: int) -> Optional[SubBlock]:
        slots = self._record_slots[record]
        position = slots.get(channel)
        if position is None:
            return None
        return self.subblocks[self._record_base[record] + block * len(slots) + position]

    def channel_subblocks(self, record: int, channel: int) -> list[SubBlock]:
        slots = self._record_slots[record]
        position = slots.get(channel)
        if position is None:
            return []
        start = self._record_base[record] + position
        stride = len(slots)
        return self.subblocks[start:start + len(self.blocks_per_record[record]) * stride:stride]

    def channel_dtype(self, channel: int) -> str:
        """Float32 when any sub-block of the channel is 32-bit, int16 otherwise,
        or "none" for a slot that has no stored data in any record."""
        memo = self.__dict__.setdefault("_dtype_memo", {})
        if channel not in memo:
            memo[channel] = "none"
            if self.has_data(channel):
                is_float = any(sb.is_float for r in range(len(self.blocks_per_record))
                               for sb in self.channel_subblocks(r, channel))
                memo[channel] = "float32" if is_float else "int16"
        return memo[channel]

    def samples_per_tick(self, record: int, channel: int) -> float:
        """Sampling rate relative to the record's tick rate, or zero for an inactive slot."""
        blocks = self.blocks_per_record[record]
        sb = self.get(record, 0, channel) if blocks else None
        return sb.n_samples / blocks[0] if sb is not None else 0.0

    def tick_to_sample(self, record: int, channel: int, tick: int) -> int:
        """Number of the channel's samples before ``tick`` (rounded; every channel of
        the files seen so far is sampled at the tick rate)."""
        return int(round(tick * self.samples_per_tick(record, channel)))

    def has_data(self, channel: int) -> bool:
        """Whether the channel stores samples in at least one record."""
        return channel in self._stored_channels


class ChannelSubBlockIndex:
    """Maps ``(record, block, channel)`` to sub-blocks from the Map stream's per-channel
    block index.  Each channel keeps its own blocks: a channel sampled at 1/d of the
    record's tick rate fills fewer, longer blocks than the others."""

    def __init__(self, n_channels: int, subblocks: dict[tuple[int, int], list[SubBlock]],
                 samples_per_tick: dict[tuple[int, int], float], block_ticks: dict[tuple[int, int], list[int]],
                 record_dtypes: Sequence[dict[int, str]]):
        self.n_channels = n_channels
        self._subblocks = subblocks
        self._spt = samples_per_tick
        self.subblocks = sorted((sb for sbs in subblocks.values() for sb in sbs), key=lambda sb: sb.offset)
        self._stored_channels = {ch for (_r, ch), sbs in subblocks.items() if sbs}
        self._dtypes: dict[int, str] = {}
        for (r, ch), sbs in subblocks.items():
            if record_dtypes[r].get(ch) == "float32":
                sbs[:] = [replace(sb, flags=sb.flags | FLAG_32BIT, n_samples=sb.body_size // 4)
                          if not sb.is_packed and not sb.is_float else sb for sb in sbs]
            if sbs:
                kind = "float32" if any(sb.is_float for sb in sbs) else "int16"
                if self._dtypes.get(ch) != "float32":
                    self._dtypes[ch] = kind
        self._bounds = {key: np.concatenate([[0], np.cumsum([sb.n_samples for sb in sbs])]).astype(np.int64)
                        for key, sbs in subblocks.items()}
        for (r, ch), sbs in subblocks.items():
            for b, (sb, ticks) in enumerate(zip(sbs, block_ticks[(r, ch)])):
                if sb.n_samples <= 0 or ticks <= 0 or (sb.n_samples % ticks and ticks % sb.n_samples):
                    raise BlocksFormatError(
                        f"record {r} block {b} channel {ch}: {sb.n_samples} samples for {ticks} ticks")

    def get(self, record: int, block: int, channel: int) -> Optional[SubBlock]:
        sbs = self._subblocks.get((record, channel))
        return sbs[block] if sbs is not None and 0 <= block < len(sbs) else None

    def channel_subblocks(self, record: int, channel: int) -> list[SubBlock]:
        return list(self._subblocks.get((record, channel), []))

    def channel_dtype(self, channel: int) -> str:
        return self._dtypes.get(channel, "none")

    def has_data(self, channel: int) -> bool:
        return channel in self._stored_channels

    def samples_per_tick(self, record: int, channel: int) -> float:
        return self._spt.get((record, channel), 0.0) if (record, channel) in self._subblocks else 0.0

    def tick_to_sample(self, record: int, channel: int, tick: int) -> int:
        """Samples before ``tick``.  A channel kept at every *d*-th tick has its
        sample *k* at tick ``k * d``, so ``ceil(tick / d)`` of them."""
        spt = self.samples_per_tick(record, channel)
        if spt == 0:
            return 0
        if spt < 1.0:
            d = int(round(1.0 / spt))
            return -(-int(tick) // d)
        return int(round(tick * spt))

    def sample_bounds(self, record: int, channel: int) -> np.ndarray:
        """First sample of every block of the channel, then the sample count."""
        b = self._bounds.get((record, channel))
        return b.copy() if b is not None else np.zeros(1, dtype=np.int64)
