# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

from bisect import bisect_right
from collections import OrderedDict
from itertools import accumulate
from types import ModuleType
from typing import Any, BinaryIO, Callable, Optional

import numpy as np

from megatron.energon.cache import FileStore
from megatron.energon.epathlib import EPath
from megatron.energon.flavors.common.manifest.types import ShardInfo
from megatron.energon.flavors.common.reader import IndexedSampleReader
from megatron.energon.flavors.common.sample_record import FilteredSample, IndexedRestoreKey
from megatron.energon.source_info import SourceInfo
from megatron.energon.worker_local import WorkerLocalResource


def require_vortex() -> ModuleType:
    """Import Vortex, or tell the user how to install it."""
    try:
        import vortex
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Reading .vortex datasets requires the vortex-data package: "
            "pip install 'megatron-energon[vortex]'"
        ) from e

    return vortex


def read_vortex_columns(path: EPath) -> list[str]:
    """Read the column names of a Vortex file from its footer."""
    vortex_file, handle = _open_vortex_file(path)
    try:
        return _column_names(vortex_file, path)
    finally:
        if handle is not None:
            handle.close()


def count_vortex_rows(path: EPath) -> int:
    """Read the row count of a Vortex file from its footer. This reads no row data."""
    vortex_file, handle = _open_vortex_file(path)
    try:
        return len(vortex_file)
    finally:
        if handle is not None:
            handle.close()


class _MscRangeReader:
    """Reads byte ranges of a Multi-Storage Client object for Vortex.

    This is the ``ReadBytesAt`` protocol of Vortex. Each read is a separate range request, so
    Vortex can read many segments at the same time.
    """

    def __init__(self, url: str):
        import multistorageclient as msc

        self._client, self._key = msc.resolve_storage_client(url)
        self._size = self._client.info(self._key).content_length

    def size(self) -> int:
        return self._size

    def read_at(self, offset: int, length: int) -> bytes:
        from multistorageclient.types import Range

        # Some object stores reject empty range requests.
        if length == 0:
            return b""

        return self._client.read(self._key, byte_range=Range(offset=offset, size=length))


def _open_vortex_file(path: EPath) -> tuple[Any, Optional[BinaryIO]]:
    """Open a Vortex file. Memory-map a local file, or read a remote file through EPath.

    Returns:
        The Vortex file, and the file handle to close after use (None if there is no handle).
    """
    vortex = require_vortex()

    if path.is_local():
        # With a memory map, Vortex reads segments as slices of the map, with no IO requests
        # and no copies. The page cache takes the place of the segment cache.
        return vortex.open(str(path.local_path()), memory_map=True), None

    if path.url.startswith("msc://"):
        return vortex.open_readable(_MscRangeReader(path.url)), None

    # Vortex reads through a file handle one range at a time.
    handle = path.open("rb")
    try:
        return vortex.open_readable(handle), handle
    except BaseException:
        handle.close()
        raise


def _column_names(vortex_file: Any, path: EPath) -> list[str]:
    import pyarrow as pa

    file_type = vortex_file.dtype.to_arrow_type()
    if not pa.types.is_struct(file_type):
        raise ValueError(
            f"A Vortex dataset file must hold a struct of columns, but {path} holds {file_type}"
        )

    names = [field.name for field in file_type]
    reserved = [name for name in names if name.startswith("__")]
    if reserved:
        raise ValueError(
            f"Column names that start with '__' are reserved for sample metadata, "
            f"but {path} has the columns {reserved}"
        )

    return names


# A read of a few rows of a memory-mapped chunk decodes only these rows. The cost of such a read
# grows with the rows, and above about this number of rows, Vortex decodes the full chunk. Thus a
# window that would be larger than this is a read of the full chunk.
_MAX_WINDOW_ROWS = 256

# Each read that continues a sequential read gets this factor more rows than the read before it.
_WINDOW_GROWTH = 4


class _DecodedBlock:
    """The decoded columns of the rows ``[start, stop)`` of one Vortex file.

    The columns are converted to Python values only when the first row of the block is read.
    """

    __slots__ = ("start", "stop", "_arrays", "_getters")

    def __init__(self, start: int, stop: int, arrays: list[Any]):
        self.start = start
        self.stop = stop
        self._arrays = arrays
        self._getters: Optional[list[Callable[[int], Any]]] = None

    def values(self, row: int) -> list[Any]:
        """Get the values of all columns of a row of the file, in column order."""
        getters = self._getters
        if getters is None:
            getters = self._getters = [_row_getter(array) for array in self._arrays]
            self._arrays = None

        row -= self.start
        return [get_row(row) for get_row in getters]


def _row_getter(array: Any) -> Callable[[int], Any]:
    """Make a function that gets the value of one row of an Arrow array.

    A list of numbers becomes a NumPy array for each row, which is what a training loop wants for
    tokens and embeddings. All other values become Python objects.
    """
    import pyarrow as pa

    kind = array.type

    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        values = array.values
        if _is_number(values.type) and values.null_count == 0:
            offsets = array.offsets.to_numpy()
            return _list_row_getter(values.to_numpy(), offsets, array)

    elif pa.types.is_fixed_size_list(kind):
        values = array.flatten()
        if _is_number(values.type) and values.null_count == 0:
            size = kind.list_size
            offsets = np.arange(0, (len(array) + 1) * size, size)
            return _list_row_getter(values.to_numpy(), offsets, array)

    return array.to_pylist().__getitem__


def _list_row_getter(values: np.ndarray, offsets: np.ndarray, array: Any) -> Callable[[int], Any]:
    # Copy the rows, so that each sample owns its memory: a view would keep the full decoded
    # block alive, and would be read-only.
    if array.null_count == 0:
        return lambda row: values[offsets[row] : offsets[row + 1]].copy()

    valid = array.is_valid().to_numpy(zero_copy_only=False)
    return lambda row: values[offsets[row] : offsets[row + 1]].copy() if valid[row] else None


def _is_number(kind: Any) -> bool:
    import pyarrow as pa

    return pa.types.is_integer(kind) or pa.types.is_floating(kind)


class _VortexShardReader:
    """Decodes rows of one Vortex file."""

    def __init__(self, path: EPath, columns: list[str]):
        self._columns = columns
        self._vortex_file, self._handle = _open_vortex_file(path)

        if path.is_local():
            # With a memory map, the chunks of the scan are lazy views into the map. A decode
            # does not go through the scan runtime, and can decode only some rows of a chunk.
            array = self._vortex_file.scan(columns).read_all()
            vortex = require_vortex()
            self._chunks = array.chunks() if isinstance(array, vortex.ChunkedArray) else [array]
            self.chunk_starts = list(accumulate(map(len, self._chunks), initial=0))
            self._scan = None
        else:
            # A remote read gets full segments, so the reader decodes full chunks. A repeated
            # scan does the scan setup one time, so each read only gets and decodes its chunk.
            self._chunks = None
            self.chunk_starts = [0, *(stop for _start, stop in self._vortex_file.splits())]
            self._scan = self._vortex_file.to_repeated_scan(columns)

    def __len__(self) -> int:
        return self.chunk_starts[-1]

    def decode(self, chunk_index: int, start: int, stop: int) -> _DecodedBlock:
        """Decode the rows ``[start, stop)`` of a chunk, or more rows.

        The block can hold more rows than requested, for example the full chunk.
        """
        import pyarrow as pa

        chunk_start = self.chunk_starts[chunk_index]
        chunk_stop = self.chunk_starts[chunk_index + 1]

        if self._chunks is None:
            struct = self._scan.execute(row_range=(chunk_start, chunk_stop)).to_arrow_array(
                combine_chunks=True
            )
            batch = pa.RecordBatch.from_struct_array(struct)
            return _DecodedBlock(chunk_start, chunk_stop, batch.columns)

        chunk = self._chunks[chunk_index]
        if stop - start >= chunk_stop - chunk_start:
            arrays = [chunk.field(name).to_arrow_array() for name in self._columns]
            return _DecodedBlock(chunk_start, chunk_stop, arrays)

        vortex = require_vortex()
        rows = vortex.Array.from_range(range(start - chunk_start, stop - chunk_start))
        batch = pa.RecordBatch.from_struct_array(chunk.take(rows).to_arrow_array())
        return _DecodedBlock(start, stop, batch.columns)

    def close(self) -> None:
        self._chunks = None
        self._scan = None
        self._vortex_file = None
        if self._handle is not None:
            self._handle.close()
            self._handle = None


class VortexReader(WorkerLocalResource, IndexedSampleReader[FilteredSample]):
    """Random-access reader over the rows of one or more Vortex files.

    Each row is a sample, and each column is a part of the sample.

    The reader decodes blocks of rows and keeps the most recently used blocks. A read that does
    not continue a block decodes only its row, so random reads are fast. A read that continues a
    block decodes a larger block than the block before it, up to the full chunk, so sequential
    reads, such as the slices of the dataset sampler, decode each chunk about one time.

    The files are opened lazily, so that the reader can be made before the loader forks its
    workers.
    """

    _worker_local_fields = {
        "_columns": lambda: None,
        "_suffixes": tuple,
        "_shard_readers": OrderedDict,
        "_blocks": OrderedDict,
        "_chunk_blocks": dict,
        "_last_block": lambda: None,
    }

    def __init__(
        self,
        path: EPath,
        shards: list[ShardInfo],
        *,
        block_cache_size: int = 1,
        shard_cache_size: int = 16,
        part_filter: Optional[Callable[[str], bool]] = None,
    ):
        assert shards, f"No Vortex shards found for {path}"
        assert block_cache_size >= 1 and shard_cache_size >= 1

        self.path = path
        self.shards = shards
        self.block_cache_size = block_cache_size
        self.shard_cache_size = shard_cache_size
        self.part_filter = part_filter

        # The counts come from the manifest or from the footer. The reader checks them against
        # the files when it opens them.
        self._shard_starts = list(accumulate((shard.count for shard in shards), initial=0))
        self._length = self._shard_starts[-1]

        # The columns after the part filter, and the part name suffixes of the columns.
        self._columns: Optional[list[str]] = None
        self._suffixes: tuple[str, ...] = ()
        self._shard_readers: OrderedDict[int, _VortexShardReader] = OrderedDict()

        # The decoded blocks in the order of use, and the blocks of each chunk, keyed by the
        # shard index and the chunk index.
        self._blocks: OrderedDict[_DecodedBlock, tuple[int, int]] = OrderedDict()
        self._chunk_blocks: dict[tuple[int, int], list[_DecodedBlock]] = {}

        # The shard index and the block of the last read. A sequential read mostly reads it again.
        self._last_block: Optional[tuple[int, _DecodedBlock]] = None

    def __len__(self) -> int:
        return self._length

    def __str__(self) -> str:
        return f"VortexReader(path={self.path}, num_shards={len(self.shards)})"

    @property
    def columns(self) -> list[str]:
        """The columns that the reader reads, after the part filter."""
        if self._columns is None:
            # All shards of a dataset have the same columns, so the first shard gives them.
            names = read_vortex_columns(self.shards[0].path)
            if self.part_filter is not None:
                names = [name for name in names if self.part_filter(name)]
            self._columns = names
            self._suffixes = tuple(f".{name}" for name in names)

        return self._columns

    def __getitem__(self, idx: int | str) -> FilteredSample | tuple[Any, SourceInfo]:
        column = None
        if isinstance(idx, str):
            key, _, column = idx.partition(".")
            idx = int(key)

        if not 0 <= idx < self._length:
            raise IndexError(f"Sample index {idx} out of range [0, {self._length}) in {self.path}")

        # This method is on the hot path of data loading, so the usual case has few steps.
        shard_starts = self._shard_starts
        shard_index = 0 if len(shard_starts) == 2 else bisect_right(shard_starts, idx) - 1
        row = idx - shard_starts[shard_index]
        shard_name = self.shards[shard_index].name
        columns = self._columns if self._columns is not None else self.columns

        if column:
            if column not in columns:
                raise KeyError(f"No column {column!r} in {self.shards[shard_index].path}")

            source_info = SourceInfo(
                dataset_path=self.path,
                index=idx,
                shard_name=shard_name,
                file_names=(f"{row}.{column}",),
            )
            values = self._block(shard_index, row).values(row)
            return values[columns.index(column)], source_info

        values = self._block(shard_index, row).values(row)
        row_name = str(row)

        # A dict literal is faster than a call of the FilteredSample type.
        sample: FilteredSample = {
            "__key__": str(idx),
            "__shard__": shard_name,
            "__restore_key__": IndexedRestoreKey(kind="Webdataset", index=idx),
            "__sources__": (
                SourceInfo(
                    dataset_path=self.path,
                    index=idx,
                    shard_name=shard_name,
                    file_names=tuple([row_name + suffix for suffix in self._suffixes]),
                ),
            ),
        }
        sample.update(zip(columns, values))

        return sample

    def _block(self, shard_index: int, row: int) -> _DecodedBlock:
        """Get the decoded block of a row, from the cache or else from the file."""
        last_block = self._last_block
        if last_block is not None:
            last_shard_index, block = last_block
            if last_shard_index == shard_index and block.start <= row < block.stop:
                return block

        block = self._find_block(shard_index, row)
        self._last_block = (shard_index, block)

        return block

    def _find_block(self, shard_index: int, row: int) -> _DecodedBlock:
        shard_reader = self._shard_reader(shard_index)
        chunk_starts = shard_reader.chunk_starts
        chunk_index = bisect_right(chunk_starts, row) - 1

        blocks = self._chunk_blocks.get((shard_index, chunk_index))
        if blocks is not None:
            for block in blocks:
                if block.start <= row < block.stop:
                    self._blocks.move_to_end(block)
                    return block

        # Find the block that this read continues, which can be at the end of the chunk before.
        previous = blocks
        if row == chunk_starts[chunk_index] and chunk_index > 0:
            previous = self._chunk_blocks.get((shard_index, chunk_index - 1))

        rows = 1
        for block in previous or ():
            if block.stop == row:
                rows = (block.stop - block.start) * _WINDOW_GROWTH
                break

        stop = min(row + rows, chunk_starts[chunk_index + 1])
        if rows > _MAX_WINDOW_ROWS:
            stop = chunk_starts[chunk_index + 1]
            row = chunk_starts[chunk_index]

        block = shard_reader.decode(chunk_index, row, stop)
        self._add_block(block, (shard_index, chunk_index))

        return block

    def _add_block(self, block: _DecodedBlock, key: tuple[int, int]) -> None:
        self._blocks[block] = key
        self._chunk_blocks.setdefault(key, []).append(block)

        while len(self._blocks) > self.block_cache_size:
            old_block, old_key = self._blocks.popitem(last=False)
            self._remove_from_chunk(old_block, old_key)

    def _remove_from_chunk(self, block: _DecodedBlock, key: tuple[int, int]) -> None:
        blocks = self._chunk_blocks[key]
        blocks.remove(block)
        if not blocks:
            del self._chunk_blocks[key]

    def _shard_reader(self, shard_index: int) -> _VortexShardReader:
        shard_reader = self._shard_readers.get(shard_index)
        if shard_reader is not None:
            if len(self._shard_readers) > 1:
                self._shard_readers.move_to_end(shard_index)
            return shard_reader

        shard = self.shards[shard_index]
        shard_reader = _VortexShardReader(shard.path, self.columns)
        if len(shard_reader) != shard.count:
            shard_reader.close()
            raise ValueError(
                f"The Vortex file {shard.path} has {len(shard_reader)} rows, but the dataset "
                f"expects {shard.count} rows. Prepare the dataset again with `energon prepare`."
            )

        self._shard_readers[shard_index] = shard_reader
        while len(self._shard_readers) > self.shard_cache_size:
            old_index, old_reader = self._shard_readers.popitem(last=False)
            old_reader.close()
            if self._last_block is not None and self._last_block[0] == old_index:
                self._last_block = None
            for block, key in list(self._blocks.items()):
                if key[0] == old_index:
                    del self._blocks[block]
                    self._remove_from_chunk(block, key)

        return shard_reader

    def close(self) -> None:
        self._last_block = None
        self._blocks.clear()
        self._chunk_blocks.clear()
        for shard_reader in self._shard_readers.values():
            shard_reader.close()
        self._shard_readers.clear()


class VortexFileStore(FileStore[Any]):
    """Random access to the values of a Vortex dataset.

    A key is ``"<sample index>.<column>"``, for example ``"42.text"``.
    """

    def __init__(self, path: EPath, shards: list[ShardInfo]):
        self.path = path
        self._reader = VortexReader(path, shards)

    def __getitem__(self, key: str) -> tuple[Any, SourceInfo]:
        if "." not in key:
            raise KeyError(f"A Vortex file store key must be '<index>.<column>', got {key!r}")

        return self._reader[key]

    def get_path(self) -> str:
        return str(self.path)

    def close(self) -> None:
        self._reader.close()


# The number of decoded token chunks that a token reader keeps, and the number of sequential
# reads that it follows at the same time. This is two times the default number of parallel slice
# iterators of the dataset sampler, which each read in order: when an iterator goes to its next
# chunk, the cache must not drop the current chunk of a different iterator.
_TOKEN_CACHE_SIZE = 32


class VortexTokenReader:
    """Reads ranges of tokens from a Vortex file that holds one array of numbers.

    Megatron-LM can convert the data (.bin) file of a BinIdx dataset to such a file. Row ``i`` of
    the array is token ``i`` of the data file, so the index (.idx) file stays valid.

    A read that does not continue an earlier read decodes only its tokens. A read that starts
    where an earlier read stopped decodes the full chunk and keeps it, because the next reads of
    a sequential read, such as a slice of the dataset sampler, are in the same chunk.
    """

    def __init__(self, path: EPath):
        import pyarrow as pa

        # The decoded chunks by chunk index in the order of use, and the stops of the recent
        # reads, as a set and as a ring of the same values. Only the memory-mapped path uses them.
        self._decoded: OrderedDict[int, np.ndarray] = OrderedDict()
        self._recent_stops: set[int] = set()
        self._stop_ring: list[int] = [-1] * _TOKEN_CACHE_SIZE
        self._stop_ring_position = 0

        self._vortex_file, self._handle = _open_vortex_file(path)

        arrow_type = self._vortex_file.dtype.to_arrow_type()
        if not (pa.types.is_integer(arrow_type) or pa.types.is_floating(arrow_type)):
            self.close()
            raise ValueError(
                f"A Vortex token file must hold numbers, but {path} holds {arrow_type}"
            )

        self.dtype = np.dtype(arrow_type.to_pandas_dtype())

        if path.is_local():
            # With a memory map, a chunk without compression becomes a NumPy view into the map
            # one time. A compressed chunk is decoded only for the tokens of a read.
            vortex = require_vortex()
            array = self._vortex_file.scan().read_all()
            chunks = array.chunks() if isinstance(array, vortex.ChunkedArray) else [array]
            self._chunks = [
                chunk.to_numpy(zero_copy_only=True) if chunk.id == "vortex.primitive" else chunk
                for chunk in chunks
            ]
            self._chunk_starts = list(accumulate(map(len, chunks), initial=0))
            self._scan = None
        else:
            # A repeated scan does the scan setup one time, so each read only gets and decodes
            # the segments of its rows.
            self._chunks = None
            self._chunk_starts = [0, len(self._vortex_file)]
            self._scan = self._vortex_file.to_repeated_scan()

    def __len__(self) -> int:
        return self._chunk_starts[-1]

    def read(self, start: int, count: int) -> np.ndarray:
        """Read the tokens ``[start, start + count)`` into a new, writable array."""
        stop = start + count
        chunk_starts = self._chunk_starts
        if start < 0 or stop > chunk_starts[-1]:
            raise IndexError(f"Tokens [{start}, {stop}) are out of range [0, {chunk_starts[-1]})")

        if self._chunks is None:
            if count == 0:
                return np.empty(0, dtype=self.dtype)
            array = self._scan.execute(row_range=(start, stop)).to_arrow_array(combine_chunks=True)
            return array.to_numpy(zero_copy_only=False).astype(self.dtype, copy=True)

        # This method is on the hot path of data loading, so the usual case has few steps.
        # A read is sequential if it starts where a recent read stopped. The ring holds the
        # stops of the recent reads in order, so that the oldest stop leaves the set first.
        recent_stops = self._recent_stops
        sequential = start in recent_stops
        ring_position = self._stop_ring_position
        recent_stops.discard(self._stop_ring[ring_position])
        recent_stops.add(stop)
        self._stop_ring[ring_position] = stop
        self._stop_ring_position = (ring_position + 1) % _TOKEN_CACHE_SIZE

        chunk_index = bisect_right(chunk_starts, start) - 1

        # Most reads are in one chunk. A copy of the part makes an array that the sample owns.
        if stop <= chunk_starts[chunk_index + 1]:
            return self._read_part(chunk_index, start, stop, sequential).copy()

        # Write each part into its position in the output, so there is no join step.
        tokens = np.empty(count, dtype=self.dtype)
        position = 0

        while start < stop:
            part_stop = min(stop, chunk_starts[chunk_index + 1])
            tokens[position : position + part_stop - start] = self._read_part(
                chunk_index, start, part_stop, sequential
            )
            position += part_stop - start
            start = part_stop
            chunk_index += 1

        return tokens

    def _read_part(self, chunk_index: int, start: int, stop: int, sequential: bool) -> np.ndarray:
        """Read the tokens ``[start, stop)`` of one chunk. The array can be a read-only view.

        Args:
            sequential: Whether the read continues an earlier read. Then the full chunk is
                decoded and kept.
        """
        chunk = self._chunks[chunk_index]
        chunk_start = self._chunk_starts[chunk_index]

        if isinstance(chunk, np.ndarray):
            return chunk[start - chunk_start : stop - chunk_start]

        decoded = self._decoded.get(chunk_index)
        if decoded is not None:
            self._decoded.move_to_end(chunk_index)
            return decoded[start - chunk_start : stop - chunk_start]

        if sequential:
            # A decode of the full chunk costs about as much as a few reads of its parts.
            decoded = chunk.to_arrow_array().to_numpy(zero_copy_only=False)
            self._decoded[chunk_index] = decoded
            if len(self._decoded) > _TOKEN_CACHE_SIZE:
                self._decoded.popitem(last=False)
            return decoded[start - chunk_start : stop - chunk_start]

        part = chunk.slice(start - chunk_start, stop - chunk_start)
        return part.to_arrow_array().to_numpy(zero_copy_only=False)

    def close(self) -> None:
        self._decoded.clear()
        self._recent_stops.clear()
        self._chunks = None
        self._scan = None
        self._vortex_file = None
        if self._handle is not None:
            self._handle.close()
            self._handle = None
