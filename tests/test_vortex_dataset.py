# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

"""This module defines tests for Vortex datasets."""

import gc
import logging
import sys
import tempfile
import unittest
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from click.testing import CliRunner

from megatron.energon import (
    Cooker,
    CrudeSample,
    DefaultCrudeVortexShardListDatasetFactory,
    DefaultTaskEncoder,
    Sample,
    WorkerConfig,
    basic_sample_keys,
    edataclass,
    get_loader,
    get_savable_loader,
    get_train_dataset,
    get_val_dataset,
    stateless,
)
from megatron.energon.epathlib import EPath
from megatron.energon.flavors.dataset_type import EnergonDatasetType, get_dataset_type
from megatron.energon.flavors.vortex import VortexReader
from megatron.energon.tools.prepare import command as prepare_command
from tests.epath_s3_emulator import setup_s3_emulator

try:
    import pyarrow as pa
    import vortex
except ImportError:
    vortex = None

# Speed up tests significantly by reducing the torch status check interval for broken worker shutdown
try:
    torch.utils.data._utils.worker.MP_STATUS_CHECK_INTERVAL = 0.1
    torch.utils.data._utils.MP_STATUS_CHECK_INTERVAL = 0.1
except AttributeError:
    pass

# More than two Vortex chunks of 8192 rows, so that reads cross chunk boundaries.
NUM_ROWS = 20_000


@edataclass
class RowSample(Sample):
    id: int
    text: str
    tokens: Optional[np.ndarray]


@stateless()
def cook_row(sample: CrudeSample) -> RowSample:
    return RowSample(
        **basic_sample_keys(sample),
        id=sample["id"],
        text=sample["text"],
        tokens=sample["tokens"],
    )


class RowTaskEncoder(DefaultTaskEncoder):
    cookers = [Cooker(cook=cook_row)]


@stateless()
def cook_id_only(sample: CrudeSample) -> RowSample:
    # The other columns are filtered out, so they must not be read.
    assert "text" not in sample and "tokens" not in sample
    return RowSample(**basic_sample_keys(sample), id=sample["id"], text="", tokens=None)


class IdOnlyTaskEncoder(DefaultTaskEncoder):
    cookers = [Cooker(cook=cook_id_only, part_filter=lambda part: part == "id")]


@edataclass
class ValuesSample(Sample):
    values: dict


@stateless()
def cook_values(sample: CrudeSample) -> ValuesSample:
    values = {key: value for key, value in sample.items() if not key.startswith("__")}
    return ValuesSample(**basic_sample_keys(sample), values=values)


class ValuesTaskEncoder(DefaultTaskEncoder):
    cookers = [Cooker(cook=cook_values)]

    def batch(self, samples: list[ValuesSample]) -> list[ValuesSample]:
        return samples


def expected_tokens(row_id: int) -> np.ndarray:
    return np.arange(row_id, row_id + row_id % 7 + 1, dtype=np.int32)


def write_rows(path: Path, ids: range) -> Path:
    """Writes a Vortex file with one row per id."""
    offsets = np.cumsum([0] + [row_id % 7 + 1 for row_id in ids])
    values = np.concatenate([expected_tokens(row_id) for row_id in ids])

    table = pa.table(
        {
            "id": pa.array(list(ids), type=pa.int64()),
            "text": pa.array([f"text {row_id}" for row_id in ids]),
            "tokens": pa.ListArray.from_arrays(
                pa.array(offsets, type=pa.int32()), pa.array(values)
            ),
        }
    )
    vortex.io.write(table, str(path))
    return path


def unbatch(batches: Any) -> list[tuple[int, str, np.ndarray]]:
    return [
        (row_id, text, tokens)
        for batch in batches
        for row_id, text, tokens in zip(batch.id, batch.text, batch.tokens)
    ]


@unittest.skipIf(vortex is None, "vortex-data is not installed")
class TestVortexDataset(unittest.TestCase):
    # Set up the test fixture
    def setUp(self):
        logging.basicConfig(stream=sys.stderr, level=logging.INFO)
        warnings.simplefilter("ignore", ResourceWarning)

        # Create a temporary directory
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_path = Path(self.temp_dir.name)

        self.vortex_path = write_rows(self.dataset_path / "rows.vortex", range(NUM_ROWS))

    def tearDown(self):
        # Remove all temporary files
        gc.collect()
        self.temp_dir.cleanup()

    def assert_rows(self, rows: list[tuple[int, str, np.ndarray]], ids: range) -> None:
        assert sorted(row_id for row_id, _, _ in rows) == list(ids)

        for row_id, text, tokens in rows:
            assert text == f"text {row_id}", (row_id, text)
            assert isinstance(tokens, np.ndarray)
            assert tokens.flags.writeable
            np.testing.assert_array_equal(tokens, expected_tokens(row_id))

    def test_single_file_reads_all_rows(self):
        assert get_dataset_type(EPath(self.vortex_path)) == EnergonDatasetType.VORTEX

        # Long slices read full chunks; short slices read single rows.
        for max_samples_per_sequence in (None, 100, 1):
            with self.subTest(max_samples_per_sequence=max_samples_per_sequence):
                dataset = get_train_dataset(
                    self.vortex_path,
                    worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
                    batch_size=10,
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=max_samples_per_sequence,
                    task_encoder=RowTaskEncoder(),
                    repeat=False,
                )
                assert len(dataset) == NUM_ROWS // 10

                self.assert_rows(unbatch(get_loader(dataset)), range(NUM_ROWS))

    def test_part_filter_reads_only_requested_columns(self):
        loader = get_loader(
            get_val_dataset(
                self.vortex_path,
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
                batch_size=100,
                task_encoder=IdOnlyTaskEncoder(),
            )
        )

        assert [row_id for batch in loader for row_id in batch.id] == list(range(NUM_ROWS))

    def test_multirank_with_workers(self):
        sample_counts = Counter()
        for rank in range(2):
            dataset = get_train_dataset(
                self.vortex_path,
                worker_config=WorkerConfig(rank=rank, world_size=2, num_workers=2),
                batch_size=50,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=RowTaskEncoder(),
                repeat=False,
            )
            rows = unbatch(get_loader(dataset))
            sample_counts.update(row_id for row_id, _, _ in rows)

        assert sorted(sample_counts) == list(range(NUM_ROWS))
        assert set(sample_counts.values()) == {1}

    def test_save_restore(self):
        def new_dataset():
            return get_train_dataset(
                self.vortex_path,
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=2, seed_offset=42),
                batch_size=10,
                shuffle_buffer_size=None,
                max_samples_per_sequence=50,
                task_encoder=RowTaskEncoder(),
            )

        with get_savable_loader(new_dataset()) as loader:
            iterator = iter(loader)
            _first = [next(iterator) for _ in range(30)]
            state = loader.save_state_rank()
            expected = [next(iterator).id for _ in range(30)]

        with get_savable_loader(new_dataset()) as restored_loader:
            restored_loader.restore_state_rank(state)
            iterator = iter(restored_loader)
            restored = [next(iterator).id for _ in range(30)]

        assert restored == expected

    def test_get_samples(self):
        reader = VortexReader(EPath(self.vortex_path), block_cache_size=4)

        cases = {
            "rows across chunks": list(range(8000, 8500)),
            "scattered rows": [3, 9000, 17, 19999, 8192],
            "unsorted repeats": [7, 3, 7, 12000, 3],
            "repeat and gap": [5, 5, 7],
            "many rows of one chunk": list(range(0, 8192, 3)),
            "empty": [],
        }
        for name, indices in cases.items():
            with self.subTest(name):
                # The second read gets the rows from the decoded blocks.
                for _ in range(2):
                    samples = reader.get_samples(indices)
                    assert [sample["id"] for sample in samples] == indices
                    assert all(set(sample) == {"id", "text", "tokens"} for sample in samples)
                    self.assert_rows(
                        [(s["id"], s["text"], s["tokens"]) for s in samples],
                        sorted(indices),
                    )

        # Each row owns its tokens.
        first, second = reader.get_samples([10, 11])
        first["tokens"][:] = -1
        np.testing.assert_array_equal(second["tokens"], expected_tokens(11))
        np.testing.assert_array_equal(reader.get_samples([10])[0]["tokens"], expected_tokens(10))

        with self.assertRaises(IndexError):
            reader.get_samples([0, NUM_ROWS])

        filtered = VortexReader(EPath(self.vortex_path), part_filter=lambda part: part == "text")
        assert filtered.get_samples([2, 1]) == [{"text": "text 2"}, {"text": "text 1"}]

        reader.close()
        filtered.close()

    def test_values_with_nulls_and_nested_types(self):
        path = self.dataset_path / "nested.vortex"
        table = pa.table(
            {
                "tokens": pa.array([[1, 2], None, [3]], type=pa.list_(pa.int32())),
                "words": pa.array([["a"], [], None], type=pa.list_(pa.string())),
                "meta": pa.array([{"x": 1}, {"x": None}, None], type=pa.struct([("x", pa.int8())])),
                "score": pa.array([0.5, None, 2.0], type=pa.float64()),
            }
        )
        vortex.io.write(table, str(path))

        dataset = get_val_dataset(
            path,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
            batch_size=1,
            task_encoder=ValuesTaskEncoder(),
        )
        samples = [batch[0].values for batch in get_loader(dataset)]

        np.testing.assert_array_equal(samples[0]["tokens"], [1, 2])
        assert samples[1]["tokens"] is None
        np.testing.assert_array_equal(samples[2]["tokens"], [3])
        assert [sample["words"] for sample in samples] == [["a"], [], None]
        assert [sample["meta"] for sample in samples] == [{"x": 1}, {"x": None}, None]
        assert [sample["score"] for sample in samples] == [0.5, None, 2.0]

        # A batch read gives the same values.
        batch = VortexReader(EPath(path)).get_samples([2, 1, 0, 1])
        assert [sample["words"] for sample in batch] == [None, [], ["a"], []]
        assert batch[1]["tokens"] is None and batch[3]["tokens"] is None
        np.testing.assert_array_equal(batch[0]["tokens"], [3])
        np.testing.assert_array_equal(batch[2]["tokens"], [1, 2])

    def test_prepared_shard_directory(self):
        shard_dir = self.dataset_path / "shards"
        (shard_dir / "nested").mkdir(parents=True)
        write_rows(shard_dir / "shard_0.vortex", range(0, 30))
        write_rows(shard_dir / "nested" / "shard_1.vortex", range(30, 75))

        result = CliRunner().invoke(
            prepare_command,
            [str(shard_dir), "--split-ratio", "1,0,0", "--non-interactive", "--no-progress"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.stdout
        assert "Done. Found 75 samples." in result.stdout, result.stdout
        assert get_dataset_type(EPath(shard_dir)) == EnergonDatasetType.MANIFEST_DATASET

        for num_workers in (0, 2):
            with self.subTest(num_workers=num_workers):
                dataset = get_train_dataset(
                    shard_dir,
                    worker_config=WorkerConfig(rank=0, world_size=1, num_workers=num_workers),
                    batch_size=5,
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                    task_encoder=RowTaskEncoder(),
                    repeat=False,
                )
                self.assert_rows(unbatch(get_loader(dataset)), range(75))

        factory = DefaultCrudeVortexShardListDatasetFactory(
            EPath(shard_dir),
            training=False,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
        )
        # A batch read crosses the shards.
        reader = VortexReader(EPath(shard_dir), factory.shards)
        assert [sample["id"] for sample in reader.get_samples([44, 45, 0])] == [74, 0, 30]
        reader.close()

        store = factory.as_file_store()
        # The shards are in path order, so the nested shard holds the first 45 samples.
        text, source = store["50.text"]
        assert text == "text 5"
        assert source.shard_name == "shard_0.vortex"
        assert source.file_names == ("5.text",)
        store.close()

        # A shard that changed after the preparation is rejected when it is read.
        write_rows(shard_dir / "shard_0.vortex", range(0, 10))
        dataset = get_train_dataset(
            shard_dir,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=RowTaskEncoder(),
            repeat=False,
        )
        with self.assertRaisesRegex(ValueError, "Prepare the dataset again"):
            list(get_loader(dataset))

    def test_prepare_single_file_needs_no_preparation(self):
        result = CliRunner().invoke(prepare_command, [str(self.vortex_path)])

        assert result.exit_code == 0, result.stdout
        assert "need no preparation" in result.stdout

    def test_reserved_column_names_are_rejected(self):
        path = self.dataset_path / "reserved.vortex"
        vortex.io.write(pa.table({"__key__": ["a"]}), str(path))

        dataset = get_val_dataset(
            path,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
            batch_size=1,
            task_encoder=ValuesTaskEncoder(),
        )
        with self.assertRaisesRegex(ValueError, "reserved"):
            list(get_loader(dataset))

    def test_s3(self):
        write_rows(self.dataset_path / "small.vortex", range(100))

        with setup_s3_emulator(profile_name="s3test_vortex_dataset") as emu:
            emu.add_file(self.dataset_path / "small.vortex", "test/dataset/small.vortex")

            dataset = get_train_dataset(
                "msc://s3test_vortex_dataset/test/dataset/small.vortex",
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=2),
                batch_size=10,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=RowTaskEncoder(),
                repeat=False,
            )
            self.assert_rows(unbatch(get_loader(dataset)), range(100))


if __name__ == "__main__":
    unittest.main()
