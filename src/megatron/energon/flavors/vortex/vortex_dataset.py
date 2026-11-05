# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any, Callable, Dict, Optional

from megatron.energon.cache import FileStore
from megatron.energon.epathlib import EPath
from megatron.energon.flavors.base_manifest_dataset import BaseManifestShardListDatasetFactory
from megatron.energon.flavors.base_single_file_dataset import BaseSingleFileDatasetFactory
from megatron.energon.flavors.common.manifest.io import ShardListMeta
from megatron.energon.flavors.common.manifest.types import DatasetSubset, ManifestSplits, ShardInfo
from megatron.energon.flavors.common.sample_record import SampleRecord
from megatron.energon.flavors.crude import CrudeSample
from megatron.energon.flavors.dataset_factory_resolver import (
    PRIORITY_SINGLE_FILE,
    register_dataset_factory_provider,
)
from megatron.energon.flavors.dataset_type import EnergonDatasetType
from megatron.energon.flavors.vortex.vortex_reader import (
    VortexFileStore,
    VortexReader,
    count_vortex_rows,
)
from megatron.energon.worker import WorkerConfig


class CrudeVortexDatasetFactory(BaseSingleFileDatasetFactory[CrudeSample]):
    """Factory class for creating a crude dataset from a single Vortex file.

    Each row of the file is a sample, and each column is a part of the sample. Lists of numbers
    become NumPy arrays, and all other values become Python objects. The file needs no index,
    because its footer holds the row count.
    """

    __sample_type__ = CrudeSample

    path: EPath
    training: bool
    worker_config: WorkerConfig

    @classmethod
    def get_original_shards(cls, path: EPath) -> list[ShardInfo]:
        """Represent the data file as one shard; read its count from the Vortex footer."""
        return [ShardInfo(name=path.name, path=path, count=count_vortex_rows(path))]

    def __init__(
        self,
        path: EPath,
        *,
        training: bool,
        worker_config: WorkerConfig,
        shuffle_over_epochs: Optional[int] = 1,
        parallel_shard_iters: Optional[int] = None,
        max_samples_per_sequence: Optional[int] = None,
        subset: Optional[DatasetSubset] = None,
        part_filter: Optional[Callable[[str], bool]] = None,
        filter_name: Optional[str] = None,
    ):
        path = EPath(path)
        super().__init__(
            path,
            sample_count=count_vortex_rows(path),
            training=training,
            worker_config=worker_config,
            shuffle_over_epochs=shuffle_over_epochs,
            parallel_shard_iters=parallel_shard_iters,
            max_samples_per_sequence=max_samples_per_sequence,
            subset=subset,
            part_filter=part_filter,
            filter_name=filter_name,
        )

    def _build_reader(
        self,
        *,
        parallel_shard_iters: int,
        part_filter: Callable[[str], bool] | None,
    ):
        # Each parallel slice iterator reads in its own block.
        return VortexReader(
            self.path,
            self.shards,
            block_cache_size=parallel_shard_iters,
            part_filter=part_filter,
        )

    def as_file_store(self) -> FileStore:
        return VortexFileStore(self.path, self.shards)

    def load_sample(self, sample: SampleRecord) -> CrudeSample:
        return CrudeSample(sample)

    def config(self) -> Dict[str, Any]:
        return dict(
            type=type(self).__qualname__,
            training=self.training,
            _path=str(self.path),
            vortex_filename=self.path.name,
            count=len(self),
            shuffle_over_epochs=self.shuffle_over_epochs,
            parallel_shard_iters=self.parallel_shard_iters,
            max_samples_per_sequence=self.max_samples_per_sequence,
            subset=self.subset.config() if self.subset is not None else None,
            filter_name=self.filter_name,
        )

    def __str__(self):
        return f"{type(self).__name__}(path={self.path})"


class CrudeVortexShardListDatasetFactory(BaseManifestShardListDatasetFactory[CrudeSample]):
    """Factory for a prepared logical dataset composed of many Vortex shards."""

    __sample_type__ = CrudeSample

    path: EPath
    training: bool
    worker_config: WorkerConfig

    def __init__(
        self,
        path: EPath,
        *,
        training: bool,
        worker_config: WorkerConfig,
        split_config: str | ManifestSplits = "split.yaml",
        split_part: str = "train",
        shuffle_over_epochs: Optional[int] = 1,
        parallel_shard_iters: Optional[int] = None,
        max_samples_per_sequence: Optional[int] = None,
        subset: Optional[DatasetSubset] = None,
        part_filter: Optional[Callable[[str], bool]] = None,
        reader_cache_size: int = 16,
        filter_name: Optional[str] = None,
    ):
        self.split_config = split_config
        self.split_part = split_part
        self.reader_cache_size = reader_cache_size
        super().__init__(
            path,
            split_part=split_part,
            split_config=split_config,
            training=training,
            worker_config=worker_config,
            shuffle_over_epochs=shuffle_over_epochs,
            parallel_shard_iters=parallel_shard_iters,
            max_samples_per_sequence=max_samples_per_sequence,
            subset=subset,
            part_filter=part_filter,
            filter_name=filter_name,
        )

    def _validate_manifest_meta(self, meta: ShardListMeta) -> None:
        # The reader checks the row count of each shard when it first opens the shard.
        if meta.sample_excludes:
            raise ValueError("Prepared Vortex shard datasets do not support sample-level excludes")

    def _build_reader(
        self,
        *,
        parallel_shard_iters: int,
        part_filter: Callable[[str], bool] | None,
    ):
        # Each parallel slice iterator reads in its own block.
        return VortexReader(
            self.path,
            self.shards,
            block_cache_size=parallel_shard_iters,
            shard_cache_size=self.reader_cache_size,
            part_filter=part_filter,
        )

    def as_file_store(self) -> FileStore:
        return VortexFileStore(self.path, self.shards)

    def load_sample(self, sample: SampleRecord) -> CrudeSample:
        return CrudeSample(sample)

    def config(self) -> Dict[str, Any]:
        return dict(
            type=type(self).__qualname__,
            training=self.training,
            _path=str(self.path),
            vortex_shard_count=len(self.shards),
            count=len(self),
            split_config=self.split_config if isinstance(self.split_config, str) else "<inline>",
            split_part=self.split_part,
            shuffle_over_epochs=self.shuffle_over_epochs,
            parallel_shard_iters=self.parallel_shard_iters,
            max_samples_per_sequence=self.max_samples_per_sequence,
            subset=self.subset.config() if self.subset is not None else None,
            reader_cache_size=self.reader_cache_size,
            filter_name=self.filter_name,
        )

    def __str__(self):
        return f"{type(self).__name__}(path={self.path}, shards={len(self.shards)})"


@register_dataset_factory_provider(priority=PRIORITY_SINGLE_FILE)
class DefaultCrudeVortexDatasetFactory(CrudeVortexDatasetFactory):
    """Adds tags to the samples of a single Vortex file."""

    @classmethod
    def detect_path(cls, path: EPath) -> EnergonDatasetType | None:
        if not path.name.endswith(".vortex") or not path.is_file():
            return None

        # A Vortex file next to a .idx file holds the tokens of a BinIdx dataset.
        if (path.parent / (path.name.removesuffix(".vortex") + ".idx")).is_file():
            return None

        return EnergonDatasetType.VORTEX

    @classmethod
    def from_path(
        cls,
        path: EPath,
        *,
        dataset_config: str | None = None,
        split_config: str | None = None,
        sample_type: type | None = None,
        **kwargs,
    ) -> "DefaultCrudeVortexDatasetFactory":
        assert sample_type is CrudeSample or sample_type is None, (
            f"Sample type must be CrudeSample for Vortex datasets, but got {sample_type}"
        )
        assert dataset_config is None, (
            f"Dataset config must be None for Vortex datasets, but got {dataset_config}"
        )
        assert split_config is None, (
            f"Split config must be None for Vortex datasets, but got {split_config}"
        )
        kwargs.pop("split_part", None)
        return cls(path, **kwargs)

    def __init__(self, path: EPath, *, tags: Optional[Dict[str, Any]] = None, **kwargs):
        kwargs.pop("decoder", None)
        super().__init__(path, **kwargs)
        self.tags = tags

    def load_sample(self, sample: SampleRecord) -> CrudeSample:
        sample["__tags__"] = self.tags
        return super().load_sample(sample)

    def config(self) -> Dict[str, Any]:
        return dict(
            **super().config(),
            tags=self.tags,
        )


class DefaultCrudeVortexShardListDatasetFactory(CrudeVortexShardListDatasetFactory):
    """Adds tags to the samples of a prepared Vortex shard dataset."""

    def __init__(self, path: EPath, *, tags: Optional[Dict[str, Any]] = None, **kwargs):
        kwargs.pop("decoder", None)
        super().__init__(path, **kwargs)
        self.tags = tags

    def load_sample(self, sample: SampleRecord) -> CrudeSample:
        sample["__tags__"] = self.tags
        return super().load_sample(sample)

    def config(self) -> Dict[str, Any]:
        return dict(
            **super().config(),
            tags=self.tags,
        )
