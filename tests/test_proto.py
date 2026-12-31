import abc
from unittest import TestCase

import pytest
import six

from ddsketch.ddsketch import DDSketch
from ddsketch.mapping import CubicallyInterpolatedMapping
from ddsketch.mapping import LinearlyInterpolatedMapping
from ddsketch.mapping import LogarithmicMapping
from ddsketch.pb.proto import DDSketchProto
from ddsketch.pb.proto import KeyMappingProto
from ddsketch.pb.proto import StoreProto
from ddsketch.store import DenseStore
from tests.test_ddsketch import TestDDSketch
from tests.test_store import TestDenseStore


class BaseTestKeyMappingProto(six.with_metaclass(abc.ABCMeta)):
    offsets = [0, 1, -12.23, 7768.3]

    def test_round_trip(self):
        rel_accs = [1e-1, 1e-2, 1e-8]
        for rel_acc in rel_accs:
            for offset in self.offsets:
                mapping = self.mapping(rel_acc, offset)
                round_trip_mapping = KeyMappingProto.from_proto(
                    KeyMappingProto.to_proto(mapping)
                )
                assert type(mapping) == type(round_trip_mapping)  # noqa: E721
                assert mapping.relative_accuracy == pytest.approx(
                    round_trip_mapping.relative_accuracy
                )
                assert mapping.value(0) == pytest.approx(round_trip_mapping.value(0))


class TestLogarithmicMapping(BaseTestKeyMappingProto, TestCase):
    """Class for testing LogarithmicMapping class"""

    def mapping(self, relative_accuracy, offset):
        return LogarithmicMapping(relative_accuracy, offset)


class TestLinearlyInterpolatedMapping(BaseTestKeyMappingProto, TestCase):
    """Class for testing LinearlyInterpolatedMapping class"""

    def mapping(self, relative_accuracy, offset):
        return LinearlyInterpolatedMapping(relative_accuracy, offset)


class TestCubicallyInterpolatedMapping(BaseTestKeyMappingProto, TestCase):
    """Class for testing CubicallyInterpolatedMapping class"""

    def mapping(self, relative_accuracy, offset):
        return CubicallyInterpolatedMapping(relative_accuracy, offset)


class TestStoreProto(TestDenseStore, TestCase):
    def _test_store(self, values):
        store = DenseStore()
        for val in values:
            store.add(val)
        self._test_values(StoreProto.from_proto(StoreProto.to_proto(store)), values)


class TestDDSketchProto(TestDDSketch, TestCase):
    def _evaluate_sketch_accuracy(self, sketch, data, eps, summary_stats=False):
        round_trip_sketch = DDSketchProto.from_proto(DDSketchProto.to_proto(sketch))
        super(TestDDSketchProto, self)._evaluate_sketch_accuracy(
            round_trip_sketch, data, eps, summary_stats
        )

    def test_add_multiple(self):
        """Override."""

    def test_add_decimal(self):
        """Override."""

    def test_merge_equal(self):
        """Override."""

    def test_merge_unequal(self):
        """Override."""

    def test_merge_mixed(self):
        """Override."""

    def test_consistent_merge(self):
        """Override."""


def test_floor_indices_preserve_legacy_python_encoding():
    sketch = DDSketch(0.01)
    for value in (-100, 0, 100):
        sketch.add(value)

    original = DDSketchProto.to_proto(sketch)
    wire = DDSketchProto.to_proto(sketch, use_floor_indices=True)
    assert (
        original.positiveValues.contiguousBinCounts[
            231 - original.positiveValues.contiguousBinIndexOffset
        ]
        == 1
    )
    assert wire.mapping == original.mapping
    assert wire.zeroCount == 1
    for store in (wire.positiveValues, wire.negativeValues):
        # At 1% accuracy, 100 is in bin 230 in Go and 231 in Python.
        assert store.contiguousBinCounts[230 - store.contiguousBinIndexOffset] == 1

    assert DDSketchProto.to_proto(sketch) == original
    legacy = DDSketchProto.from_proto(original)
    decoded = DDSketchProto.from_proto(wire, use_floor_indices=True)
    for q in (0, 0.5, 1):
        want = sketch.get_quantile_value(q)
        assert legacy.get_quantile_value(q) == pytest.approx(want)
        assert decoded.get_quantile_value(q) == pytest.approx(want)


def test_floor_indices_read_sparse_and_overlapping_bins():
    # The default Go store emits sparse counts. Protobuf allows both
    # encodings to contribute to the same bin.
    wire = DDSketchProto.to_proto(DDSketch(0.01))
    wire.positiveValues.binCounts[230] = 1.5
    wire.positiveValues.contiguousBinIndexOffset = 230
    wire.positiveValues.contiguousBinCounts.append(0.5)
    wire.negativeValues.binCounts[230] = 1
    wire.zeroCount = 1

    decoded = DDSketchProto.from_proto(wire, use_floor_indices=True)
    assert decoded.count == 4
    assert decoded.get_quantile_value(0) == pytest.approx(-100, rel=0.01)
    assert decoded.get_quantile_value(1) == pytest.approx(100, rel=0.01)
