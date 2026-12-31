from ddsketch.ddsketch import BaseDDSketch
from ..mapping import (
    CubicallyInterpolatedMapping,
    LinearlyInterpolatedMapping,
    LogarithmicMapping,
)
from ..store import DenseStore

import google.protobuf


pb_version = tuple(map(int, google.protobuf.__version__.split(".")[0:2]))

if pb_version >= (3, 19, 0):
    import ddsketch.pb.ddsketch_pb2 as pb
else:
    import ddsketch.pb.ddsketch_pre319_pb2 as pb


class KeyMappingProto:
    @classmethod
    def _proto_interpolation(cls, mapping):
        if type(mapping) is LogarithmicMapping:
            return pb.IndexMapping.NONE
        if type(mapping) is LinearlyInterpolatedMapping:
            return pb.IndexMapping.LINEAR
        if type(mapping) is CubicallyInterpolatedMapping:
            return pb.IndexMapping.CUBIC

    @classmethod
    def to_proto(cls, mapping):
        """serialize to protobuf"""
        return pb.IndexMapping(
            gamma=mapping.gamma,
            indexOffset=mapping._offset,
            interpolation=cls._proto_interpolation(mapping),
        )

    @classmethod
    def from_proto(cls, proto):
        """deserialize from protobuf"""
        if proto.interpolation == pb.IndexMapping.NONE:
            return LogarithmicMapping.from_gamma_offset(proto.gamma, proto.indexOffset)
        elif proto.interpolation == pb.IndexMapping.LINEAR:
            return LinearlyInterpolatedMapping.from_gamma_offset(
                proto.gamma, proto.indexOffset
            )
        elif proto.interpolation == pb.IndexMapping.CUBIC:
            return CubicallyInterpolatedMapping.from_gamma_offset(
                proto.gamma, proto.indexOffset
            )
        else:
            raise ValueError("Unrecognized interpolation %r" % proto.interpolation)


class StoreProto:
    """Currently only supports DenseStore"""

    @classmethod
    def to_proto(cls, store, index_shift=0):
        """serialize to protobuf"""
        return pb.Store(
            contiguousBinCounts=store.bins,
            contiguousBinIndexOffset=store.offset + (index_shift if store.bins else 0),
        )

    @classmethod
    def from_proto(cls, proto, index_shift=0):
        """deserialize from protobuf"""
        store = DenseStore()
        index = proto.contiguousBinIndexOffset + index_shift
        store.offset = index
        for count in proto.contiguousBinCounts:
            store.add(index, count)
            index += 1
        # The two encodings are additive, even when their indexes overlap.
        for key, count in proto.binCounts.items():
            store.add(key + index_shift, count)
        return store


class DDSketchProto:
    @classmethod
    def to_proto(cls, ddsketch, *, use_floor_indices=False):
        """Serialize for Python, or use floor-based bin indexes for Go and Java."""
        # Shift the bins, not the mapping, so the receiver can merge the
        # result with sketches created locally using the same mapping.
        shift = -1 if use_floor_indices else 0
        return pb.DDSketch(
            mapping=KeyMappingProto.to_proto(ddsketch._mapping),
            positiveValues=StoreProto.to_proto(ddsketch._store, shift),
            negativeValues=StoreProto.to_proto(ddsketch._negative_store, shift),
            zeroCount=ddsketch._zero_count,
        )

    @classmethod
    def from_proto(cls, proto, *, use_floor_indices=False):
        """Deserialize a sketch. Set use_floor_indices for Go or Java data.

        N.B., The current protobuf loses any min/max/sum/avg information.
        """
        mapping = KeyMappingProto.from_proto(proto.mapping)
        shift = 1 if use_floor_indices else 0
        negative_store = StoreProto.from_proto(proto.negativeValues, shift)
        store = StoreProto.from_proto(proto.positiveValues, shift)
        zero_count = proto.zeroCount
        return BaseDDSketch(
            mapping=mapping,
            store=store,
            negative_store=negative_store,
            zero_count=zero_count,
        )
