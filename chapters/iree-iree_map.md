# IREE `iree_map` Dialect

Two kernels work on a vector of 32 positions. Both use eight threads.
Both give each thread four positions. Can you reuse the first kernel's
output in the second kernel without moving any data between threads?

It depends on **which four**. A vector type tells you how many values
there are and their type, but not who owns each one. A change of shape
that preserves ownership can sometimes be handled entirely inside each
thread. A change that gives thread 3 a value held only by thread 6 needs
communication, a different computation, or a different distribution
upstream. That distinction is worth making before committing to instructions.

IREE's `iree_map` dialect describes mappings using attributes, so there
is no `iree_map` instruction to schedule. Look for a `#` in another
operation, often [`iree_vector_ext.to_layout`](iree-iree_vector_ext.md).
Here is a way to see exactly what such an attribute changes.

## Put each position in its own slot

`vector.step` produces the sequence `0, 1, ..., 31`. Using the position
itself as the value makes every mistake visible: unlike a vector of
zeros, it will reveal an incorrect permutation. This is the payload of
[thread-positions.mlir](../examples/ecosystem/thread-positions.mlir).

```mlir
#layout = #iree_map.pack_layout<((8, 4)) : ((1, 0))>

func.func @positions() -> vector<32xindex> {
  %idx = vector.step : vector<32xindex>
  %r = iree_vector_ext.to_layout %idx to layout(#layout) : vector<32xindex>
  return %r : vector<32xindex>
}
```

The outer parentheses around `(8, 4)` matter. There is **one** logical
dimension of length 32, factored into eight groups of four. Position `p`
has coordinates `(p div 4, p mod 4)` in that factorization. Multiply by
strides `(1, 0)` and add. For `p = 13` the result is
`3 * 1 + 1 * 0 = 3`. That is a **thread number**, not the address of
element 13. The remainder distinguishes values inside the thread.

The file also contains a named Transform sequence. Its test operation
invokes IREE's vector distribution patterns; no GPU is needed to inspect
the rewrite. Run it from the manual root:

```bash
iree-opt examples/ecosystem/thread-positions.mlir \
  --iree-transform-dialect-interpreter --canonicalize --cse
```

The rewritten function reads `gpu.thread_id x` and builds a base using
affine index arithmetic. For the eight threads numbered 0 through 7,
the base is four times the thread number. A broadcast copies it to four
lanes; an `arith.addi` adds the constant `[0, 1, 2, 3]`. The intermediate
vector type is now `vector<4xindex>`. The `to_simd` at the boundary
connects this local result back to users of the original type.

## Change the owner without changing the type

Replace the first line with:

```mlir
#layout = #iree_map.pack_layout<((4, 8)) : ((0, 1))>
```

The coordinates now have base 8 in the inner dimension, and the second
coordinate is the owner. Position 13 belongs to thread 5. Run the same
command again: the vector constant is now `[0, 8, 16, 24]` and the
broadcast uses the thread's index within the eight-thread group.

| Thread | Contiguous groups | Interleaved groups |
|---:|:---|:---|
| 0 | 0, 1, 2, 3 | 0, 8, 16, 24 |
| 3 | 12, 13, 14, 15 | 3, 11, 19, 27 |
| 7 | 28, 29, 30, 31 | 7, 15, 23, 31 |

Both columns cover all 32 positions exactly once. They are not
interchangeable as local arrays. In this specific example the compiler
can generate positions cheaply on each thread. A vector of expensive
computed values would make the ownership change much more consequential.

## Attribute reference

The two attributes serve different purposes. A pack map computes a linear index. A pack layout interprets an index as a thread ID and separates out the values local to each thread.

## Pack Maps

A `#iree_map.pack_map` takes a coordinate to a single integer.
The two tuples inside its angle brackets give the shape and the
stride for each coordinate. Try these three attributes on a module.
The `demo` keys just keep the maps visible when you run `iree-opt`.

```mlir
module attributes {
  demo.row = #iree_map.pack_map<(4, 8) : (8, 1)>,
  demo.col = #iree_map.pack_map<(4, 8) : (1, 4)>,
  demo.broadcast = #iree_map.pack_map<(4, 8) : (0, 1)>
} {}
```

For coordinate `(2, 3)`, multiply each coordinate by its stride
and add the products:

| Map | Calculation | Index | Where does `(3, 3)` go? |
|---|---|---:|---:|
| Row-major | `2 * 8 + 3` | 19 | 27 |
| Column-major | `2 + 3 * 4` | 14 | 15 |
| Broadcast | `2 * 0 + 3` | 3 | 3 |

The first two maps place all 32 coordinates at distinct indices.
The third uses only eight indices. A zero stride deliberately loses
the row number: that models sharing a value across rows, not a
one-to-one rearrangement. Identical shapes alone cannot tell you
whether you can recover the original coordinate from the index.

Pack maps can be hierarchical. The shape and stride are not just flat lists of integers; they are `IntTuple` trees. A shape like `((2, 4), 8)` has a nested first mode. The corresponding stride must have the same tree structure, such as `((16, 1), 4)`. The verifier requires shape and stride to be congruent, shape leaves to be positive, and stride leaves to be non-negative.

The dialect uses lexicographic, row-major ordering as the default convention. `PackMapAttr::makeIdentity` builds the identity row-major map for a flat shape: for shape `(M, N, K)`, it produces strides `(N*K, K, 1)`.

## Pack Layouts

`#iree_map.pack_layout` wraps a pack map for vector layout distribution. Its syntax looks like a pack map:

```mlir
#iree_map.pack_layout<((32, 4)) : ((1, 0))>
```

The semantic difference is that `pack_layout` maps data coordinates to thread IDs. Leaves with positive stride contribute to the thread mapping. Leaves with stride zero are broadcast or per-thread value dimensions. After removing broadcast leaves, the remaining thread mapping must be injective: two different thread coordinates must not map to the same thread ID.

This attribute decomposes a layout into two ideas. The thread mapping tells which thread owns a coordinate. The value mapping tells where, inside one thread's local tile, the coordinate falls. For example, a layout like `((4, 2), (4, 8)) : ((1, 0), (0, 4))` has positive-stride leaves for thread ownership and zero-stride leaves for per-thread values. That is exactly the kind of fact a vector distribution pass needs when replacing a large SIMD vector with smaller per-thread SIMT values.

`pack_layout` also normalizes the underlying map by coalescing inside each top-level mode. This preserves the rank that must match the vector shape while simplifying nested leaves that are contiguous inside a mode.

## Map Algebra

`PackMapAttr` is more than a printed pair of shape and stride. The implementation provides a closed algebra over maps. Important methods include `evaluate`, `coalesce`, `coalesceModes`, `flatten`, `compose`, `complement`, `logicalDivide`, `logicalProduct`, `filter`, `rightInverse`, `leftInverse`, `tiledDivide`, `tiledProduct`, `permute`, `project`, and `makeIdentity`.

`evaluate` computes the index for a coordinate. If a flat index is supplied for a multi-leaf shape, the implementation first converts it to natural coordinates using row-major mixed-radix rules, then applies the stride inner product.

`coalesce` merges adjacent leaves that cover a contiguous range, even across top-level mode boundaries. `coalesceModes` performs the same kind of simplification but preserves each top-level mode boundary. `flatten` removes hierarchy and keeps only the leaf sequence.

`compose` is functional composition: one map is applied after another. This is what lets a reshape or layout conversion be expressed algebraically instead of manually rebuilding every index expression.

`complement` finds the missing mapping needed to cover a target range with no gaps. This matters when a thread mapping covers only part of a thread grid and must be implicitly replicated across the rest.

`logicalDivide` and `logicalProduct` express tiling-style transformations. A layout can be split into inner and outer pieces, or replicated according to a tiler pattern. `tiledDivide` and `tiledProduct` are variants that flatten outer or replicated modes into top-level modes.

`rightInverse` and `leftInverse` are used when a compiler needs to go backwards through a layout. A right inverse recovers coordinates from an injective contiguous mapping. A left inverse can recover original positions even when the output range has gaps by using a complement layout.

For beginners, the implication is simple: `iree_map` is not just naming a layout. It gives IREE a vocabulary for transforming layouts and proving that the transformed layout still means the right thing.

## Vector Layout Interface

The dialect registers an external implementation of IREE's `VectorLayoutInterface` for `PackLayoutAttr`. This is where `pack_layout` becomes useful to the rest of codegen.

The interface can report the layout rank, the undistributed shape, and the distributed shape. The undistributed shape is the original vector shape described by the mode sizes. The distributed shape is built from stride-zero value leaves; if a mode has no value leaves, the distributed dimension is `1`. In other words, positive-stride leaves are assigned to threads, while zero-stride leaves remain as per-thread vector dimensions.

The interface also validates that a layout matches a shaped type. For vectors, the layout rank must match the vector rank, and static dimensions must match the layout's undistributed shape. Ranked tensors are allowed to have layouts that exceed the tensor size for padding or masking.

Interface methods also support layout permutation, projection, affine-map application, reshape, recombination, and deciding whether a conversion between two layouts needs shared memory. If the coalesced source and target pack layouts differ, the conversion is treated as needing shared memory. That is a practical code generation decision encoded through the layout abstraction.

## Transformations and conversions

The `iree_map` directory does not register a standalone pass like `iree-map-lower`. Its transformations are exposed as pattern population functions and external interfaces used by IREE codegen.

`registerIREEMapExternalInterfaces` registers the `PackLayoutAttr` vector layout model. This makes map layouts visible to vector layout analysis and distribution infrastructure.

`populateMapDistributeGenericPatterns` adds PackLayout-specific distribution patterns for generic vector operations. In this revision, it covers:

```text
vector.shape_cast
vector.broadcast
vector.transpose
vector.step
```

For `vector.shape_cast`, the pattern rewrites the operation on the distributed vector shape derived from the destination `PackLayoutAttr`. For `vector.broadcast`, scalar sources are broadcast directly, while vector sources are first distributed according to their source layout. For `vector.transpose`, the pattern expands the permutation over the distributed value leaves, because one original vector dimension can become several per-thread distributed dimensions. For `vector.step`, the pattern builds a per-thread vector of indices by combining a constant value-offset vector with a thread-offset value computed from the layout.

The helper `buildThreadOffsets` is the key lowering utility. It collects positive-stride thread leaves, delinearizes a flat thread ID into thread-leaf coordinates with `affine.delinearize_index`, and then re-linearizes those coordinates into per-dimension data-space offsets with `affine.linearize_index`. The result is a base offset for each original vector dimension.

The test transform operation `transform.iree.test_gpu_vector_distribution` wires these patterns into vector distribution for tests. It creates a lane ID from `gpu.thread_id x`, populates general GPU distribution patterns, nested-layout distribution patterns, and the `iree_map` generic patterns, then runs vector distribution. Production pipelines can use the same underlying interfaces and pattern helpers without treating `iree_map` as a separate lowering pass.

## Check a layout before changing the pass

First multiply the leaf sizes **within each top-level mode** and compare
with the corresponding vector dimension. Then write down the owners
of a few positions, especially on opposite sides of a group boundary.
Finally check whether the consumer needs exactly those same positions
or only the same number of them.

A malformed tree and a poor layout choice fail differently. In
`#iree_map.pack_map<(4, 8) : (1, (2, 3))>` the stride tree branches
where the shape has a single leaf. Parsing the attribute reports that
shape and stride must be congruent. Both layouts in the experiment are
well formed; choosing between them is a question for distribution and
the surrounding data flow, not the parser.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/Map/IR/IREEMapBase.td)
- [Pack map and pack layout attributes](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/Map/IR/IREEMapAttrs.td)
- [Distribution tests for steps, casts, broadcasts and transposes](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/Map/Transforms/test/map_distribute_generic_ops.mlir)
- [Map algebra worked out on concrete coordinates](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/Map/IR/unittests/PackMapTest.cpp)
- [Rejected shape and stride trees](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/Map/IR/test/invalid.mlir)
