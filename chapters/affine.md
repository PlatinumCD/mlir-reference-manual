# `affine` Dialect

Two loops walk the same eight elements. The first stores a doubled
value in a temporary buffer. The second reads the temporary, adds
the original element and writes the answer. On paper, we could
finish each element in one trip and throw the temporary buffer away.
How can a compiler tell whether this is safe?

The `affine` dialect puts some restrictions on loop bounds and
subscripts so a pass can reason about *which iterations access
the same elements*. It can then change the order of work, shrink
storage or expose parallelism. The restrictions matter because an
arbitrary program that computes an address is much harder to analyze
than an integer expression such as `2*i + 1`.

## Locate the dependence

For this experiment, use independent input and output buffers.
Open [loops.mlir](../examples/loops.mlir).

```mlir
func.func @double_then_add(%a: memref<8xi32>, %out: memref<8xi32>) {
  %tmp = memref.alloc() : memref<8xi32>
  affine.for %i = 0 to 8 {
    %x = affine.load %a[%i] : memref<8xi32>
    %twice = arith.addi %x, %x : i32
    affine.store %twice, %tmp[%i] : memref<8xi32>
  }
  affine.for %j = 0 to 8 {
    %x = affine.load %a[%j] : memref<8xi32>
    %again = affine.load %tmp[%j] : memref<8xi32>
    %v = arith.addi %again, %x : i32
    affine.store %v, %out[%j] : memref<8xi32>
  }
  memref.dealloc %tmp : memref<8xi32>
  return
}
```

Focus on `%tmp`. The first loop writes position `i`. The second
loop reads position `j`. These two accesses touch the same element
exactly when `i = j`. For example, the second iteration at position
3 depends on the first loop's position 3 and does not need its
positions 4 through 7. If the input there is 6, the temporary
receives 12 and the final output receives 18.

Write `P` for the producer and `C` for the consumer. For each index,
the ordering we must preserve on that temporary is `P(i)` before
`C(i)`. Here are two schedules for the first few positions.

```text
original:  P(0) P(1) P(2) ... P(7) C(0) C(1) C(2) ...
fused:     P(0) C(0) P(1) C(1) P(2) C(2) ...
```

The second order obeys every one of those dependences. A real pass
also needs to account for the other reads and writes, aliases and
any side effects. This is why we stated the buffer assumption
rather than inferring it from the fact that `%a` and `%out` have
different names.

## One pass changes the schedule, another removes storage

```bash
mlir-opt examples/loops.mlir --affine-scalrep
mlir-opt examples/loops.mlir --affine-loop-fusion
mlir-opt examples/loops.mlir --affine-loop-fusion --affine-scalrep
```

In this build the first command leaves both loops and the temporary
intact. The scalar computed at position 3 inside the first loop is
not an SSA value available at position 3 inside the second.

The second command creates one loop. The store and load through
`%tmp` are still there. Inside one iteration, however, the stored
value is now available where the load needs it. The third command
forwards that value and removes the unnecessary temporary. Count
the remaining accesses: one input load and one output store per
iteration. The two additions still express the original computation.

This is a useful way to investigate a missed optimization. Check
whether the pass had the right schedule to begin with. Scalar
replacement alone could not connect the two original bodies.

## Find the first counterexample to fusion

Imagine the second loop reads `%tmp[j + 1]` and its upper bound is
7 to keep that access valid. The matching equation is now
`i = j + 1`. Our proposed schedule executes `C(0)` before `P(1)`.
The consumer would read an element that the producer has not yet
written. Identical-looking loops and similar bounds cannot justify
the change. A shifted schedule, a different slice of the producer
or a separate loop may be necessary.

Use affine access expressions while this kind of reasoning will
help. If the address comes from a table of arbitrary indices,
`memref.load` in an [`scf` loop](scf.md) can describe the program
honestly. Replacing a data-dependent index with a convenient affine
expression is valid only if you have proved the relationship.

## Core concepts

### Affine Expressions

An affine expression is an integer index expression that MLIR can analyze.

Examples:

```mlir
#m0 = affine_map<(d0) -> (d0 + 4)>
#m1 = affine_map<(d0, d1)[s0] -> (d0 * 16 + d1 + s0)>
#m2 = affine_map<(d0) -> (d0 floordiv 4)>
#m3 = affine_map<(d0) -> (d0 mod 8)>
```

In these examples:

- `d0` and `d1` are dimensions.
- `s0` is a symbol.
- Constants can appear directly.
- In a pure affine expression, a coefficient is an integer constant.
  Semi-affine expressions allow additional symbolic operations, but a
  pass that requires a pure affine map may reject them.

The restrictions are intentional. They let MLIR compose, simplify, compare,
and bound the expressions.

### Dimensions and Symbols

Affine maps use dimensions and symbols:

```mlir
#map = affine_map<(d0, d1)[s0] -> (d0 + 2 * d1 + s0)>
```

Dimensions are usually loop induction variables or values that vary inside the
current affine scope.

Symbols are values that are treated as invariant for the affine expression,
such as function arguments, constants, or values defined outside the relevant
affine scope.

The difference matters because Affine verification depends on whether each
operand is a valid dimension or a valid symbol at the operation's location.

In custom syntax, dimension operands are written in parentheses and symbol
operands are written in square brackets:

```mlir
%j = affine.apply #map(%i, %k)[%offset]
```

Here `%i` and `%k` are dimension operands and `%offset` is a symbol operand.

### Affine Maps and Integer Sets

An affine map computes one or more index results:

```mlir
#map = affine_map<(d0)[s0] -> (d0 + s0, d0 + 4)>
```

An integer set describes constraints:

```mlir
#set = affine_set<(d0)[s0] : (d0 >= 0, -d0 + s0 - 1 >= 0)>
```

`affine.apply`, `affine.min`, `affine.max`, loop bounds, and memory accesses
use affine maps. `affine.if` uses integer sets.

### Half-Open Loops

`affine.for` uses half-open loop ranges:

```text
for i = lower_bound; i < upper_bound; i += step
```

The step is a positive constant. Lower and upper bounds are affine maps. If a
bound map has multiple results, the lower bound is interpreted as a maximum
and the upper bound is interpreted as a minimum.

Suppose `%n` counts the samples seen so far. You want to mark the
eight most recent positions, but the output has room for just 64.
Intersect the interval `[n - 8, n)` with `[0, 64)`:

```mlir
#lb = affine_map<(d0) -> (0, d0 - 8)>
#ub = affine_map<(d0) -> (d0, 64)>
func.func @recent(%n: index, %out: memref<64xi32>, %v: i32) {
  affine.for %i = max #lb(%n) to min #ub(%n) {
    affine.store %v, %out[%i] : memref<64xi32>
  }
  return
}
```

With `n = 3` the loop writes positions 0, 1 and 2. With `n = 66` it
writes 58 through 63. With `n = 72` both bounds are 64 and the body
never runs. These are **absolute** sample positions, not indices into
a ring buffer. Run `mlir-opt --lower-affine` and look for `arith.maxsi`
and `arith.minsi` computing the bounds of a single `scf.for`. The
compiler need not test each store against the capacity.

### Analyzable Memory Access

`affine.load` and `affine.store` are like `memref.load` and `memref.store`,
but their subscripts must be affine expressions.

```mlir
%v = affine.load %A[%i, %j + 1] : memref<64x64xf32>
affine.store %v, %B[%i, %j] : memref<64x64xf32>
```

This gives MLIR enough information for dependence analysis and transformations
such as fusion, scalar replacement, and local buffer generation.

### Affine is Not the Final Form

Backends generally do not consume Affine operations directly.

After Affine-specific transformations are done, `lower-affine` converts the
dialect to more primitive dialects:

```text
affine.for       -> scf.for
affine.if        -> scf.if
affine.apply     -> arith index arithmetic
affine.load      -> memref.load
affine.store     -> memref.store
affine.parallel  -> scf.parallel
affine.vector_*  -> vector.load / vector.store
```

This is a common MLIR pattern: use a structured dialect while it helps
optimization, then lower it to more general dialects.

## Operations

::: {.op-index dialect="affine"}
:::

### Index Operations

`affine.apply`
: Applies a single-result affine map to `index` operands and returns an
  `index`. It is the basic operation for naming an affine index computation in
  SSA form.

```mlir
#map = affine_map<(d0)[s0] -> (d0 + s0)>
%j = affine.apply #map(%i)[%offset]
```

Use `affine.apply` when an index expression needs to be reused or passed to
another operation.

`affine.min`
: Computes the minimum of all results of an affine map.

```mlir
#ub = affine_map<(d0) -> (d0, 64)>
%limit = affine.min #ub(%n)
```

This is useful for upper bounds, edge tiles, and clamping computations.

`affine.max`
: Computes the maximum of all results of an affine map.

```mlir
#lb = affine_map<(d0) -> (0, d0 - 8)>
%start = affine.max #lb(%n)
```

This is useful for lower bounds and guarded slices.

`affine.linearize_index`
: Converts a multi-dimensional index into one linear index using a basis.

```mlir
%linear = affine.linearize_index [%i, %j] by (4, 8) : index
```

With a basis like `(4, 8)`, the first basis element is an outer bound. It can
help analysis but is not used in the arithmetic. The operation can also carry
the `disjoint` property, which asserts that the component indices fit within
their basis ranges.

`affine.delinearize_index`
: Converts one linear index into multiple indices using a basis.

```mlir
%i, %j = affine.delinearize_index %linear into (4, 8) : index, index
```

The basis elements must be strictly positive. Dynamic basis values that are
zero or negative cause undefined behavior. Lowerings may also assume the index
arithmetic does not overflow in the signed sense.

### Control-Flow Operations

`affine.for`
: A counted loop with affine lower and upper bounds and a positive constant
  step.

```mlir
func.func @sum(%a: memref<64xi32>) -> i32 {
  %zero = arith.constant 0 : i32
  %result = affine.for %i = 0 to 64 iter_args(%total = %zero) -> i32 {
    %v = affine.load %a[%i] : memref<64xi32>
    %next = arith.addi %total, %v : i32
    affine.yield %next : i32
  }
  return %result : i32
}
```

Here `%total` is zero on entry to the first iteration. If the first
two elements are 7 and 3, `affine.yield` sends 7 to the second
iteration and 10 to the third. The last yielded value becomes
`%result`. With an empty range the initial value would be the
answer. This is the same `iter_args` convention used by `scf.for`.

`affine.if`
: A structured conditional controlled by an affine integer set.

```mlir
#inside = affine_set<(d0)[s0] : (d0 >= 0, -d0 + s0 - 1 >= 0)>
func.func @read_or_zero(%a: memref<?xi32>, %i: index) -> i32 {
  %zero = arith.constant 0 : i32
  %axis = arith.constant 0 : index
  %n = memref.dim %a, %axis : memref<?xi32>
  %value = affine.if #inside(%i)[%n] -> i32 {
    %v = affine.load %a[%i] : memref<?xi32>
    affine.yield %v : i32
  } else {
    affine.yield %zero : i32
  }
  return %value : i32
}
```

The second inequality says `n - i - 1 >= 0`. In integers that is
`i < n`. At `i = n` the function yields zero without doing a load.
Computing an unconditional load and selecting zero afterward would
still access a nonexistent element. The empty-buffer case exposes
that mistake even at `i = 0`.

`affine.parallel`
: A parallel loop band with affine bounds.

```mlir
func.func @fill(%a: memref<16xi32>, %v: i32) {
  affine.parallel (%i) = (0) to (16) {
    affine.store %v, %a[%i] : memref<16xi32>
  }
  return
}
```

Each iteration writes a distinct element of this identity-layout
buffer. Changing `%a[%i]` to `%a[0]` would give different iterations
the same destination. Even identical values would not justify
conflicting ordinary writes. A reduction uses an explicit combining
operation, such as `"addf"`, instead of hoping that concurrent stores
accumulate. Check whether a change of reduction order is acceptable
for your floating-point inputs.

`affine.yield`
: Terminates the region of `affine.for`, `affine.if`, or `affine.parallel`.
  It yields zero or more values to the parent operation.

When the parent operation has no results, custom syntax can omit the
`affine.yield`.

### Memory Operations

`affine.load`
: Loads one element from a memref using affine indices.

```mlir
%v = affine.load %A[%i, %j + 1] : memref<64x64xf32>
```

The result type is the memref element type.

`affine.store`
: Stores one element to a memref using affine indices.

```mlir
affine.store %v, %A[%i, %j + 1] : memref<64x64xf32>
```

The stored value type must match the memref element type.

`affine.prefetch`
: Describes a prefetch of a memref element or region using affine indices.
  It carries whether the prefetch is for a read or write, a locality hint, and
  whether the target is the data cache or instruction cache.

Use it when a pipeline wants to preserve prefetch intent before lowering to
target-specific code.

`affine.vector_load`
: Loads a contiguous slice from a memref into a non-zero-rank vector using
  affine indices.

```mlir
%v = affine.vector_load %A[%i] : memref<64xf32>, vector<4xf32>
```

The memref element type and vector element type must match.

`affine.vector_store`
: Stores a non-zero-rank vector into a contiguous memref slice using affine
  indices.

```mlir
affine.vector_store %v, %A[%i] : memref<64xf32>, vector<4xf32>
```

These vector operations are still affine memory accesses. The vector type
describes the slice shape.

### DMA Operations

`affine.dma_start`
: Starts a non-blocking DMA transfer from a source memref to a destination
  memref. Source, destination, and tag indices all use affine maps.

The operation records:

- Source memref and source indices.
- Destination memref and destination indices.
- Tag memref and tag indices.
- Number of elements.
- Optional stride and elements-per-stride values.

`affine.dma_wait`
: Waits for the DMA transfer associated with a tag memref element to complete.

The DMA operations are useful for explicitly managed memory hierarchies, such
as moving data between slower and faster memory spaces. They are also used by
Affine data-copy and pipelining transformations.

## Transformations

### Canonicalization and Simplification

Most Affine ops have verifiers, folders, or canonicalization patterns.

Useful simplification passes include:

- `affine-simplify-structures`: simplifies affine expressions in maps and sets
  and normalizes memrefs.
- `affine-simplify-min-max`: simplifies `affine.min`, `affine.max`, and
  `affine.apply` using canonicalization and value-bounds reasoning.
- `affine-simplify-with-bounds`: simplifies `affine.delinearize_index`,
  `affine.linearize_index`, and `affine.for` using value bounds analysis.
- `affine-expand-index-ops`: lowers affine index operations such as
  `affine.linearize_index` and `affine.delinearize_index` into more
  fundamental operations.
- `affine-expand-index-ops-as-affine`: lowers those index operations into
  `affine.apply` operations when affine form should be preserved longer.

Use these passes after transformations introduce complex maps, min/max
expressions, or linearized index calculations.

### Loop Transformations

The Affine dialect has a large loop-optimization surface:

- `affine-loop-fusion`: fuses affine loop nests, including producer-consumer
  and sibling fusion cases.
- `affine-loop-tile`: tiles affine loop nests.
- `affine-loop-unroll`: unrolls affine loops.
- `affine-loop-unroll-jam`: unrolls an outer loop and jams the copies of the
  inner loop body together.
- `affine-loop-invariant-code-motion`: hoists loop-invariant operations out of
  affine loops.
- `affine-loop-normalize`: normalizes affine loop-like ops, including promotion
  of single-iteration loops when enabled.
- `affine-loop-coalescing`: coalesces nested loops with independent bounds into
  one loop.

These are the main reason to use Affine in the first place. They are much more
powerful when the compiler can see exact loop bounds and memory subscripts.

### Memory and Locality Transformations

Affine also has memory-specific transformations:

- `affine-data-copy-generate`: creates explicit copies for affine memory
  operations, optionally using DMA and faster memory spaces.
- `affine-scalrep`: performs scalar replacement by forwarding stores to loads
  and eliminating redundant affine loads.
- `affine-raise-from-memref`: turns supported `memref.load` and
  `memref.store` operations into `affine.load` and `affine.store`.
- `affine-fold-memref-alias-ops`: folds `memref.subview`,
  `memref.expand_shape`, and `memref.collapse_shape` into affine loads and
  stores when possible.
- `affine-pipeline-data-transfer`: overlaps non-blocking DMA transfers with
  computation through double buffering.

These passes are especially useful when a compiler is trying to reduce memory
traffic, improve locality, or target a memory hierarchy with explicit fast and
slow spaces.

### Parallelization and Vectorization

Affine can expose parallelism and vector structure:

- `affine-parallelize`: converts suitable `affine.for` loops into
  one-dimensional `affine.parallel` operations.
- `affine-super-vectorize`: vectorizes affine loops to target-independent
  `vector` operations.

`affine.parallel` still belongs to the Affine dialect, so it can remain
analyzable before later lowering to `scf.parallel` or GPU-oriented forms.

### Transform Dialect Controls

Affine also exposes some transformations through the Transform dialect:

- `transform.affine.simplify_bounded_affine_ops`
- `transform.affine.simplify_min_max_affine_ops`
- `transform.affine.super_vectorize`

These are not Affine dialect operations. They are Transform dialect operations
that target Affine operations from a transform script.

Use them when a pipeline wants to control Affine simplification or
vectorization declaratively through Transform IR.

## Conversions and lowering

### `lower-affine`

The main lowering pass is `lower-affine`.

It lowers Affine operations to a combination of:

- `arith`
- `scf`
- `memref`
- `vector`

Important rewrites include:

- `affine.for` to `scf.for`
- `affine.if` to `scf.if`
- `affine.parallel` to `scf.parallel`
- `affine.yield` to `scf.yield`
- `affine.apply`, `affine.min`, and `affine.max` to primitive `arith`
  operations on `index`
- `affine.load` to `memref.load`
- `affine.store` to `memref.store`
- `affine.prefetch` to `memref.prefetch`
- `affine.dma_start` to `memref.dma_start`
- `affine.dma_wait` to `memref.dma_wait`
- `affine.vector_load` to `vector.load`
- `affine.vector_store` to `vector.store`
- `affine.linearize_index` and `affine.delinearize_index` to lower-level
  index arithmetic

This is usually the point where Affine's high-level restrictions are no longer
needed.

### Affine to GPU

`convert-affine-for-to-gpu` converts top-level `affine.for` operations to GPU
kernels.

The pass has options for the number of GPU block dimensions and thread
dimensions:

- `gpu-block-dims`
- `gpu-thread-dims`

Use this when affine loop nests are simple enough to map directly to GPU launch
structure. More complex GPU pipelines may first go through `scf`, `gpu`,
`linalg`, or `vector` transformations.

### Raising from MemRef

`affine-raise-from-memref` goes in the opposite direction from lowering.

Save the following as `copy.mlir`. The loop already supplies an
affine induction variable, but its body uses ordinary MemRef
operations.

```mlir
func.func @copy(%a: memref<8xi32>, %b: memref<8xi32>) {
  affine.for %i = 0 to 8 {
    %v = memref.load %a[%i] : memref<8xi32>
    memref.store %v, %b[%i] : memref<8xi32>
  }
  return
}
```

Run `mlir-opt copy.mlir --affine-raise-from-memref`. With the
original value names restored, the two instructions become:

```mlir
%v = affine.load %a[%i] : memref<8xi32>
affine.store %v, %b[%i] : memref<8xi32>
```

The new operations let affine analyses inspect the access maps.
Now add an argument `%order: memref<8xindex>` whose elements all
lie between 0 and 7. Replace the read with these two lines:

```mlir
%j = memref.load %order[%i] : memref<8xindex>
%v = memref.load %a[%j] : memref<8xi32>
```

The pass raises the read of `%order` and the write to `%b`, but
the read of `%a` stays a `memref.load`. Its subscript was fetched
from memory **inside the loop**. It might be a permutation, a
repeated position or a different choice on every call. A guarantee
that the index is in bounds is not an affine formula for it.

## More examples

### Shifted Copy

This example uses `affine.for`, `affine.apply`, `affine.load`, and
`affine.store`.

```mlir
#shift = affine_map<(d0)[s0] -> (d0 + s0)>

func.func @shifted_copy(%src: memref<128xf32>,
                        %dst: memref<128xf32>,
                        %offset: index) {
  affine.for %i = 0 to 64 {
    %j = affine.apply #shift(%i)[%offset]
    %v = affine.load %src[%j] : memref<128xf32>
    affine.store %v, %dst[%i] : memref<128xf32>
  }
  return
}
```

The loop is analyzable because the bounds are constants and the memory
subscripts are affine expressions of `%i` and `%offset`.

### Guarded Read

This example uses `affine.if` with an integer set.

```mlir
#set = affine_set<(d0)[s0] : (d0 >= 0, -d0 + s0 - 1 >= 0)>

func.func @guarded_read(%A: memref<?xf32>, %i: index, %n: index) -> f32 {
  %zero = arith.constant 0.0 : f32
  %v = affine.if #set(%i)[%n] -> f32 {
    %x = affine.load %A[%i] : memref<?xf32>
    affine.yield %x : f32
  } else {
    affine.yield %zero : f32
  }
  return %v : f32
}
```

The integer set means:

```text
0 <= i && i <= n - 1
```

Because that condition is affine, MLIR can reason about it together with other
affine constraints.

### Parallel Reduction

This example uses `affine.parallel` and `affine.yield`.

```mlir
func.func @sum16(%A: memref<16xf32>) -> f32 {
  %sum = affine.parallel (%i) = (0) to (16) reduce ("addf") -> f32 {
    %v = affine.load %A[%i] : memref<16xf32>
    affine.yield %v : f32
  }
  return %sum : f32
}
```

The operation says the iterations can run in parallel and their yielded values
are combined with a floating-point add reduction.

### Linearize and Delinearize

```mlir
func.func @linearize(%i: index, %j: index) -> (index, index, index) {
  %lin = affine.linearize_index [%i, %j] by (4, 8) : index
  %d0, %d1 = affine.delinearize_index %lin into (4, 8) : index, index
  return %lin, %d0, %d1 : index, index, index
}
```

Linearization converts a multi-index into one index. Delinearization converts
one index back into coordinates. These operations are common around flattening,
tiling, and mapping multi-dimensional loops to one-dimensional work.

### Vector Access

```mlir
func.func @vector_access(%A: memref<64xf32>,
                         %v: vector<4xf32>) -> vector<4xf32> {
  %c0 = arith.constant 0 : index
  %loaded = affine.vector_load %A[%c0] : memref<64xf32>, vector<4xf32>
  affine.vector_store %v, %A[%c0] : memref<64xf32>, vector<4xf32>
  return %loaded : vector<4xf32>
}
```

The access starts at an affine index, while the vector type describes the shape
of the slice.

## Lower only after using the access information

```bash
mlir-opt examples/loops.mlir --affine-loop-fusion --affine-scalrep --lower-affine
```

Now find `scf.for` and ordinary `memref.load` and `memref.store`
operations. The index still has the same numerical meaning. What
changed is how a later pass has to discover it. A pass that matches
`affine.for` will not find a loop after this conversion.

For a tiling exercise, change the extent from eight to ten in both
buffers and loop bounds. With a tile size of four, the last tile
contains only positions 8 and 9. The minimum of the proposed tile
end and the original upper bound gives the needed clipped bound.
That is one reason affine upper bounds can have several results.

## Common mistakes

- Affine expressions are not arbitrary arithmetic. A product of two independent loop
  dimensions is not a pure affine expression.
- Dimension and symbol placement matters. A value that is valid as a symbol in
  one location may not be valid as a symbol somewhere else.
- `affine.for` has a positive constant step.
- `affine.for` ranges are half-open. The upper bound is not included.
- Multi-result lower-bound maps are interpreted as `max`; multi-result
  upper-bound maps are interpreted as `min`.
- `affine.load` and `affine.store` require affine subscripts. If indexing is
  indirect or data-dependent, use `memref.load` and `memref.store`.
- `affine.parallel` has unspecified iteration order. Only use it when the body
  is safe for parallel execution or expresses reductions correctly.
- Dynamic basis elements for `affine.delinearize_index` must be strictly
  positive.
- `affine.linearize_index` and `affine.delinearize_index` lowerings may assume
  signed `index` arithmetic does not overflow.
- Affine is usually not a final backend dialect. Most pipelines eventually run
  `lower-affine`.

## Source references

Primary definitions:

- [`mlir/include/mlir/Dialect/Affine/IR/AffineOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Affine/IR/AffineOps.td)
- [`mlir/include/mlir/Dialect/Affine/IR/AffineOps.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Affine/IR/AffineOps.h)
- [`mlir/lib/Dialect/Affine/IR/AffineOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Affine/IR/AffineOps.cpp)
- [`mlir/include/mlir/Dialect/Affine/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Affine/Transforms/Passes.td)
- [`mlir/lib/Dialect/Affine/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Affine/Transforms)
- [`mlir/include/mlir/Dialect/Affine/TransformOps/AffineTransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Affine/TransformOps/AffineTransformOps.td)
- [`mlir/lib/Conversion/AffineToStandard/AffineToStandard.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/AffineToStandard/AffineToStandard.cpp)
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td)

All Affine dialect operations covered in this chapter:

- `affine.apply`
- `affine.delinearize_index`
- `affine.dma_start`
- `affine.dma_wait`
- `affine.for`
- `affine.if`
- `affine.linearize_index`
- `affine.load`
- `affine.max`
- `affine.min`
- `affine.parallel`
- `affine.prefetch`
- `affine.store`
- `affine.vector_load`
- `affine.vector_store`
- `affine.yield`

Affine-specific passes covered in this chapter:

- `affine-data-copy-generate`
- `affine-loop-fusion`
- `affine-loop-invariant-code-motion`
- `affine-loop-tile`
- `affine-loop-unroll`
- `affine-loop-unroll-jam`
- `affine-pipeline-data-transfer`
- `affine-scalrep`
- `affine-super-vectorize`
- `affine-parallelize`
- `affine-loop-normalize`
- `affine-loop-coalescing`
- `affine-raise-from-memref`
- `affine-simplify-structures`
- `affine-simplify-min-max`
- `affine-simplify-with-bounds`
- `affine-expand-index-ops`
- `affine-expand-index-ops-as-affine`
- `affine-fold-memref-alias-ops`

Conversion passes and paths covered in this chapter:

- `lower-affine`
- `convert-affine-for-to-gpu`
- Affine to `arith`
- Affine to `scf`
- Affine to `memref`
- Affine to `vector`
- Raising supported `memref.load` and `memref.store` operations back to Affine
  with `affine-raise-from-memref`
