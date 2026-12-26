# `shape` Dialect

A weather station reports one reading for each of three locations.
We also have one correction for each of four hours. To apply every
correction to every location, we want a three-by-four grid. Before
creating twelve values the compiler has a smaller job: decide
whether the two inputs can be combined, and derive the output shape.

The `shape` dialect can express both the answer and the condition
under which it makes sense. This matters when a frontend accepts
several possible shapes, or when a compiler would like to perform
validation before allocating a large result.

## Work through a broadcast

Store the location readings in a column of shape `[3, 1]` and the
hourly corrections in a row of shape `[1, 4]`. For broadcasting,
align the axes from the right. Two aligned extents are compatible
if they agree or one is 1. Missing leading axes behave like ones.

| Axis | Readings | Corrections | Result | Which input repeats? |
|---|---|---|---|---|
| Locations | 3 | 1 | 3 | The row of corrections |
| Hours | 1 | 4 | 4 | Each location reading |

An output coordinate (2, 3) uses the reading at (2, 0) and the
correction at (0, 3). Notice that we have calculated no temperatures.
We have only established the indexing needed for a possible
elementwise computation.

Here is [grid.mlir](../examples/grid.mlir). A `tensor<2xindex>`
in this function stores **two extents**. It does not contain the
twelve entries of the final grid.

```mlir
func.func @grid() -> tensor<2xindex> {
  %a = shape.const_shape [3, 1] : tensor<2xindex>
  %b = shape.const_shape [1, 4] : tensor<2xindex>
  %ok = shape.cstr_broadcastable %a, %b : tensor<2xindex>, tensor<2xindex>
  %grid = shape.assuming %ok -> tensor<2xindex> {
    %out = shape.broadcast %a, %b : tensor<2xindex>, tensor<2xindex> -> tensor<2xindex>
    shape.assuming_yield %out : tensor<2xindex>
  }
  return %grid : tensor<2xindex>
}
```

`shape.cstr_broadcastable` produces a **witness**. The witness is
passed to `shape.assuming`, whose region may rely on compatibility.
The broadcast computes the extents and `shape.assuming_yield` sends
them out of the region. There is no else region offering a default
shape. This is a requirement on the computation, not a decision
between two acceptable results.

## Prove a requirement or emit a check

```bash
mlir-opt examples/grid.mlir --canonicalize
```

The output contains `shape.const_shape [3, 4]` and a return. Both
inputs were known, so the compatibility proof and the computation
could happen during compilation.

Change the first shape to `[3, 2]`. Leave the second at `[1, 4]`.
The last axes now disagree and neither is one. The two **types**
remain `tensor<2xindex>`, so checking ranks and element types alone
would miss the error. This build leaves the constraint in place
under canonicalization. Ask explicitly for runtime checks.

```bash
mlir-opt examples/grid.mlir --convert-shape-constraints --canonicalize
```

On that modified input, look for `shape.is_broadcastable` followed
by `cf.assert`. The predicate computes an ordinary boolean; the
assertion enforces it. If the shapes arrive at runtime and a failed
check should produce a recoverable error, branch on the predicate
and implement that error path instead. An assertion that aborts is
a different interface to the user.

## Choose the simplest representation that works

If all you need is the length of an existing tensor dimension, use
`tensor.dim`. If a result's length is the sum of two input lengths,
a pair of queries and an addition can be enough. The
[shape inference walkthrough](terminology/shape-inference.md) shows
how to derive that expression without materializing the result.

Use shape operations when relationships between several shapes,
witnesses or the possibility of an invalid shape are important to
the next pass. Use an extent tensor when the program needs ordinary
integer extents and the validation policy has already handled
invalid states. Erasing constraints because the target cannot
represent witnesses is only correct when another part of the
pipeline discharges the same obligation.

## Core concepts

### Shape Values

`!shape.shape` represents a shape as a compiler value.

It can represent:

- An unranked shape.
- A ranked shape with known and unknown extents.
- A fully static shape.
- A scalar shape with rank zero.
- An invalid shape.

The Shape dialect documentation describes printed examples like:

```text
[*]
[?, 2]
[3, 4]
[]
[1]
[invalid]
```

`!shape.shape` carries more information than a runtime tensor of
extents. It can carry unknown and invalid states directly.

### Size Values

`!shape.size` is a non-negative dimension-like scalar.

It is similar to `index`, but it can also represent unknown and invalid shape
states. Shape arithmetic operations such as `shape.add`, `shape.mul`,
`shape.div`, `shape.min`, and `shape.max` understand that behavior.

If both operands are plain `index`, these operations can lower to ordinary
index arithmetic. If a `!shape.size` participates, error and unknown behavior
must be preserved.

### Extent Tensors

An extent tensor is a one-dimensional tensor of index values:

```mlir
tensor<?xindex>
```

It represents a runtime list of extents. Unlike `!shape.shape`, it is
guaranteed to be error-free.

Many Shape operations accept both `!shape.shape` and extent tensors. This lets a
pipeline move between abstract shape reasoning and concrete runtime extent
lists.

### Witness Values

`!shape.witness` is a proof-like token used to order shape assumptions and
constraints.

Constraint operations such as `shape.cstr_eq`, `shape.cstr_broadcastable`, and
`shape.cstr_require` produce witnesses. The `shape.assuming` family consumes
those witnesses and marks code that may rely on them.

A witness is not physical runtime data. It is a compiler representation of
"this constraint has been established." Later passes either prove it, erase it,
or lower it to side-effecting checks such as `cf.assert`.

### Value Shapes

`!shape.value_shape` conceptually pairs a value with shape information about
that value.

`shape.with_shape` creates or refines that pairing. `shape.value_of` extracts
the payload value. This is useful when a compiler has computed shape
information for an operation result and wants to keep that information attached
without immediately changing the payload computation.

### Unknown versus Invalid

Unknown and invalid are different.

An unknown dimension means the compiler does not know the value yet. It may be
runtime-dependent and still valid.

An invalid shape means a shape computation found an impossible condition, such
as incompatible static dimensions. Most Shape operations that return shapes
propagate invalid operands to avoid producing many redundant diagnostics for
one root shape error.

### Shape Functions

`shape.func` describes a shape transfer function: a function whose job is to
compute a shape, not to compute tensor payload data.

`shape.function_library` groups shape functions and maps them to operations.
This gives a pipeline a way to preserve reusable shape semantics separately
from the main computation.

The `outline-shape-computation` pass uses this idea to pull shape calculations
out of the main IR and record how they relate to payload values.

## Operations

::: {.op-index dialect="shape"}
:::

### Constants and Construction

`shape.const_shape` creates a constant shape or constant extent tensor.

```mlir
%s0 = shape.const_shape [] : !shape.shape
%s1 = shape.const_shape [1, 2, 3] : !shape.shape
%e0 = shape.const_shape [4, 5, 6] : tensor<3xindex>
```

`shape.const_size` creates a constant `!shape.size`.

`shape.const_witness` creates a statically known witness value, usually `true`
or `false`.

`shape.from_extents` builds a `!shape.shape` from SSA extent values.

```mlir
%shape = shape.from_extents %m, %n : index, index
```

`shape.from_extent_tensor` converts a one-dimensional `tensor<...xindex>` into
a `!shape.shape`.

`shape.to_extent_tensor` converts a shape-like value into a one-dimensional
index tensor. If the input is an invalid `!shape.shape`, the behavior is
undefined because extent tensors cannot carry the invalid state.

`shape.index_to_size` converts a builtin `index` to `!shape.size`.

`shape.size_to_index` converts `!shape.size` back to `index`. Its behavior is
undefined for unknown or invalid `!shape.size` values.

`shape.value_as_shape` interprets a value, usually a one-dimensional integer or
index tensor, as a shape.

### Query Operations

`shape.shape_of` returns the shape of a shaped value or a `!shape.value_shape`.
It may return either `!shape.shape` or an extent tensor, depending on the result
type requested.

`shape.dim` returns one extent from the shape of a shaped value. It is a
convenience form of `shape.get_extent(shape.shape_of(value), index)`.

`shape.get_extent` extracts one extent from a shape or extent tensor.

`shape.rank` returns the number of extents in a shape or extent tensor.

`shape.num_elements` returns the product of all extents.

### Shape Algebra

`shape.add`, `shape.mul`, and `shape.div` perform arithmetic on `index` and
`!shape.size` values while respecting shape error propagation rules.

`shape.min` and `shape.max` compute elementwise minimum or maximum on sizes or
same-rank shapes.

`shape.broadcast` computes the result shape of broadcasting two or more input
shapes. Smaller ranks are padded with leading ones, and each aligned dimension
must either be equal or one side must be one.

`shape.is_broadcastable` returns an `i1` predicate describing whether
`shape.broadcast` would succeed.

`shape.concat` concatenates two shapes.

`shape.split_at` splits one shape into a head and tail at an index. Negative
indices count from the back.

`shape.any` returns an arbitrary compatible shape from its inputs. It is useful
when multiple shapes are known to be compatible and the compiler only needs one
representative.

`shape.meet` computes the least general shape or size of its operands. It
refines unknown information when possible and produces invalid shape
information when operands contradict each other.

`shape.shape_eq` returns an `i1` indicating whether one or more shapes or
extent tensors are equal.

### Constraints and Assumptions

`shape.cstr_eq` creates a witness that all input shapes are equal.

`shape.cstr_broadcastable` creates a witness that input shapes can be
broadcasted.

`shape.cstr_require` creates a witness from an arbitrary `i1` predicate and an
error message.

`shape.assuming_all` combines multiple witnesses with logical AND.

`shape.assuming` executes a region under a witness. The region may use facts
guaranteed by that witness.

`shape.assuming_yield` terminates a `shape.assuming` region and yields its
results.

These operations are not intended to survive to final executable IR. They are a
structured way to say "this code depends on these shape facts."

### Shape Functions and Regions

`shape.func` defines a shape function.

`shape.return` returns values from a `shape.func`.

`shape.function_library` groups shape functions and maps them to the operations
whose shape behavior they describe.

`shape.reduce` iterates over the extents of a shape or extent tensor and
reduces them with a region.

`shape.yield` yields values from `shape.reduce` or `shape.function_library`.

### Value and Shape Pairing

`shape.with_shape` returns a `!shape.value_shape` by pairing an operand value
with explicit shape information.

`shape.value_of` extracts the payload value from a `!shape.value_shape`.

This pair is often used after a shape calculation has been reified. The payload
operation can stay in the original dialect while the shape formula is kept
available to the compiler.

### Debugging

`shape.debug_print` prints a shape or size and returns it. It is intended for
testing and debugging, not as a stable part of production lowering.

## Transformations

### Canonicalization and Folding

Many Shape operations have folders or canonicalizers.

Common simplifications include:

- Folding constant shapes and sizes.
- Simplifying known-true or known-false witnesses.
- Combining `shape.assuming_all` values.
- Removing redundant casts between shape and extent-tensor forms.
- Simplifying query operations on constant or statically shaped values.

Canonicalization is especially important for the Shape dialect because many
shape checks become trivial once constants, static ranks, or static dimensions
are visible.

### `outline-shape-computation`

`outline-shape-computation` is a module pass.

It finds shape computations introduced by shape reification, especially around
`shape.with_shape`, and outlines them into `shape.func` functions. The pass
also populates shape mapping analysis so the compiler knows which shape
function describes which payload value.

Use this when later passes should operate on the main payload IR without being
confused by inline shape computation, or when reifying shapes again after a
conversion would be difficult.

### `remove-shape-constraints`

`remove-shape-constraints` is a function pass.

It replaces constraint operations with a true witness. Use it only when
prior reasoning or a separately enforced input contract justifies those
assumptions. It does not prove them.

This is a semantic choice. Removing constraints means the compiler is no
longer preserving those runtime assertions.

### `shape-to-shape-lowering`

`shape-to-shape-lowering` is a function pass.

It rewrites higher-level Shape dialect constructs into forms that are easier to
convert to ordinary scalar and control-flow dialects, especially Arith-related
lowering. It is a preparation pass for later conversion, not a final lowering
by itself.

## Conversions and lowering

### `convert-shape-to-std`

`convert-shape-to-std` lowers many Shape operations to standard MLIR dialects,
mainly `arith`, `tensor`, and `scf`.

Examples include:

- `shape.add` and `shape.mul` on plain `index` values lower to `arith.addi` and
  `arith.muli`.
- `shape.rank` on an extent tensor lowers to `tensor.dim`.
- `shape.get_extent` on an extent tensor lowers to `tensor.extract`.
- `shape.const_shape` lowers to `tensor.from_elements`.
- `shape.reduce` lowers to `scf.for`.
- `shape.shape_of` on tensors lowers to tensor-rank, tensor-dim, or constant
  extent construction when possible.
- `shape.broadcast`, `shape.is_broadcastable`, `shape.shape_eq`, and
  `shape.split_at` lower to combinations of `arith`, `tensor`, and `scf` when
  the operands are extent tensors.

The conversion cannot blindly lower every Shape operation in every type form.
For example, operations involving `!shape.shape` or `!shape.size` may remain
when their invalid or unknown behavior still matters.

### `convert-shape-constraints`

`convert-shape-constraints` lowers shape constraints to eager runtime checking.

For example:

- `shape.cstr_broadcastable` can become a broadcastability predicate plus
  `cf.assert`.
- `shape.cstr_eq` can become a shape equality predicate plus `cf.assert`.
- `shape.cstr_require` can become `cf.assert` directly.

This pass is separate from `convert-shape-to-std` because a pipeline may want
to lower computations and constraints at different times.

### Typical Lowering Strategy

A practical lowering sequence often looks like this:

```text
canonicalize shape computations
  -> optionally outline-shape-computation
  -> shape-to-shape-lowering
  -> convert-shape-constraints or remove-shape-constraints
  -> convert-shape-to-std
  -> lower arith/tensor/scf/cf further
```

The exact order depends on whether constraints should become runtime asserts or
be erased.

## More examples

### Querying Rank and Extent

```mlir
func.func @rank_and_extent(%arg0: tensor<?x4xf32>, %i: index)
    -> (index, index) {
  %shape = shape.shape_of %arg0 : tensor<?x4xf32> -> tensor<2xindex>
  %rank = shape.rank %shape : tensor<2xindex> -> index
  %extent = shape.get_extent %shape, %i
      : tensor<2xindex>, index -> index
  return %rank, %extent : index, index
}
```

This example asks MLIR to materialize the tensor shape as an extent tensor,
then query the rank and one selected extent.

### Broadcasting Under a Witness

```mlir
func.func @broadcast(%a: tensor<2xindex>, %b: tensor<2xindex>)
    -> tensor<?xindex> {
  %ok = shape.cstr_broadcastable %a, %b
      : tensor<2xindex>, tensor<2xindex>
  %result = shape.assuming %ok -> tensor<?xindex> {
    %broadcast = shape.broadcast %a, %b
        : tensor<2xindex>, tensor<2xindex> -> tensor<?xindex>
    shape.assuming_yield %broadcast : tensor<?xindex>
  }
  return %result : tensor<?xindex>
}
```

The witness says the broadcast is valid. The region computes the broadcasted
shape under that assumption.

### Attaching a Computed Shape to a Value

```mlir
func.func @attach(%value: tensor<?xf32>, %n: index) -> tensor<?xf32> {
  %shape = shape.from_extents %n : index
  %vs = shape.with_shape %value, %shape : tensor<?xf32>, !shape.shape
  %out = shape.value_of %vs : tensor<?xf32>
  return %out : tensor<?xf32>
}
```

This does not compute tensor elements. It attaches the computed one-dimensional
shape `%shape` to `%value`, then extracts the original payload value again.

### Reducing Over Extents

```mlir
func.func @num_elements(%shape: tensor<?xindex>) -> index {
  %one = arith.constant 1 : index
  %count = shape.reduce(%shape, %one) : tensor<?xindex> -> index {
    ^bb0(%i: index, %extent: index, %acc: index):
      %next = arith.muli %acc, %extent : index
      shape.yield %next : index
  }
  return %count : index
}
```

This is the explicit form of multiplying all extents in a shape. The
`convert-shape-to-std` pass lowers this structure to an `scf.for` loop.

## Check the empty case

Predict the broadcast of `[0, 1]` and `[1, 4]`. The first axis
compares zero with one. The nonsingleton extent is zero, so the
result is `[0, 4]` and there are no elements. Taking the maximum
of the two extents on every axis would incorrectly create a row.

Compare this with `[]`, a shape with no axes. That is a scalar with
one element, not an empty vector. The product of an empty list of
extents starts and ends at one. The reduction example above makes
this convention visible in its initial accumulator.

## Common mistakes

`!shape.shape` and `tensor<?xindex>` are not the same thing. An extent tensor is
an ordinary runtime tensor of extents and cannot represent invalid shape
states. A `!shape.shape` can.

`!shape.size` and `index` are also not the same thing. `index` is a builtin
machine-sized integer-like type. `!shape.size` carries shape-specific unknown
and invalid behavior.

Witnesses are not booleans. A witness is a compiler token for an established
constraint. Use `shape.is_broadcastable` or `shape.shape_eq` when you need an
ordinary `i1` predicate.

`shape.assuming` is not a runtime `if`. It represents code that may assume a
witness is true. Later passes decide whether the associated constraint becomes
an assertion, folds away, or is removed.

`shape.any` is intentionally under-specified when inputs disagree. It should be
used only when prior reasoning makes the candidate shapes compatible enough for
the pipeline's purposes.

`shape.value_of` has undefined behavior for unknown or invalid
`!shape.value_shape` operands. It is not a dynamic verifier by itself.

`remove-shape-constraints` erases checks by replacing constraints with true
witnesses. Use `convert-shape-constraints` instead when runtime assertions must
be preserved.

## Source references

Important local source files:

- [`mlir/include/mlir/Dialect/Shape/IR/ShapeBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Shape/IR/ShapeBase.td) defines the dialect and
  core types: `!shape.shape`, `!shape.size`, `!shape.value_shape`, extent
  tensors, and `!shape.witness`.
- [`mlir/include/mlir/Dialect/Shape/IR/ShapeOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Shape/IR/ShapeOps.td) defines the Shape dialect
  operations.
- [`mlir/lib/Dialect/Shape/IR/Shape.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Shape/IR/Shape.cpp) implements parsing, verification,
  folding, canonicalization hooks, and operation behavior.
- [`mlir/lib/Dialect/Shape/IR/ShapeCanonicalization.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Shape/IR/ShapeCanonicalization.td) contains declarative
  canonicalization patterns.
- [`mlir/include/mlir/Dialect/Shape/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Shape/Transforms/Passes.td) declares
  `outline-shape-computation`, `remove-shape-constraints`, and
  `shape-to-shape-lowering`.
- [`mlir/lib/Dialect/Shape/Transforms/OutlineShapeComputation.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Shape/Transforms/OutlineShapeComputation.cpp) implements
  shape-computation outlining.
- [`mlir/lib/Dialect/Shape/Transforms/RemoveShapeConstraints.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Shape/Transforms/RemoveShapeConstraints.cpp) implements
  constraint removal.
- [`mlir/lib/Dialect/Shape/Transforms/ShapeToShapeLowering.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Shape/Transforms/ShapeToShapeLowering.cpp) implements
  Shape-to-Shape preparation for later lowering.
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td) declares `convert-shape-to-std` and
  `convert-shape-constraints`.
- [`mlir/lib/Conversion/ShapeToStandard/ShapeToStandard.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ShapeToStandard/ShapeToStandard.cpp) implements general
  Shape-to-standard lowering.
- [`mlir/lib/Conversion/ShapeToStandard/ConvertShapeConstraints.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ShapeToStandard/ConvertShapeConstraints.cpp) implements
  shape constraint lowering to assertions.
- [`mlir/test/Dialect/Shape/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Shape) contains parser, verifier, canonicalization, and
  transform tests for the dialect.
- [`mlir/test/Conversion/ShapeToStandard/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/ShapeToStandard) contains conversion tests.

The 40 operations are grouped below.

<details>
<summary>Names in this group (40)</summary>

```text
shape.add
shape.any
shape.assuming
shape.assuming_all
shape.assuming_yield
shape.broadcast
shape.concat
shape.const_shape
shape.const_size
shape.const_witness
shape.cstr_broadcastable
shape.cstr_eq
shape.cstr_require
shape.debug_print
shape.dim
shape.div
shape.from_extent_tensor
shape.from_extents
shape.func
shape.function_library
shape.get_extent
shape.index_to_size
shape.is_broadcastable
shape.max
shape.meet
shape.min
shape.mul
shape.num_elements
shape.rank
shape.reduce
shape.return
shape.shape_eq
shape.shape_of
shape.size_to_index
shape.split_at
shape.to_extent_tensor
shape.value_as_shape
shape.value_of
shape.with_shape
shape.yield
```

</details>
