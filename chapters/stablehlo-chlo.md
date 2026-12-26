# StableHLO `chlo` Dialect

A frontend author can translate `x + b` into four different
sequences of operations depending on whether `b` is a scalar,
a vector, a matrix or a tensor whose dimensions are known only
at runtime. Repeating those rules in each frontend is an easy
way to make two clients disagree about the same expression.

CHLO stands for **Client HLO**. It gives clients operations that
are convenient to emit, together with a common way to expand
them. Use it while the program still needs rules such as “align
shapes from the right.” Before passing the model to a consumer
that understands only [StableHLO](stablehlo-stablehlo.md), check
what that expansion actually produced.

## From one addition to two operations

[client-bias.mlir](../examples/ecosystem/client-bias.mlir)
describes the same computation as
[channel-bias.mlir](../examples/ecosystem/channel-bias.mlir).
The difference is who chooses the axis.

```mlir
func.func @bias(%x: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<2x3xf32> {
  %r = chlo.broadcast_add %x, %b :
      (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}
```

```bash
stablehlo-opt examples/ecosystem/client-bias.mlir \
  --chlo-legalize-to-stablehlo
```

To predict the output, put a leading 1 in front of the shorter
shape on paper. From right to left, each pair of extents must
match or one must be 1.

```text
matrix       2  3
bias         1  3
result       2  3
```

The vector doesn't need an actual reshape to `1x3`. The pass
uses `stablehlo.broadcast_in_dim` with `dims = [1]` and then
`stablehlo.add` on equal shapes. A lookup of `result[1,2]`
uses `matrix[1,2]` and `bias[2]`.

Replace both `tensor<3xf32>` annotations with `tensor<2xf32>`.
It is tempting to think two values should fit two rows. But
aligning from the right compares 2 against **3**, so the pass
rejects the broadcast. For a per-row bias, use a `2x1` input or
explicitly map a length-two vector to result dimension 0 with
`stablehlo.broadcast_in_dim`. Try the first repair: the extent
of 1 now repeats each row's bias across all three columns.

## Why did one operation turn into a region?

Change the original matrix and result from `2x3` to `?x3`.
Run the same command. The number of rows no longer appears in
the type. The pass now builds a more general shape calculation:

1. `shape.shape_of` exposes the operand extents as values.
2. `shape.cstr_broadcastable` produces a witness that the
   broadcast is allowed. `shape.assuming` places the work
   that relies on this condition inside a region.
3. `shape.broadcast` computes the common result shape.
   `stablehlo.dynamic_broadcast_in_dim` consumes that shape,
   and the final `add` still sees equal shapes.

For this particular pair of types, the number of rows can be
anything. A human can see why this works without a check. The
generic conversion still emits a witness. A witness is a
[Shape](shape.md) value, not a portable StableHLO assertion.
On the tested snapshot, `--chlo-pre-serialization-pipeline`
alone fails to legalize `shape.cstr_broadcastable` on this
variant. If your consumer accepts only StableHLO, refine shapes
when justified or supply a supported lowering for the remaining
constraints. Don't throw away the checks for truly unknown
dimensions.

## Core concepts

### Broadcasting

Most `chlo.broadcast_*` operations take two operands and an optional
`broadcast_dimensions` attribute. If the operands already have the same shape,
the legalization can become a direct StableHLO binary operation. If they need
NumPy-style broadcasting, the legalization inserts `stablehlo.broadcast_in_dim`
or `stablehlo.dynamic_broadcast_in_dim` style logic before the final operation.

For dynamic shapes, inspect the witnesses produced by the Shape dialect.

### Special Function Decomposition

Several CHLO operations are mathematical functions that StableHLO does not
always keep as single primitive operations. The legalization pipeline expands
them into StableHLO arithmetic, comparisons, selects, constants, and helper
operations.

Examples include inverse trigonometric functions, hyperbolic functions, error
functions, Bessel approximations, `polygamma`, and `zeta`.

### Higher-Level Operations

CHLO also has operations that are more structural than elementwise math.

`chlo.top_k` lowers to StableHLO operations such as `iota`, `sort`, and
`slice`. `chlo.scan` has a dedicated conversion that builds a StableHLO
`while`-style loop with slicing and dynamic update operations. `chlo.ragged_dot`
has custom lowering paths for its different ragged-dimension modes.

The important lesson is that CHLO operations may lower to one StableHLO op, but
they may also lower to a substantial StableHLO subgraph.

## Types and attributes

The inspected CHLO source does not define custom CHLO types. CHLO operations
mostly use ordinary MLIR tensor types.

CHLO does define attributes and enums used by specific operations:

| Attribute or enum | Used for |
| --- | --- |
| `comparison_direction` | Direction for `chlo.broadcast_compare`: `EQ`, `NE`, `GE`, `GT`, `LE`, or `LT`. |
| `comparison_type` | Comparison interpretation: `NOTYPE`, `FLOAT`, `TOTALORDER`, `SIGNED`, or `UNSIGNED`. |
| `precision` and precision config | Backend-specific precision hints for `chlo.ragged_dot`. |
| `#chlo.ragged_dot` | Dimension numbering for ragged dot: batching, contracting, ragged, and group dimensions. |
| `broadcast_dimensions` | Optional explicit broadcast mapping on broadcast binary operations. |

## Operation reference

::: {.op-index dialect="chlo"}
:::

The 51 operations include mathematical functions as well as shape-aware tensor operations.

### Broadcast Binary and Ternary Operations

| Operation | Purpose |
| --- | --- |
| `chlo.broadcast_add` | Add with CHLO broadcasting semantics. |
| `chlo.broadcast_and` | Logical or bitwise and with broadcasting. |
| `chlo.broadcast_atan2` | Two-argument arctangent with broadcasting. |
| `chlo.broadcast_compare` | Compare with broadcasting and CHLO comparison attributes. |
| `chlo.broadcast_complex` | Build complex values from real and imaginary operands with broadcasting. |
| `chlo.broadcast_divide` | Divide with broadcasting. |
| `chlo.broadcast_maximum` | Maximum with broadcasting. |
| `chlo.broadcast_minimum` | Minimum with broadcasting. |
| `chlo.broadcast_multiply` | Multiply with broadcasting. |
| `chlo.broadcast_next_after` | Next representable floating-point value with broadcasting. |
| `chlo.broadcast_or` | Logical or bitwise or with broadcasting. |
| `chlo.broadcast_polygamma` | Polygamma with broadcasting. |
| `chlo.broadcast_power` | Power with broadcasting. |
| `chlo.broadcast_remainder` | Remainder with broadcasting. |
| `chlo.broadcast_select` | Select between two tensors using a predicate, with broadcasting. |
| `chlo.broadcast_shift_left` | Left shift with broadcasting. |
| `chlo.broadcast_shift_right_arithmetic` | Arithmetic right shift with broadcasting. |
| `chlo.broadcast_shift_right_logical` | Logical right shift with broadcasting. |
| `chlo.broadcast_subtract` | Subtract with broadcasting. |
| `chlo.broadcast_xor` | Logical or bitwise xor with broadcasting. |
| `chlo.broadcast_zeta` | Hurwitz zeta with broadcasting. |

### Unary Math and Predicates

| Operation | Purpose |
| --- | --- |
| `chlo._asin_acos_kernel` | Internal helper used by inverse trigonometric decompositions. |
| `chlo.acos` | Elementwise arccosine. |
| `chlo.acosh` | Elementwise inverse hyperbolic cosine. |
| `chlo.asin` | Elementwise arcsine. |
| `chlo.asinh` | Elementwise inverse hyperbolic sine. |
| `chlo.atan` | Elementwise arctangent. |
| `chlo.atanh` | Elementwise inverse hyperbolic tangent. |
| `chlo.bessel_i1e` | Exponentially scaled modified Bessel function of order one. |
| `chlo.conj` | Complex conjugate, or identity for non-complex values. |
| `chlo.cosh` | Elementwise hyperbolic cosine. |
| `chlo.digamma` | Elementwise digamma function. |
| `chlo.erf` | Elementwise error function. |
| `chlo.erf_inv` | Elementwise inverse error function. |
| `chlo.erfc` | Elementwise complementary error function. |
| `chlo.is_inf` | Test for positive or negative infinity. |
| `chlo.is_neg_inf` | Test for negative infinity. |
| `chlo.is_pos_inf` | Test for positive infinity. |
| `chlo.lgamma` | Elementwise log gamma function. |
| `chlo.sinh` | Elementwise hyperbolic sine. |
| `chlo.square` | Elementwise square, with complex-aware semantics. |
| `chlo.tan` | Elementwise tangent. |

### Non-Broadcast Binary Special Functions

| Operation | Purpose |
| --- | --- |
| `chlo.mulhi` | Keep the upper half of a widened integer product. For 8-bit inputs 20 and 15, the product is 300 (`0x012c`); the high byte is 1 and the low byte is 44. |
| `chlo.next_after` | Next representable floating-point value in the direction of another value. |
| `chlo.polygamma` | Polygamma function. |
| `chlo.zeta` | Hurwitz zeta function. |

### Constants and Higher-Level Operations

| Operation | Purpose |
| --- | --- |
| `chlo.constant` | CHLO constant, lowered directly to StableHLO constant. |
| `chlo.constant_like` | Create a splat constant with the same shape as another tensor. |
| `chlo.ragged_dot` | Matrix multiplication with one ragged dimension and optional group dimension. |
| `chlo.scan` | Apply a region along one dimension, producing scan outputs and carries. |
| `chlo.top_k` | Return the top `k` values and indices along the last dimension. |

## Transformations and conversions

Start with the single conversion pass to inspect its output before cleanup:

| Pass | What it does |
| --- | --- |
| `chlo-legalize-to-stablehlo` | Lowers CHLO operations to StableHLO and Shape operations. |

The pass is backed by rewrite-pattern APIs:

| API or pattern family | What it handles |
| --- | --- |
| `populateChloToStablehloPatterns` | Registers the full CHLO-to-StableHLO legalization pattern set. |
| `populateChloConstantLikePattern` | Registers the `chlo.constant_like` lowering pattern. |
| Broadcasting patterns | Lower `chlo.broadcast_*` operations either directly to StableHLO binary ops or through explicit StableHLO broadcasting. |
| Generated CHLO decomposition patterns | Lower mathematical CHLO functions such as `asin`, `acos`, `acosh`, `asinh`, complex `atan`, complex `atanh`, and `square`. |
| Custom decomposition patterns | Lower functions such as `bessel_i1e`, `cosh`, `digamma`, `erf`, `erfc`, `erf_inv`, `lgamma`, `next_after`, `polygamma`, `sinh`, and `zeta`. |
| Structural conversion patterns | Lower `chlo.top_k`, `chlo.ragged_dot`, and `chlo.scan` using StableHLO subgraphs. |

Important examples:

- `chlo.broadcast_add` becomes explicit broadcasting plus
  `stablehlo.add`.
- `chlo.broadcast_compare` becomes explicit broadcasting plus
  `stablehlo.compare`, translating CHLO comparison attributes to StableHLO
  comparison attributes.
- `chlo.constant_like` becomes a `stablehlo.constant` for static shapes, or a
  constant plus dynamic broadcast for dynamic shapes.
- `chlo.top_k` becomes a sequence based on `stablehlo.iota`,
  `stablehlo.sort`, and `stablehlo.slice`.
- `chlo.scan` becomes a loop-like StableHLO form using `stablehlo.while`,
  slicing, and `stablehlo.dynamic_update_slice`.

There is no separate CHLO-to-Linalg or CHLO-to-TOSA conversion path in the
source tree. Where all the required conversions are supported, use:

```text
chlo
  -> chlo-legalize-to-stablehlo
  -> stablehlo + shape
  -> stablehlo-legalize-to-linalg or stablehlo-legalize-to-tosa
```

## A test where checking the values is insufficient

In [top-two.mlir](../examples/ecosystem/top-two.mlir), find the
two highest scores **and** which two entries produced them:

```mlir
func.func @best(%x: tensor<4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %v, %i = chlo.top_k(%x, k=2) :
      tensor<4xf32> -> (tensor<2xf32>, tensor<2xi32>)
  return %v, %i : tensor<2xf32>, tensor<2xi32>
}
```

```bash
stablehlo-opt examples/ecosystem/top-two.mlir \
  --chlo-legalize-to-stablehlo -o best.mlir
stablehlo-translate best.mlir --interpret --interpreter-print-dense \
  --args='[dense<[5., 9., 1., 9.]> : tensor<4xf32>]'
```

The values are `[9,9]`. The printer may show `dense<9.0>`
with type `tensor<2xf32>`, a compact way to write a repeated
value. The indices must be `[1,3]`, not `[3,1]`. Equal values
put the lower input index first.

Look in `best.mlir` for three pieces of evidence. An `iota`
creates the positions `[0,1,2,3]`. A stable descending sort
carries those positions along with their scores, so equal
scores keep their input order. Two slices take the first two
positions from the sorted values **and** the associated indices.
A faster implementation can avoid sorting all four elements;
it still has to get this tie right. A regression test that
compares only the scores would let an error through.

## Sources and tests

- [Dialect definitions](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/dialect/ChloOps.td)
- [Broadcast and structural rewrites](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/transforms/ChloLegalizeToStablehlo.cpp)
- [Shape combinations and dimension mappings](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/tests/chlo/chlo_legalize_to_stablehlo_broadcast.mlir)
- [Dynamic legalization tests](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/tests/chlo/chlo_legalize_to_stablehlo_dynamic.mlir)
- [Top-k ordering and result types](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/dialect/ChloOps.td#L914)
