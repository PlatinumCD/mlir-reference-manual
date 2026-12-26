# StableHLO `stablehlo` Dialect

A frontend sends a model to a compiler written by a different
team. Both teams know what “add a bias and sum” means. Until
they agree on **which axis** gets the bias, **which axis**
disappears, and **what kind of number** the addition uses, they
can still produce different answers.

StableHLO gives the two teams a shared specification for tensor
computations. The frontend can stop carrying the original Python
objects. The backend can still choose between a library call,
a vectorized loop and a fused kernel. The agreement is about
the program's meaning. It doesn't require either team to pick
the other's implementation.

## Two different uses of dimension 1

Start with the channel bias from the
[ecosystem bridge](external-ecosystem.md). Now return one score
per row. Here is [row-totals.mlir](../examples/ecosystem/row-totals.mlir):

```mlir
func.func @row_totals(%x: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<2xf32> {
  %rows = stablehlo.broadcast_in_dim %b, dims = [1] :
      (tensor<3xf32>) -> tensor<2x3xf32>
  %sum = stablehlo.add %x, %rows : tensor<2x3xf32>
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %r = stablehlo.reduce(%sum init: %zero) applies stablehlo.add
      across dimensions = [1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}
```

Cover the result types with your hand and reconstruct them.

1. `dims = [1]` maps the **only** axis of the bias to output
   axis 1. For a position `[i,j]`, read `b[j]`. The missing
   row coordinate means we reuse the vector for every row.
2. The two inputs to `stablehlo.add` now have the same
   `2x3` shape. The operation does not silently perform the
   earlier broadcast. A frontend that wants implicit broadcasting
   can start in [CHLO](stablehlo-chlo.md).
3. `across dimensions = [1]` on `reduce` **removes** that
   axis. The three values in each row contribute to one result,
   so two rows give a length-two vector. The initializer has
   type `tensor<f32>`: a rank-zero tensor containing one number,
   not a length-one vector.

Try the reference implementation:

```bash
stablehlo-translate examples/ecosystem/row-totals.mlir \
  --interpret --interpreter-print-dense \
  --args='[dense<[[1., 2., 3.], [4., 5., 6.]]> : tensor<2x3xf32>, dense<[10., 20., 30.]> : tensor<3xf32>]'
```

The sum before the reduction is `[[11,22,33],[14,25,36]]`.
The scores are `[66,75]`. Change **only** the reduction dimension
to 0 and both `tensor<2xf32>` result annotations to `tensor<3xf32>`.
The same inputs now give `[25,47,69]`, the three column totals.
Changing the broadcast dimension to 0 instead would try to line
up three bias values with just two rows. The verifier catches
that mismatch, but on a square matrix the wrong axis could be
perfectly well typed.

## Open the shorthand

```bash
stablehlo-opt examples/ecosystem/row-totals.mlir --mlir-print-op-generic
stablehlo-opt examples/ecosystem/row-totals.mlir --stablehlo-legalize-to-linalg
```

In the first dump, look inside `"stablehlo.reduce"`. The terse
`applies stablehlo.add` expands into a [region](terminology/region.md)
taking two scalar tensors and returning their sum via
`stablehlo.return`. That terminator supplies the next partial
result. The later `func.return` supplies the final vector to
the caller.

In the [Linalg](linalg.md) dump, find the fill with zero and
the two iterator kinds, `parallel` and `reduction`. The input
map uses `(i,j)` while the result map keeps only `(i)`. Two
rows may be processed independently. Two columns of the same
row contribute to the same total. This is the point where the
choice of dimension begins to constrain scheduling.

## Core concepts

### Tensor semantics

Most StableHLO values are tensors. Operations describe what computation should
happen, not how to schedule it. For example, `stablehlo.add` means elementwise
addition over compatible tensor shapes; it does not say whether the target will
use a vector instruction, a GPU kernel, or a library call.

This makes the dialect a good boundary format. The receiving compiler can pick
the implementation strategy later.

### Static and Dynamic Shapes

StableHLO supports both static and dynamic tensor shapes. Some operations have
static forms, such as `stablehlo.reshape`, `stablehlo.slice`, and
`stablehlo.broadcast_in_dim`. Others carry runtime quantities such as start indices or output shapes, as in
`stablehlo.dynamic_reshape`, `stablehlo.dynamic_slice`,
`stablehlo.dynamic_pad`, and `stablehlo.dynamic_broadcast_in_dim`.

The transform pipeline can canonicalize dynamic operations to static operations
when shape operands are known constants.

### Regions

Several StableHLO operations contain regions. A region is a nested block of MLIR
that describes a computation used by the parent operation.

Examples:

- `stablehlo.reduce` has a reducer region;
- `stablehlo.reduce_window` has a reducer region;
- `stablehlo.sort` has a comparator region;
- `stablehlo.map` applies a region elementwise;
- `stablehlo.if`, `stablehlo.case`, and `stablehlo.while` hold control-flow
  bodies.

Inside these regions, `stablehlo.return` terminates the StableHLO region and
returns values to the parent operation.

### Tokens and Side Effects

Most tensor math is pure, but ML programs sometimes need ordered side effects:
input feeds, output feeds, sends, receives, and runtime calls. StableHLO models
ordering with `!stablehlo.token` and operations such as `stablehlo.after_all`,
`stablehlo.infeed`, `stablehlo.outfeed`, `stablehlo.send`, and
`stablehlo.recv`.

The token is not data being computed by the model. It is an ordering handle
that tells later passes which side effects must happen before others.

### Collectives and SPMD Meaning

StableHLO includes collective operations for distributed computation:
`stablehlo.all_reduce`, `stablehlo.all_gather`, `stablehlo.all_to_all`,
`stablehlo.reduce_scatter`, `stablehlo.collective_broadcast`, and
`stablehlo.collective_permute`.

These operations imply a parallel execution model. They do not merely compute a
local tensor result; they communicate between replicas or partitions according
to attributes such as replica groups, channels, and partition IDs.

### Compatibility and VHLO

StableHLO evolves. To keep old serialized programs usable and new serialized
programs understandable, the project also uses VHLO, a versioned form of HLO
operations. StableHLO can be legalized to VHLO for serialization, converted
between VHLO versions, and legalized back to StableHLO.

The compatibility policy applies to supported portable artifacts. A text dump of arbitrary mixed-dialect MLIR is not such an artifact.

## Types

StableHLO mostly uses MLIR tensor types, including quantized element types. The
dialect itself adds two important non-tensor types:

| Type | Meaning |
| --- | --- |
| `!stablehlo.token` | Ordering token for side-effecting operations. |
| `!stablehlo.future<...>` | Handle for async StableHLO results. |

## Important Attributes

Many StableHLO operations are compact because their detailed layout or algorithm
information is stored in attributes.

| Attribute family | Used for |
| --- | --- |
| `#stablehlo.gather` | Dimension numbering for `stablehlo.gather` and `stablehlo.dynamic_gather`. |
| `#stablehlo.scatter` | Dimension numbering for `stablehlo.scatter`. |
| `#stablehlo.dot` | Batching and contracting dimensions for `stablehlo.dot_general`. |
| `#stablehlo.dot_algorithm` | Precision and accumulation constraints for dot-like operations. |
| `#stablehlo.conv` | Input, kernel, and output dimension numbering for `stablehlo.convolution` and `stablehlo.dynamic_conv`. |
| `#stablehlo.channel_handle` | Communication channel identity for send, receive, and collective operations. |
| `#stablehlo.output_operand_alias` | Output-to-operand aliasing on `stablehlo.custom_call`. |
| `#stablehlo.type_extensions` | Bounds and StableHLO-specific tensor type properties. |
| `#stablehlo.result_accuracy` | Accuracy requests for transcendental math operations. |
| Mesh and axis attributes | Replica group and mesh-axis modeling for collective operations. |
| Enum attributes | Precision, FFT type, RNG distribution, RNG algorithm, comparison direction, comparison type, transpose flag, and custom-call API version. |

## Operation reference

::: {.op-index dialect="stablehlo"}
:::

The 121 operations in this snapshot are grouped below by purpose.

### Constants, Control, Tokens, Calls, and Tuples

| Operation | Purpose |
| --- | --- |
| `stablehlo.constant` | Create a tensor value from a literal attribute. |
| `stablehlo.create_token` | Create a token value; this is compatibility-era behavior. |
| `stablehlo.after_all` | Join zero or more tokens into one ordered token. |
| `stablehlo.optimization_barrier` | Prevent certain optimizations from moving values across the barrier. |
| `stablehlo.tuple` | Pack multiple values into a tuple. |
| `stablehlo.get_tuple_element` | Extract one element from a tuple. |
| `stablehlo.return` | Terminator for StableHLO regions. |
| `stablehlo.if` | Select between true and false regions. |
| `stablehlo.case` | Select one region from multiple branches by index. |
| `stablehlo.while` | Loop with condition and body regions. |
| `stablehlo.custom_call` | Call runtime- or backend-defined functionality. |
| `stablehlo.composite` | Wrap a higher-level composite operation with a decomposition function. |
| `stablehlo.infeed` | Read values from an external input feed, ordered by token. |
| `stablehlo.outfeed` | Write values to an external output feed, ordered by token. |
| `stablehlo.send` | Send values through a channel. |
| `stablehlo.recv` | Receive values through a channel. |
| `stablehlo.async_start` | Start an async computation and produce a future. |
| `stablehlo.async_done` | Resolve a future back to a tensor result. |

### Elementwise and Scalar-Like Tensor Math

| Operation | Purpose |
| --- | --- |
| `stablehlo.abs` | Elementwise absolute value. |
| `stablehlo.add` | Elementwise addition. |
| `stablehlo.and` | Elementwise bitwise or logical and. |
| `stablehlo.atan2` | Elementwise two-argument arctangent. |
| `stablehlo.bitcast_convert` | Reinterpret bits while converting tensor element type. |
| `stablehlo.cbrt` | Elementwise cube root. |
| `stablehlo.ceil` | Elementwise ceiling. |
| `stablehlo.clamp` | Clamp each element between minimum and maximum tensors. |
| `stablehlo.compare` | Elementwise comparison using a direction and comparison type. |
| `stablehlo.complex` | Build complex values from real and imaginary tensors. |
| `stablehlo.convert` | Convert each element to a different element type. |
| `stablehlo.cosine` | Elementwise cosine. |
| `stablehlo.count_leading_zeros` | Count leading zero bits elementwise. |
| `stablehlo.divide` | Elementwise division. |
| `stablehlo.exp2` | Base-two exponential. At 3 the result is 8. |
| `stablehlo.log2` | Base-two logarithm. At 8 the result is 3. |
| `stablehlo.fma` | Fused multiply-add, with a single rounding of the result. Splitting it into a multiply and an add can change the last bits. |
| `stablehlo.exponential` | Elementwise exponential. |
| `stablehlo.exponential_minus_one` | Elementwise exp(x) - 1. |
| `stablehlo.floor` | Elementwise floor. |
| `stablehlo.imag` | Extract the imaginary part of complex values. |
| `stablehlo.is_finite` | Test whether floating-point values are finite. |
| `stablehlo.log` | Elementwise natural logarithm. |
| `stablehlo.log_plus_one` | Elementwise log(1 + x). |
| `stablehlo.logistic` | Elementwise logistic sigmoid. |
| `stablehlo.maximum` | Elementwise maximum. |
| `stablehlo.minimum` | Elementwise minimum. |
| `stablehlo.multiply` | Elementwise multiplication. |
| `stablehlo.negate` | Elementwise negation. |
| `stablehlo.not` | Elementwise bitwise or logical not. |
| `stablehlo.or` | Elementwise bitwise or logical or. |
| `stablehlo.popcnt` | Count set bits elementwise. |
| `stablehlo.power` | Elementwise power. |
| `stablehlo.real` | Extract the real part of complex values. |
| `stablehlo.reduce_precision` | Reduce floating-point mantissa and exponent precision. |
| `stablehlo.remainder` | Elementwise remainder. |
| `stablehlo.round_nearest_afz` | Round to nearest with away-from-zero tie behavior. |
| `stablehlo.round_nearest_even` | Round to nearest with ties to even. |
| `stablehlo.rsqrt` | Elementwise reciprocal square root. |
| `stablehlo.select` | Elementwise choose between two values using a predicate. |
| `stablehlo.shift_left` | Elementwise left shift. |
| `stablehlo.shift_right_arithmetic` | Elementwise arithmetic right shift. |
| `stablehlo.shift_right_logical` | Elementwise logical right shift. |
| `stablehlo.sign` | Elementwise sign. |
| `stablehlo.sine` | Elementwise sine. |
| `stablehlo.sqrt` | Elementwise square root. |
| `stablehlo.subtract` | Elementwise subtraction. |
| `stablehlo.tan` | Elementwise tangent. |
| `stablehlo.tanh` | Elementwise hyperbolic tangent. |
| `stablehlo.xor` | Elementwise bitwise or logical exclusive-or. |

### Shape, Indexing, Layout, and Tensor Movement

| Operation | Purpose |
| --- | --- |
| `stablehlo.broadcast` | Broadcast by adding dimensions at the front. |
| `stablehlo.broadcast_in_dim` | Broadcast into an explicitly mapped result shape. |
| `stablehlo.dynamic_broadcast_in_dim` | Broadcast to a shape provided by an operand. |
| `stablehlo.concatenate` | Concatenate tensors along one dimension. |
| `stablehlo.iota` | Create a tensor filled with increasing indices along one dimension. |
| `stablehlo.dynamic_iota` | Create an iota tensor with runtime-provided shape. |
| `stablehlo.reshape` | Change tensor shape without changing element order. |
| `stablehlo.dynamic_reshape` | Reshape using a runtime-provided shape. |
| `stablehlo.transpose` | Permute tensor dimensions. |
| `stablehlo.reverse` | Reverse elements along selected dimensions. |
| `stablehlo.slice` | Extract a static slice. |
| `stablehlo.dynamic_slice` | Extract a slice with runtime start indices. |
| `stablehlo.real_dynamic_slice` | Slice using start, limit, and stride operands. |
| `stablehlo.dynamic_update_slice` | Update a slice at runtime start indices. |
| `stablehlo.pad` | Pad a tensor with static edge and interior padding. |
| `stablehlo.dynamic_pad` | Pad a tensor with runtime padding values. |
| `stablehlo.gather` | Gather slices from an operand using index tensors. |
| `stablehlo.dynamic_gather` | Gather with runtime-provided slice sizes. |
| `stablehlo.scatter` | Scatter updates into an operand using index tensors. |
| `stablehlo.get_dimension_size` | Return one dimension size as a tensor scalar. |
| `stablehlo.set_dimension_size` | Refine or attach a dynamic dimension size. |
| `stablehlo.sort` | Sort tensors along a dimension using a comparator region. |
| `stablehlo.torch_index_select` | Compatibility operation for Torch-style index selection. |

### Reductions, Higher-Order Tensor Ops, and Windows

| Operation | Purpose |
| --- | --- |
| `stablehlo.map` | Apply a region elementwise to one or more tensors. |
| `stablehlo.reduce` | Reduce one or more tensors across selected dimensions. |
| `stablehlo.reduce_window` | Reduce values over sliding windows. |
| `stablehlo.select_and_scatter` | Select values from windows and scatter updates back. |

### ML Kernels, Linear Algebra, and Numeric Primitives

| Operation | Purpose |
| --- | --- |
| `stablehlo.batch_norm_grad` | Batch-normalization backward computation. |
| `stablehlo.batch_norm_inference` | Batch-normalization inference computation. |
| `stablehlo.batch_norm_training` | Batch-normalization training computation. |
| `stablehlo.cholesky` | Cholesky factorization. |
| `stablehlo.convolution` | General N-dimensional convolution. |
| `stablehlo.dynamic_conv` | Convolution with dynamic window or padding information. |
| `stablehlo.dot` | Basic dot product. |
| `stablehlo.dot_general` | Dot product with explicit batching and contracting dimensions. |
| `stablehlo.einsum` | Einstein-summation style tensor contraction. |
| `stablehlo.unary_einsum` | Unary einsum-style tensor transform. |
| `stablehlo.fft` | Fast Fourier transform. |
| `stablehlo.rng` | Random values from a distribution. |
| `stablehlo.rng_bit_generator` | Random bits and updated RNG state. |
| `stablehlo.triangular_solve` | Solve triangular linear systems. |

### Distribution and Collectives

| Operation | Purpose |
| --- | --- |
| `stablehlo.replica_id` | Return the current replica ID. |
| `stablehlo.partition_id` | Return the current partition ID. |
| `stablehlo.all_gather` | Gather values from participants into larger tensors. |
| `stablehlo.all_reduce` | Reduce values across participants and give the result to each participant. |
| `stablehlo.collective_reduce` | Reduce to the root of a process group. The other ranks cannot assume they receive the same answer. |
| `stablehlo.reduce_scatter` | Reduce across participants and scatter slices of the result. |
| `stablehlo.all_to_all` | Exchange split tensor pieces between participants. |
| `stablehlo.collective_broadcast` | Broadcast from source participants to others. |
| `stablehlo.collective_permute` | Send values according to source-target participant pairs. |
| `stablehlo.cross-replica-sum` | Compatibility operation for cross-replica summation. |

### Quantization

| Operation | Purpose |
| --- | --- |
| `stablehlo.uniform_quantize` | Convert floating-point tensor values to uniform quantized values. |
| `stablehlo.uniform_dequantize` | Convert uniform quantized values back to floating-point tensor values. |

## Transformations and conversions

StableHLO has two kinds of compiler support:

- transformations that keep the program in StableHLO or VHLO while improving,
  checking, refining, or versioning it;
- conversions that lower StableHLO to another dialect or legalize another
  dialect into StableHLO.

### StableHLO Transform Passes

| Pass | What it does |
| --- | --- |
| `chlo-legalize-to-stablehlo` | Lowers CHLO helper operations to StableHLO and Shape operations. |
| `shape-legalize-to-stablehlo` | Legalizes shape-related operations into StableHLO. |
| `stablehlo-canonicalize-dynamism` | Rewrites dynamic StableHLO ops to static forms when dynamic operands are constants. |
| `stablehlo-check-shape-assertions` | Validates and removes `custom_call @shape_assertion` operations when shape constraints hold. |
| `stablehlo-compatibility-expander` | Decomposes newer StableHLO features into forms supported by an older target version. |
| `stablehlo-complex-math-expander` | Expands complex math operations into real-valued StableHLO math. |
| `stablehlo-convert-to-signless` | Converts signed or unsigned integer IR toward signless integer types. |
| `stablehlo-legalize-composite-to-call` | Replaces `stablehlo.composite` with calls to their decomposition functions. |
| `stablehlo-legalize-deprecated-ops` | Rewrites deprecated operations to long-term supported forms when possible. |
| `stablehlo-legalize-qdq-to-quantized-op` | Fuses dequantize-operation-quantize patterns into quantized StableHLO operations. |
| `stablehlo-legalize-quantized-op-to-qdq` | Decomposes quantized StableHLO operations into dequantize, floating-point operation, and quantize. |
| `stablehlo-legalize-quant-to-math` | Rewrites quantized operations into primitive integer and floating-point math. |
| `stablehlo-legalize-to-vhlo` | Converts StableHLO to versioned VHLO for compatibility and serialization workflows. |
| `stablehlo-refine-arguments` | Refines `main` function argument shapes using a provided type signature. |
| `stablehlo-refine-shapes` | Propagates refined shapes through a StableHLO module. |
| `vhlo-legalize-to-stablehlo` | Converts versioned VHLO back to StableHLO. |
| `vhlo-to-version` | Converts VHLO between target versions. |
| `stablehlo-wrap-in-composite` | Wraps selected StableHLO ops in `stablehlo.composite` with generated decomposition functions. |

### Optimization Passes

| Pass | What it does |
| --- | --- |
| `stablehlo-aggressive-folder` | Folds StableHLO operations into constants when profitable and allowed by element limits. |
| `stablehlo-aggressive-simplification` | Applies algebraic and structural simplifications such as removing identity broadcasts, reshapes, tuple round-trips, zero arithmetic, and unused reduce inputs. |
| `stablehlo-target-independent-optimization` | Runs the preferred combined target-independent StableHLO simplification and folding pipeline. |

### Conversion Passes

| Pass | What it does |
| --- | --- |
| `stablehlo-legalize-to-linalg` | Lowers StableHLO to Linalg, plus supporting dialects such as `bufferization`, `complex`, `math`, `memref`, `scf`, `shape`, and `sparse_tensor`. |
| `stablehlo-legalize-to-tosa` | Lowers StableHLO to TOSA. |
| `stablehlo-prepare-for-tosa` | Rewrites StableHLO into forms that are easier to lower to TOSA, such as simplifying some `dot_general` cases. |
| `stablehlo-quant-legalize-to-tosa-rescale` | Converts StableHLO quantized patterns to TOSA rescale-based forms. |
| `tosa-rescale-legalize-to-stablehlo` | Rewrites TOSA rescale operations into StableHLO primitive math. |

## How stable is a sum?

Consider `[1.0e20, -1.0e20, 1.0]` in single precision.
Grouping the first two values cancels them and leaves 1.
Grouping the last two loses the 1 to rounding before cancellation
and leaves 0. Both groupings keep the original order of the
three elements.

The [reduction specification](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/docs/spec.md#L5325)
allows the implementation to choose the reduction tree. It can
also introduce the initializer at different points. Use an identity
such as zero for addition; don't use the initializer to add a
one-time fee to every total. Put that addition **after** the
reduction. Exact integer-valued examples like the small one above
are useful for finding a wrong axis. Use a separate numerical
test, including cancellation and an appropriate error criterion,
to evaluate a change of reduction strategy.

When handing the file to another tool, distinguish three
questions. Does it implement the operations you use? Can it read
the chosen [portable artifact version](stablehlo-vhlo.md)? Does
it implement any external targets named by `custom_call`? A
successful decode doesn't supply a missing runtime kernel, and
a portable artifact doesn't promise identical floating-point
rounding across schedules.

## Sources and tests

- [Dialect definitions](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/dialect/StablehloOps.td)
- [Broadcast coordinates and dimension constraints](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/docs/spec.md#L1497)
- [Reduction order, initialization and output shapes](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/docs/spec.md#L5325)
- [Linalg lowering examples](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/conversions/linalg/tests/reduce.mlir)
- [Transformation options](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/transforms/Passes.td)
- [Scope of the compatibility guarantees](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/docs/compatibility.md)
