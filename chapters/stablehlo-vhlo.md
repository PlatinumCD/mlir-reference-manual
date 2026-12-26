# StableHLO `vhlo` Dialect

You have a model exported last year and a compiler built today.
The model includes a convolution that didn't spell out one of
its options. If a default changed between releases, which value
should the reader supply? The writer's default is part of what
the model meant. Guessing from today's syntax is dangerous.

VHLO, or Versioned HLO, gives [StableHLO](stablehlo-stablehlo.md)
a vocabulary for the data that crosses that time gap. It can
make defaults explicit and keep distinct versions of an operation
when its representation changes. A program normally enters VHLO
to travel between tools. It returns to StableHLO before the
receiver starts optimizing the computation.

## Inspect a message before sending it

Use the two-operation [bias function](../examples/ecosystem/channel-bias.mlir):

```bash
stablehlo-opt examples/ecosystem/channel-bias.mlir \
  --stablehlo-legalize-to-vhlo
```

Find the following in the output:

- `vhlo.func_v1` encodes the function. Even the function
  boundary needs to survive the trip.
- `vhlo.broadcast_in_dim_v1` carries an explicit
  `broadcast_dimensions` value. Follow it to the dense integer
  1. This is still the choice to index the bias by column.
- `vhlo.add_v1` consumes two values of type
  `!vhlo.tensor_v1<2x3x!vhlo.f32_v1>`. The tensor container
  and its element type each have a version of their own.

The suffix `_v1` identifies a **schema for that individual
construct**. It does not say that the whole model targets
StableHLO 1.0.0. A newer artifact can legitimately use `add_v1`
alongside another operation with a `_v2` suffix. Searching for
the largest suffix is not a way to find the minimum reader
version.

## Write, read, then compute

The previous command is a text inspection tool. For interchange,
use the portable artifact writer and choose a version the receiver
supports. This small example needs no new features:

```bash
stablehlo-translate examples/ecosystem/channel-bias.mlir \
  --serialize --target=1.0.0 -o bias.mlirbc
stablehlo-translate bias.mlirbc --deserialize \
  --print-stablehlo-version -o restored.mlir
stablehlo-translate restored.mlir --interpret --interpreter-print-dense \
  --args='[dense<[[1., 2., 3.], [4., 5., 6.]]> : tensor<2x3xf32>, dense<[10., 20., 30.]> : tensor<3xf32>]'
```

Check the reported version, then look for a restored
`stablehlo.broadcast_in_dim` mapping to axis 1 and a
`stablehlo.add`. The [interpreter](stablehlo-interpreter.md)
should return `[[11,22,33],[14,25,36]]`. Comparing text alone
would be too strict about temporary names and too weak about
the behavior of the receiving implementation. Running both
commands in the same build tests the writer's target conversion
and the reader's upgrade path, not an independent old compiler.

The [compatibility policy](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/docs/compatibility.md#L27)
distinguishes an older writer and newer reader (builds less
than five years apart) from a newer writer and older reader
(less than two years apart, excluding newer features the reader
cannot represent). These are conditions on the specified portable
artifact APIs and semantics. They aren't guarantees for a
hand-edited VHLO dump, arbitrary MLIR bytecode, or a proprietary
kernel referenced by name.

## Versioned types

VHLO defines versioned types for scalar elements, shaped containers, quantization, functions, buffers, tokens, and compatibility helpers.

Boolean and numeric scalar types:

- `!vhlo.bool_v1`
- `!vhlo.index_v1`
- `!vhlo.i2_v1`, `!vhlo.i4_v1`, `!vhlo.i8_v1`, `!vhlo.i16_v1`, `!vhlo.i32_v1`, `!vhlo.i64_v1`
- `!vhlo.ui2_v1`, `!vhlo.ui4_v1`, `!vhlo.ui8_v1`, `!vhlo.ui16_v1`, `!vhlo.ui32_v1`, `!vhlo.ui64_v1`
- `!vhlo.bf16_v1`, `!vhlo.f16_v1`, `!vhlo.f32_v1`, `!vhlo.f64_v1`
- `!vhlo.f4E2M1FN_v1`, `!vhlo.f6E2M3FN_v1`, `!vhlo.f6E3M2FN_v1`
- `!vhlo.f8E3M4_v1`, `!vhlo.f8E4M3_v1`, `!vhlo.f8E4M3FN_v1`, `!vhlo.f8E5M2_v1`
- `!vhlo.f8E4M3FNUZ_v1`, `!vhlo.f8E4M3B11FNUZ_v1`, `!vhlo.f8E5M2FNUZ_v1`, `!vhlo.f8E8M0FNU_v1`
- `!vhlo.tf31_v1`

Compound and special types:

- `!vhlo.complex_v1` wraps a versioned floating-point element type.
- `!vhlo.tensor_v1` is the ranked tensor container.
- `!vhlo.unranked_tensor_v1` is the unranked tensor container.
- `!vhlo.buffer_v1` is a ranked buffer container.
- `!vhlo.tuple_v1` groups multiple VHLO types.
- `!vhlo.func_v1` represents function signatures.
- `!vhlo.none_v1` represents absence of a value where compatibility needs a type.
- `!vhlo.token_v1` models ordering tokens used by side-effecting StableHLO operations.
- `!vhlo.future_v1` represents asynchronous future values.
- `!vhlo.witness_v1` represents a witness value used by shape-style constraints.
- `!vhlo.quant_v1` and `!vhlo.quant_per_axis_v1` represent uniform quantized types.

## Versioned attributes

VHLO has primitive container attributes:

- `#vhlo.array_v1`
- `#vhlo.bool_v1`
- `#vhlo.dict_v1`
- `#vhlo.float_v1`
- `#vhlo.integer_v1`
- `#vhlo.string_v1`
- `#vhlo.tensor_v1`
- `#vhlo.type_v1`
- `#vhlo.type_extensions_v1`

It also has StableHLO-specific structural attributes:

- `#vhlo.output_operand_alias_v1`
- `#vhlo.result_accuracy_v1`
- `#vhlo.sub_axis_info_v1`
- `#vhlo.axis_ref_v1`
- `#vhlo.replica_group_mesh_axes_v1`
- `#vhlo.mesh_axis_v1`
- `#vhlo.mesh_v1`

And it carries enum-style attributes that mirror StableHLO enumerations:

- `#vhlo.comparison_direction_v1`
- `#vhlo.comparison_type_v1`
- `#vhlo.custom_call_api_version_v1`
- `#vhlo.fft_type_v1`
- `#vhlo.precision_v1`
- `#vhlo.rng_algorithm_v1`
- `#vhlo.rng_distribution_v1`
- `#vhlo.transpose_v1`
- `#vhlo.result_accuracy_mode_v1`

These attributes matter because compatibility is not only about operations. A program can fail to target an older version because an attribute or nested type did not exist yet.

## Operation reference

::: {.op-index dialect="vhlo"}
:::

VHLO defines 149 operation names. They are easier to understand by role, but the exact names matter because each name is part of the serialized compatibility contract.

### Elementwise Arithmetic, Logic, and Math

These operations cover scalar-style tensor computation: `vhlo.abs_v1`, `vhlo.add_v1`, `vhlo.and_v1`, `vhlo.atan2_v1`, `vhlo.cbrt_v1`, `vhlo.cbrt_v2`, `vhlo.ceil_v1`, `vhlo.clamp_v1`, `vhlo.compare_v1`, `vhlo.complex_v1`, `vhlo.convert_v1`, `vhlo.cosine_v1`, `vhlo.cosine_v2`, `vhlo.count_leading_zeros_v1`, `vhlo.divide_v1`, `vhlo.exponential_v1`, `vhlo.exponential_v2`, `vhlo.exponential_minus_one_v1`, `vhlo.exponential_minus_one_v2`, `vhlo.floor_v1`, `vhlo.imag_v1`, `vhlo.is_finite_v1`, `vhlo.log_v1`, `vhlo.log_v2`, `vhlo.log_plus_one_v1`, `vhlo.log_plus_one_v2`, `vhlo.logistic_v1`, `vhlo.logistic_v2`, `vhlo.maximum_v1`, `vhlo.minimum_v1`, `vhlo.multiply_v1`, `vhlo.negate_v1`, `vhlo.not_v1`, `vhlo.or_v1`, `vhlo.popcnt_v1`, `vhlo.power_v1`, `vhlo.real_v1`, `vhlo.remainder_v1`, `vhlo.round_nearest_afz_v1`, `vhlo.round_nearest_even_v1`, `vhlo.rsqrt_v1`, `vhlo.rsqrt_v2`, `vhlo.shift_left_v1`, `vhlo.shift_right_arithmetic_v1`, `vhlo.shift_right_logical_v1`, `vhlo.sign_v1`, `vhlo.sine_v1`, `vhlo.sine_v2`, `vhlo.sqrt_v1`, `vhlo.sqrt_v2`, `vhlo.subtract_v1`, `vhlo.tan_v1`, `vhlo.tan_v2`, `vhlo.tanh_v1`, `vhlo.tanh_v2`, and `vhlo.xor_v1`.

`vhlo.exp2_v1`, `vhlo.log2_v1` and `vhlo.fma_v1` each have
their own version history. The `v1` suffix is local to the
operation; it does not mean that every early consumer has
that operation.

The repeated versions are the compatibility signal. For example, a newer result-accuracy field can make a math operation need a `_v2` spelling even though the user-level operation still feels like the same StableHLO op.

### Tensor Shape, Movement, and Construction

These operations build constants, reshape tensors, move dimensions, or slice/update tensor contents: `vhlo.bitcast_convert_v1`, `vhlo.broadcast_v1`, `vhlo.broadcast_in_dim_v1`, `vhlo.concatenate_v1`, `vhlo.constant_v1`, `vhlo.dynamic_broadcast_in_dim_v1`, `vhlo.dynamic_iota_v1`, `vhlo.dynamic_pad_v1`, `vhlo.dynamic_reshape_v1`, `vhlo.dynamic_slice_v1`, `vhlo.dynamic_update_slice_v1`, `vhlo.get_dimension_size_v1`, `vhlo.get_tuple_element_v1`, `vhlo.iota_v1`, `vhlo.pad_v1`, `vhlo.real_dynamic_slice_v1`, `vhlo.reshape_v1`, `vhlo.reverse_v1`, `vhlo.set_dimension_size_v1`, `vhlo.slice_v1`, `vhlo.transpose_v1`, and `vhlo.tuple_v1`.

These are common in serialized model graphs because framework frontends often express shape manipulation explicitly.

### Reductions, Windows, Sorting, and Indexing

These operations describe reductions, windowed reductions, gather/scatter, and selection patterns: `vhlo.gather_v1`, `vhlo.gather_v2`, `vhlo.dynamic_gather_v1`, `vhlo.dynamic_gather_v2`, `vhlo.map_v1`, `vhlo.reduce_v1`, `vhlo.reduce_precision_v1`, `vhlo.reduce_window_v1`, `vhlo.scatter_v1`, `vhlo.scatter_v2`, `vhlo.select_v1`, `vhlo.select_and_scatter_v1`, `vhlo.sort_v1`, and `vhlo.torch_index_select_v1`.

Gather and scatter have multiple versions because their dimension-number attributes evolved. When lowering to an older target version, this is exactly the kind of operation that may need a rewrite or may fail if new fields cannot be represented safely.

### Linear Algebra, Convolution, FFT, Random, and Quantization

These operations represent larger numerical building blocks: `vhlo.batch_norm_grad_v1`, `vhlo.batch_norm_inference_v1`, `vhlo.batch_norm_training_v1`, `vhlo.cholesky_v1`, `vhlo.convolution_v1`, `vhlo.dot_v1`, `vhlo.dot_general_v1`, `vhlo.dot_general_v2`, `vhlo.dot_general_v3`, `vhlo.dynamic_conv_v1`, `vhlo.dynamic_conv_v2`, `vhlo.einsum_v1`, `vhlo.fft_v1`, `vhlo.rng_v1`, `vhlo.rng_bit_generator_v1`, `vhlo.triangular_solve_v1`, `vhlo.unary_einsum_v1`, `vhlo.uniform_dequantize_v1`, and `vhlo.uniform_quantize_v1`.

These are the operations most associated with machine learning computation. VHLO does not optimize them directly; it preserves their StableHLO meaning across serialization boundaries.

### Collectives, Communication, Tokens, and Async

These operations represent distributed execution, communication, or ordered side effects: `vhlo.after_all_v1`, `vhlo.all_gather_v1`, `vhlo.all_gather_v2`, `vhlo.all_reduce_v1`, `vhlo.all_reduce_v2`, `vhlo.all_to_all_v1`, `vhlo.all_to_all_v2`, `vhlo.async_done_v1`, `vhlo.async_start_v1`, `vhlo.collective_broadcast_v1`, `vhlo.collective_broadcast_v2`, `vhlo.collective_reduce_v1`, `vhlo.collective_permute_v1`, `vhlo.create_token_v1`, `vhlo.cross-replica-sum_v1`, `vhlo.infeed_v1`, `vhlo.outfeed_v1`, `vhlo.recv_v1`, `vhlo.recv_v2`, `vhlo.reduce_scatter_v1`, `vhlo.send_v1`, and `vhlo.send_v2`.

Communication operations are sensitive to attributes such as channel handles, replica groups, and mesh axes. VHLO conversion has special handling for these because a small attribute change can affect distributed semantics.

### Control Flow, Functions, Calls, and Extension Points

These operations describe program structure and extensibility: `vhlo.call_v1`, `vhlo.case_v1`, `vhlo.composite_v1`, `vhlo.composite_v2`, `vhlo.custom_call_v1`, `vhlo.custom_call_v2`, `vhlo.func_v1`, `vhlo.if_v1`, `vhlo.optimization_barrier_v1`, `vhlo.return_v1`, and `vhlo.while_v1`.

`vhlo.custom_call_v1` and `vhlo.custom_call_v2` are escape hatches for backend- or framework-defined behavior. `vhlo.composite_v1` and `vhlo.composite_v2` preserve higher-level named composites and their decomposition information. `vhlo.func_v1`, `vhlo.call_v1`, and `vhlo.return_v1` are VHLO mappings for MLIR function structure.

### Program and Device Identity

The remaining identity-style operations are `vhlo.partition_id_v1` and `vhlo.replica_id_v1`. They expose distributed execution identity values in the same compatibility-aware form as the rest of StableHLO.

## Transformations and conversions

VHLO is mostly used through three passes.

`stablehlo-legalize-to-vhlo` converts current StableHLO IR into the latest matching VHLO spellings. It maps StableHLO operations through `MapStablehloToVhlo.h`, converts StableHLO types and attributes into VHLO equivalents, and inserts defaults for attributes that must be explicit in serialized form. The pass also has an `allow-other-dialects` option for serialization situations that must carry non-StableHLO dialects with casts.

`vhlo-to-version` converts VHLO IR to a requested target version. It checks each operation, type, attribute, and relevant location against its version range. If a rewrite exists, it applies it. If a feature is too new and cannot be represented, the pass fails. Current manual patterns include conversions for `vhlo.scatter_v1` and `vhlo.scatter_v2`, `vhlo.all_reduce_v1` and `vhlo.all_reduce_v2`, and `vhlo.composite_v1` and `vhlo.composite_v2`. Generated patterns cover many simple version moves.

`vhlo-legalize-to-stablehlo` converts compatible VHLO back into current StableHLO. This is the consumer side of the pipeline. A compiler backend generally wants to optimize the current StableHLO dialect, not VHLO itself, so this pass removes the serialization layer after compatibility has been established.

The related `stablehlo-compatibility-expander` pass is not a VHLO-only pass, but it is important in practice. It can decompose newer StableHLO features into older StableHLO constructs before version targeting. For example, a newer operation may be represented in terms of older operations if the user is willing to trade away some high-level information for wider compatibility.

A common flow is:

```text
stablehlo module
  -> stablehlo-legalize-to-vhlo
  -> vhlo-to-version='target=1.0.0'
  -> serialize

deserialize
  -> vhlo-to-version
  -> vhlo-legalize-to-stablehlo
  -> backend compilation
```

## Special Conversion Cases

Most operations convert mechanically, but some pieces need special handling because their syntax or attribute structure differs from the generic StableHLO representation.

The StableHLO-to-VHLO path handles special attributes for collectives, convolution dimension numbers, dot dimension numbers and algorithms, gather dimension numbers, scatter dimension numbers, send and receive channel handles, custom-call API versions and called computations, composite metadata, function callees, dense array attributes, and default attributes.

The versioning pass also recursively checks nested attributes and types. A ranked tensor can fail because its element type is too new. A tensor attribute can fail because its type is too new. A result-accuracy attribute can fail because its mode is too new. This recursive checking is why compatibility needs versioned attributes and types, not only versioned operations.

## A program too new to do nothing

[echo-i2.mlir](../examples/ecosystem/echo-i2.mlir) returns
its argument untouched. Which operation could prevent a
downgrade?

```mlir
func.func @echo(%arg: tensor<4xi2>) -> tensor<4xi2> {
  return %arg : tensor<4xi2>
}
```

Try the first command expecting a diagnostic. Then try the next
target:

```bash
stablehlo-translate examples/ecosystem/echo-i2.mlir \
  --serialize --target=1.1.0 -o old.mlirbc
stablehlo-translate examples/ecosystem/echo-i2.mlir \
  --serialize --target=1.2.0 -o echo.mlirbc
```

The first error points to `vhlo.func_v1`. Inspect the signature
nested in its attributes. The function contains a tensor that
contains `!vhlo.i2_v1`. That [type's first supported
version](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/dialect/VhloTypes.td#L169)
is 1.2.0. The second serialization succeeds even though the
function still uses the very same `_v1` spelling.

For a real failure, reduce the example in that order: remove
the function body if possible, keep the troublesome types,
then simplify one type or attribute at a time. Widening to `i8`
can isolate the cause. It isn't an automatic fix: the public
interface has changed and, in a program that computes on the
values, two-bit overflow would need to be preserved explicitly.
Choose a newer target or an intentional, tested conversion.

## Sources and tests

- [Dialect definitions](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/dialect/VhloOps.td)
- [Why versioned definitions accumulate instead of changing in place](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/docs/vhlo.md)
- [Supported target interval in this snapshot](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/dialect/Version.h)
- [How defaults are recorded](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/transforms/StablehloLegalizeToVhlo.cpp)
- [Version checks and upgrade or downgrade rules](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/transforms/VhloToVersion.cpp)
- [Regression programs paired with serialized artifacts](https://github.com/openxla/stablehlo/tree/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/tests/vhlo)
