# torch-mlir `torch_c` Dialect

Suppose a compiler pass replaces every PyTorch addition in a
function with [Linalg](linalg.md). The math is ready. The caller,
however, still passes a Torch tensor, and Linalg wants a builtin
tensor. Should this one rewrite also convert the caller, its
callers, and every branch through which the tensor might travel?

[Torch-MLIR](torch-mlir-torch.md) splits that job across passes.
The `torch_c` dialect, called TorchConversion in the implementation,
records the places where the two sides still disagree. Most of
these operations are **materializations**: an explicit way to
supply a value of the type the next operation expects. Seeing
one doesn't mean a tensor was copied, moved to a GPU, or rounded
to a different precision.

## Stop the pipeline at three points

Run the first conversion on
[scaled-bias.mlir](../examples/ecosystem/scaled-bias.mlir).

```bash
f=examples/ecosystem/scaled-bias.mlir
torch-mlir-opt "$f" --convert-torch-to-linalg
```

Start at the arguments and follow them into `linalg.generic`.
Two `torch_c.to_builtin_tensor` operations change the vocabulary
from `!torch.vtensor` to `tensor`. At the end of the body,
`torch_c.from_builtin_tensor` makes the sum acceptable to the
original return statement. A caller still sees the original
function signature. This is a legal **intermediate** program.

Next change the public type:

```bash
torch-mlir-opt "$f" \
  --pass-pipeline='builtin.module(func.func(convert-torch-to-linalg),torch-func-backend-type-conversion)'
```

The signature now uses builtin tensors. In this example the
number of adapters can actually **increase**: one materialization
rebuilds the old argument type for existing users, and the one we
saw earlier immediately converts it back. A pair is an invitation
to check whether both sides now agree. It is not evidence of two
runtime copies.

Finally convert the scalar part as well and finalize the types:

```bash
torch-mlir-opt "$f" \
  --pass-pipeline='builtin.module(func.func(convert-torch-to-linalg,convert-torch-to-arith),torch-func-backend-type-conversion,func.func(torch-finalizing-backend-type-conversion,canonicalize,cse))'
```

The adapters disappear. The `func.func(...)` nesting matters:
the module pass changes calls and signatures together, while the
finalizer visits individual function bodies. This is a deliberately
small pipeline for one function, not the full Torch backend.

Omit `convert-torch-to-arith` from that last command. On the
tested build, finalization rejects `torch.constant.int`. The
floating-point multiplication already has a builtin constant, but
the earlier partial conversion left a Torch constant in the body.
Look at the **first illegal operation** in a diagnostic like this.
Adding more tensor conversions will not lower a scalar.

## Where conversion stops

```mlir
func.func @wrap(%x: !torch.vtensor<[3,?],si8>)
    -> !torch.vtensor<[3,?],si8> {
  %v = torch_c.to_builtin_tensor %x :
      !torch.vtensor<[3,?],si8> -> tensor<3x?xi8>
  %r = torch_c.from_builtin_tensor %v :
      tensor<3x?xi8> -> !torch.vtensor<[3,?],si8>
  return %r : !torch.vtensor<[3,?],si8>
}
```

In the wrapper, `si8` becomes `i8` without changing the eight
bits. Subsequent arithmetic still needs the right signed or
unsigned interpretation. Change both builtin annotations to
`tensor<3x?xi16>`. The verifier rejects the first adapter:
widening the elements would require a real computation. A type
converter can't choose whether to extend a sign bit or fill
with zeros on your behalf.

## Operation reference

::: {.op-index dialect="torch_c"}
:::

## Tensor adapters

`torch_c.to_builtin_tensor` converts a value-semantic Torch tensor, `!torch.vtensor`, into a builtin MLIR `tensor`. It only accepts `!torch.vtensor`, not the non-value-semantic Torch tensor type. Physical storage may still be shared as long as no observable mutation breaks the value semantics.

`torch_c.from_builtin_tensor` does the opposite conversion. It wraps a builtin `tensor` back into a `!torch.vtensor` when a conversion pattern still needs to return a Torch-typed value.

Both operations verify that the operand and result agree on rank, shape, and element type. For integer tensors, the verifier compares integer bit width but does not require signedness to match exactly. This is deliberate because different backends have different expectations about signed, unsigned, and signless integer tensors.

These operations also fold constants. A `torch.vtensor.literal` can fold through `to_builtin_tensor` into an `arith.constant`, and an `arith.constant` tensor can fold through `from_builtin_tensor` into a Torch value tensor literal when the types line up.

## Scalar and generator adapters

`torch_c.to_i1` converts `!torch.bool` to `i1`, and `torch_c.from_i1` converts `i1` back to `!torch.bool`.

`torch_c.to_i64` converts `!torch.int` to signless `i64`, and `torch_c.from_i64` converts `i64` back to `!torch.int`.

`torch_c.to_f64` converts `!torch.float` to `f64`, and `torch_c.from_f64` converts `f64` back to `!torch.float`.

`torch_c.generator_to_i64` converts a Torch generator handle to an `i64`, and `torch_c.i64_to_generator` reconstructs a `!torch.Generator` from that integer representation. This is a backend-boundary representation choice, not a general semantic claim that every PyTorch generator is just an integer.

The bool, int, and float conversions implement folders for constant values. In simple cases, canonicalization can remove a round trip such as `from_i64` followed by `to_i64`, or fold a Torch constant through the conversion into a builtin MLIR constant.

## Seed state

`torch_c.get_next_seed` returns an `i64` seed and has side effects. It is used by random lowering paths when torch-mlir needs an explicit seed value for backend IR.

The operation itself is intentionally abstract. It says "advance and return the next seed" without committing the `torch_c` dialect to a specific storage mechanism. A later conversion pass, `convert-torch-conversion-to-mlprogram`, lowers it to `ml_program` state. That pass creates or reuses a mutable private global named `global_seed`, loads it, applies a linear congruential update, stores the updated scalar back into the global, and replaces `torch_c.get_next_seed` with the new `i64` value.

This is a good example of why bridge dialects exist. A random op lowered to Linalg may still need a stateful seed operation. The `torch_c` dialect can carry that seed operation until a backend-specific state representation is chosen.

## Backend Type Conversion

The core helper is `setupBackendTypeConversion`. It configures an MLIR `TypeConverter` and `ConversionTarget` for the ordinary backend type boundary.

The default conversion maps:

```text
!torch.vtensor<[...],dtype> -> tensor<...xdtype>
!torch.bool                 -> i1
!torch.int                  -> i64
!torch.float                -> f64
!torch.Generator            -> i64
```

For value tensors, the default path converts integer element types to signless builtin integers. The StableHLO-specific setup is slightly different: it preserves unsigned integer element types but converts signed integer element types to signless. That distinction reflects backend expectations rather than a difference in PyTorch semantics.

The type converter also registers materializations. If a converted function body still has a producer of `!torch.vtensor` where the new type should be a builtin tensor, the converter can insert `torch_c.to_builtin_tensor`. If a remaining Torch operation needs a `!torch.vtensor` but the surrounding value has already become a builtin `tensor`, it can insert `torch_c.from_builtin_tensor`. The same idea applies to bool, int, float, and generator conversions.

## Transformations and Passes

The main TorchConversion passes are:

```text
torch-func-backend-type-conversion
torch-func-backend-type-conversion-for-stablehlo
torch-finalizing-backend-type-conversion
torch-finalizing-backend-type-conversion-for-stablehlo
torch-verify-linalg-on-tensors-backend-contract
torch-verify-tosa-backend-contract
torch-verify-stablehlo-backend-contract
torch-unpack-quant-tensor
torch-convert-custom-quant-op
```

The StableHLO and TOSA passes are conditionally compiled when those integrations are enabled.

`torch-func-backend-type-conversion` is a module pass. It converts function signatures, calls, returns, and control-flow block arguments to backend types. It uses standard MLIR dialect conversion patterns for functions, calls, branch-like operations, and returns. When an operation body is not converted yet, the pass inserts `torch_c` materializations at the boundary.

For example, a function returning `!torch.vtensor<[],f32>` can become a function returning `tensor<f32>`. If an unknown operation inside the body still produces `!torch.vtensor<[],f32>`, the conversion inserts `torch_c.to_builtin_tensor` before the return.

`torch-func-backend-type-conversion-for-stablehlo` is the same idea with StableHLO-specific integer signedness rules.

`torch-finalizing-backend-type-conversion` runs after the program has been fully converted to backend types. At that point, all `torch_c` materialization operations should be identities. The pass marks the materialization ops illegal and replaces each one with its converted operand. It finalizes:

```text
torch_c.to_builtin_tensor
torch_c.from_builtin_tensor
torch_c.to_i1
torch_c.from_i1
torch_c.to_i64
torch_c.from_i64
torch_c.to_f64
torch_c.from_f64
torch_c.i64_to_generator
torch_c.generator_to_i64
```

It also strips function dialect attributes whose names start with `torch.` because those attributes are no longer used after conversion out of Torch. The non-StableHLO finalizer additionally runs a small cleanup pattern that removes `arith.extf` followed by a matching `arith.truncf`.

`torch-finalizing-backend-type-conversion-for-stablehlo` performs the corresponding finalization for the StableHLO type conversion setup.

## Backend Contract Verification

The verification passes check that a module has reached the intended backend contract.

`torch-verify-linalg-on-tensors-backend-contract` accepts structural operations such as modules, functions, and returns when their types are legal. It accepts scalar elementwise work in dialects such as `arith`, `math`, `func`, and `complex`, and tensor computation in dialects such as `linalg`, `tensor`, `sparse_tensor`, `affine`, `cf`, `scf`, `ml_program`, and TMTensor. It also allows `torch_c.get_next_seed` when its types are legal, because seed state can be lowered later.

`torch-verify-tosa-backend-contract` checks the TOSA backend shape of the program. It primarily allows TOSA plus a small amount of tensor and arithmetic support with legal tensor element types.

`torch-verify-stablehlo-backend-contract` checks the StableHLO backend shape of the program. It accepts StableHLO, CHLO, tensor, arithmetic, math, and shape dialect operations when types satisfy the backend's element type rules.

These verifier passes are not lowering passes. They are contract checks. Their job is to catch a pipeline that claims to have produced backend IR but still contains illegal Torch-style types or unsupported operations.

## Quantization Helper Passes

`torch-unpack-quant-tensor` is a specialized rewrite for the custom operator named `quant.matmul_rhs_group_quant`. It looks for packed integer weight literals used as the RHS operand, computes the pack ratio from the storage bit width and unpacked bit width, expands the last tensor dimension, and replaces the literal with an unpacked `torch.vtensor.literal`.

`torch-convert-custom-quant-op` is another specialized pass for the same custom operator. It converts the operator into backend IR using tensor and linalg operations. The conversion expands the LHS and RHS shapes, creates a dequantized RHS with `linalg.generic`, then emits another `linalg.generic` for the grouped matmul. It uses backend type conversion so Torch tensor values become builtin tensors at the boundary.

The source comments describe these as one-off conversions that should not be treated as default lowering flow until they are more mature. For readers, they are still useful examples of how `torch_c` helps a conversion pattern move from Torch operator space to backend tensor space.

## Conversion to MLProgram

The pass `convert-torch-conversion-to-mlprogram` handles recognized TorchConversion operations that need `ml_program` support. Here it handles `torch_c.get_next_seed`.

The pass makes `torch_c.get_next_seed` illegal, adds a conversion pattern, and applies it inside functions. The replacement uses:

```text
ml_program.global
ml_program.global_load
tensor.extract
arith.muli
arith.addi
tensor.insert
ml_program.global_store
```

The resulting program has explicit mutable seed state in MLProgram form. That is much closer to what a backend can lower or interpret than an abstract `torch_c.get_next_seed` operation.

## The operation that cannot cancel

[Two seed requests](../examples/ecosystem/two-draws.mlir) have
exactly the same name, inputs and result types.

```mlir
func.func @two_draws() -> (i64, i64) {
  %x = torch_c.get_next_seed : () -> i64
  %y = torch_c.get_next_seed : () -> i64
  return %x, %y : i64, i64
}
```

Predict whether common subexpression elimination can reuse `%x`
for `%y`. Then expose the state that settles the question:

```bash
torch-mlir-opt examples/ecosystem/two-draws.mlir \
  --cse --convert-torch-conversion-to-mlprogram -o draws.mlir
iree-compile draws.mlir --iree-hal-target-backends=vmvx -o draws.vmfb
iree-run-module --module=draws.vmfb --device=local-task \
  --function=two_draws
```

In the generated [MLProgram](ml_program.md), find a mutable
global initialized to zero. Each draw loads it, computes
`old * 6364136223846793005 + 1442695040888963407` in 64-bit
integer arithmetic, and stores the updated state. On the first
call in a fresh module instance, the two results are
`1442695040888963407` and `1876011003808476466`. The second
load sees the first store.

Identical syntax wasn't enough to make the draws interchangeable.
By contrast, an adapter and its inverse can disappear once the
types and users agree. When inspecting leftover `torch_c`
operations, ask whether the operation **describes a value in
another type** or **changes what the next operation will see**.
Only the first issue is solved by type finalization alone.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/include/torch-mlir/Dialect/TorchConversion/IR/TorchConversionOps.td)
- [Shape and element type verification](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/lib/Dialect/TorchConversion/IR/TorchConversionOps.cpp)
- [Type converters and materializations](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/lib/Dialect/TorchConversion/Transforms/BackendTypeConversion.cpp)
- [Function and call conversion tests](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/test/Dialect/TorchConversion/func-backend-type-conversion.mlir)
- [What finalization can erase](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/test/Dialect/TorchConversion/finalizing-backend-type-conversion.mlir)
- [State update for seed generation](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/lib/Conversion/TorchConversionToMLProgram/TorchConversionToMLProgram.cpp)
