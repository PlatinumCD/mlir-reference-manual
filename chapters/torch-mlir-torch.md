# torch-mlir `torch` Dialect

Consider two lines of PyTorch:

```python
y = torch.add(x, bias, alpha=2)
x.add_(bias, alpha=2)
```

Both lines can compute the same numbers. They do **not** have
the same effect on a program. A second name referring to `x`
sees the old data after the first line and the updated data after
the second. Suppose a compiler translated both to a mathematical
sum and kept only the new result. The second line doesn't even
assign that result. Dead code elimination might delete the only
write that another part of the program was counting on.

This is one reason Torch-MLIR has a `torch` dialect before it
has loops. The compiler needs a place to preserve the PyTorch
operator overload, the distinction between mutation and new
values, and sometimes an incomplete picture of the shape or
element type. Proving when it can discard each of those details
is part of compiling the model.

## One line, three decisions

Here is the first line after the frontend has resolved the
overload and made value semantics explicit. The file
[scaled-bias.mlir](../examples/ecosystem/scaled-bias.mlir)
is a complete function. Use `torch-mlir-opt`, not a stock
`mlir-opt`, to read it.

```mlir
func.func @scaled_bias(%x: !torch.vtensor<[2,3],f32>,
                       %b: !torch.vtensor<[3],f32>)
    -> !torch.vtensor<[2,3],f32> {
  %alpha = torch.constant.int 2
  %r = torch.aten.add.Tensor %x, %b, %alpha :
      !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32>, !torch.int
      -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}
```

Read the last part of `torch.aten.add.Tensor` first. `Tensor`
selects an overload where the second operand is a tensor, not
a Python scalar. The **third** operand is a scalar. It multiplies
the second operand, not the first and not their sum. Finally,
the two input ranks differ. Align their trailing dimensions:
the vector has three columns but no row index, so every row
uses the same vector.

With `x = [[1, 2, 3], [4, 5, 6]]` and `bias = [10, 20, 30]`,
look at row 1, column 0. Its value is `4 + 2 * 10 = 24`.
A result of 14 means the scale was lost. A result of 28
suggests the scaling happened after the addition. Wrong results
that vary by row can implicate the broadcast instead.

## Watch the implicit work appear

```bash
torch-mlir-opt examples/ecosystem/scaled-bias.mlir \
  --torch-backend-to-linalg-on-tensors-backend-pipeline
```

The result has a [Linalg](linalg.md) region. Its scalar body
contains a floating-point multiply and an add. Its indexing maps
are equally significant: the input and output use `(i, j)`, while
the bias uses only `(j)`. There is no need to allocate two
identical copies of the bias. The shape rule has become an
addressing rule.

Now replace `add.Tensor` with `add_.Tensor` and change nothing
else. The verifier rejects operand 0: the value tensor isn't a
mutable Torch tensor. Changing only the spelling of the operation
cannot establish an in-place update. A valid transformation must
also preserve what every alias observes. Look for
`torch-reduce-op-variants` and `torch-maximize-value-semantics`
when investigating how a frontend handled that requirement.

## Shapes, element types and values

`!torch.tensor` models a general PyTorch tensor. It can represent aliasing, mutation, and other behavior that does not fit pure SSA value semantics. If a value has this type, you should not assume that it behaves like a plain MLIR `tensor`.

`!torch.vtensor` models a value-semantic Torch tensor. It carries the same kind of size and dtype information as `!torch.tensor`, but later updates through other names cannot change the value. The ordinary backend path needs a known rank and a convertible element type. Individual dimensions can remain dynamic.

Both tensor forms use Torch-style static information:

```text
!torch.tensor<*,unk>
!torch.vtensor<[?,3,224,224],f32>
!torch.vtensor<[2,?],si64>
```

The `*` means unknown rank and `unk` means unknown dtype. A list such as `[?,3,224,224]` means known rank with some dynamic and some static sizes.

The dialect also defines scalar and object-like types:

- `!torch.bool`, `!torch.int`, `!torch.float`, `!torch.number`, `!torch.str`, and `!torch.none` model Torch scalar and singleton values.
- `!torch.Device` and `!torch.Generator` model device and random-generator objects.
- `!torch.nn.Module` models a module instance.
- `!torch.list<T>`, `!torch.optional<T>`, `!torch.tuple<...>`, `!torch.dict`, and `!torch.union<...>` model Python/Torch container typing.
- `!torch.any` is the escape hatch when a value is not statically known more precisely.
- `!torch.qint8`, `!torch.qint16`, `!torch.quint8`, and `!torch.qint32` model quantized element types.
- `!torch.LinearParams` models packed quantized linear parameters.

There is also an important argument attribute, `torch.type_bound`. It can be attached to function arguments to record a more precise Torch type bound. The `torch-adjust-calling-conventions` pass incorporates those bounds into function signatures when it normalizes public function conventions.

## Operation reference

::: {.op-index dialect="torch"}
:::

This snapshot defines 859 operations. They fall into three broad groups.

First, there are 749 exact `torch.aten.*` names. Grouping by
the component immediately after `aten.` gives 574 families.
The count keeps `absolute` and `absolute_` separate: mutation
matters. It groups the overloads of `add` together without
claiming they share a signature.

Second, there are TorchScript and torch-mlir infrastructure operations. These cover module objects, class metadata, slots, globals, constants, control flow, container construction, value-semantics conversion, shape and dtype calculation, symbolic shapes, quantization helpers, and special frontend placeholders.

Third, there are a few namespace-specific helpers such as `torch.torchvision.*`, `torch.onnx.rotary_embedding`, and `torch.hop_flex_attention`.

### ATen Operation Families

The `torch.aten.*` operations are generated from PyTorch operator schemas. They are the largest part of the dialect. Exact overload names matter because PyTorch has multiple schemas for a concept such as add, reshape, mean, or index.

Examples include scalar and tensor arithmetic such as `torch.aten.add.Tensor`, `torch.aten.sub.Tensor`, `torch.aten.mul.Tensor`, `torch.aten.div.Tensor`, `torch.aten.pow.Tensor_Tensor`, and comparison operators such as `torch.aten.eq.Tensor`, `torch.aten.lt.Tensor`, `torch.aten.ge.Tensor`, and `torch.aten.ne.Tensor`.

Shape and view operations include families such as `torch.aten.view`, `torch.aten.reshape`, `torch.aten.flatten`, `torch.aten.squeeze`, `torch.aten.unsqueeze`, `torch.aten.transpose`, `torch.aten.permute`, `torch.aten.expand`, `torch.aten.repeat`, `torch.aten.slice.Tensor`, `torch.aten.select.int`, and `torch.aten.as_strided`.

Tensor construction and conversion operations include families such as `torch.aten.tensor`, `torch.aten.empty`, `torch.aten.zeros`, `torch.aten.ones`, `torch.aten.full`, `torch.aten.arange`, `torch.aten.eye`, `torch.aten.to.dtype`, `torch.aten.type_as`, and `torch.aten.detach`.

Indexing and data-movement operations include `torch.aten.index.Tensor`, `torch.aten.index_put`, `torch.aten.gather`, `torch.aten.scatter`, `torch.aten.scatter_add`, `torch.aten.masked_fill`, `torch.aten.where`, `torch.aten.cat`, `torch.aten.stack`, `torch.aten.split`, and `torch.aten.chunk`.

Reductions and statistics include `torch.aten.sum`, `torch.aten.mean`, `torch.aten.prod`, `torch.aten.max`, `torch.aten.min`, `torch.aten.argmax`, `torch.aten.argmin`, `torch.aten.var`, `torch.aten.std`, `torch.aten.any`, and `torch.aten.all`.

Neural-network and numerical families include convolution, pooling, normalization, dropout, softmax, log-softmax, losses, linear algebra, FFT, random-number operations, and quantized operators. Examples include `torch.aten.convolution`, `torch.aten.max_pool2d`, `torch.aten.avg_pool2d`, `torch.aten.batch_norm`, `torch.aten.layer_norm`, `torch.aten.softmax.int`, `torch.aten.log_softmax.int`, `torch.aten.mm`, `torch.aten.matmul`, `torch.aten.bmm`, `torch.aten.linalg_vector_norm`, and `torch.aten.scaled_dot_product_attention`.

Read the `aten` name as the PyTorch operation and the suffix as the overload. A conversion pass may support one overload but not another, so `torch.aten.add.Tensor` and `torch.aten.add.Scalar` are not interchangeable compiler facts.

### Module, Class, and Slot Operations

These operations preserve TorchScript object structure before it is flattened:

- `torch.nn_module`
- `torch.nn_module_terminator`
- `torch.class_type`
- `torch.class_type_terminator`
- `torch.method`
- `torch.attr`
- `torch.slot`

`torch.nn_module` and `torch.class_type` declare module or class structure. `torch.method` and `torch.attr` record methods and attributes. `torch.slot` represents a named storage slot on a class or module. These operations are important early in the pipeline because PyTorch models often carry parameters, buffers, and submodules through object fields rather than as plain SSA arguments.

### Global Slot Operations

Object graph lowering uses global slots:

- `torch.global_slot`
- `torch.global_slot.module_initializer`
- `torch.initialize.global_slots`
- `torch.global_slot.init`
- `torch.global_slot.get`
- `torch.global_slot.set`

These operations are the intermediate form used after object graph globalizing begins. They let the compiler represent parameters and attributes as named global storage before later passes inline them, erase module initializers, or convert state into function arguments and constants.

### Constants, Containers, and TorchScript Prim Ops

Constants are represented by:

- `torch.constant.none`
- `torch.constant.str`
- `torch.constant.device`
- `torch.constant.int`
- `torch.constant.float`
- `torch.constant.number`
- `torch.constant.bool`

Container and object construction uses:

- `torch.prim.ListConstruct`
- `torch.prim.ListUnpack`
- `torch.prim.TupleConstruct`
- `torch.prim.TupleIndex`
- `torch.prim.TupleUnpack`
- `torch.prim.DictConstruct`
- `torch.prim.CreateObject`
- `torch.prim.GetAttr`
- `torch.prim.SetAttr`
- `torch.prim.CallMethod`

Other generated or hand-written `prim` helpers include:

- `torch.prim.Enter`
- `torch.prim.Exit`
- `torch.prim.Load`
- `torch.prim.Store`
- `torch.prim.Print`
- `torch.prim.RaiseException`
- `torch.prim.Uninitialized`
- `torch.prim.NumToTensor.Scalar`
- `torch.prim.abs.Scalar`
- `torch.prim.device`
- `torch.prim.dtype`
- `torch.prim.layout`
- `torch.prim.max.int`
- `torch.prim.max.self_int`
- `torch.prim.min.int`
- `torch.prim.min.self_int`
- `torch.prim.tolist`
- `torch.prim.unchecked_cast`

These are TorchScript operations rather than ATen tensor kernels. They are common before torch-mlir has simplified Python-like program structure.

### Torch Control Flow

Torch control flow uses:

- `torch.prim.If`
- `torch.prim.If.yield`
- `torch.prim.Loop`
- `torch.prim.Loop.condition`

`torch.prim.If` is similar in spirit to `scf.if`, but it uses Torch boolean values and always carries TorchScript semantics. `torch.prim.Loop` combines loop-count and loop-condition behavior from TorchScript. The `convert-torch-to-scf` pass lowers these into standard MLIR structured control flow when the surrounding values are legal.

### Value Semantics, Copies, and Type Refinement

These operations mark boundaries between Torch's mutable tensor world and MLIR's value world:

- `torch.copy.to_tensor`
- `torch.copy.to_vtensor`
- `torch.overwrite.tensor.contents`
- `torch.tensor_static_info_cast`
- `torch.derefine`
- `torch.tensor.literal`
- `torch.vtensor.literal`
- `torch.operator`
- `torch.operator_terminator`

`torch.copy.to_vtensor` and `torch.copy.to_tensor` move between value-semantic and non-value tensor representations. `torch.overwrite.tensor.contents` represents a content update to a non-value tensor. `torch.tensor_static_info_cast` changes the static shape or dtype information attached to a tensor type without changing the runtime value. `torch.derefine` moves from a more precise type to a less precise supertype, which is sometimes needed to model TorchScript subtyping.

`torch.operator` is an opaque fallback for an unregistered Torch JIT operator. It preserves the call structure when torch-mlir cannot give the operator a normal first-class op yet.

### Shape, Dtype, Symbolic, and Primitive Helpers

Shape and dtype abstract-interpretation operations are:

- `torch.shape.calculate`
- `torch.shape.calculate.yield`
- `torch.shape.calculate.yield.shapes`
- `torch.dtype.calculate`
- `torch.dtype.calculate.yield`
- `torch.dtype.calculate.yield.dtypes`

Primitive tensor helpers are:

- `torch.prims.collapse`
- `torch.prims.convert_element_type`
- `torch.prims.iota`
- `torch.prims.prod`
- `torch.prims.split_dim`
- `torch.prims.sqrt`
- `torch.prims.squeeze`
- `torch.prims.sum`
- `torch.prims.var`
- `torch.prims.view_of`

Symbolic-shape operations are:

- `torch.symbolic_int`
- `torch.bind_symbolic_shape`

These operations appear when the compiler is representing shape or dtype reasoning directly in the IR. `torch.shape.calculate` and `torch.dtype.calculate` are not ordinary runtime computation in the same sense as ATen tensor kernels; they are reified calculations used to explain or simplify inferred metadata.

### Quantization, TorchVision, ONNX, and HOP Helpers

Quantization helpers include:

- `torch.linear_params.create`
- `torch.per_tensor_affine.create`
- `torch.quantized.linear`
- `torch.promote_dtypes`

A decomposed quantization flow can expose all three steps:
`torch.quantized_decomposed.choose_qparams.tensor`,
`torch.quantized_decomposed.quantize_per_tensor` and
`torch.quantized_decomposed.dequantize_per_tensor`. Before
replacing a call, check the granularity. One scale for a tensor
is not interchangeable with a scale for each channel, group
or token. The `torch.torchao.choose_qparams_affine`,
`torch.torchao.quantize_affine` and `torch.torchao.dequantize_affine`
family also makes the parameters visible. Look at the operands,
not just the verb in the name.

TorchVision custom operations include:

- `torch.torchvision.deform_conv2d`
- `torch.torchvision.nms`
- `torch.torchvision.roi_align`
- `torch.torchvision.roi_pool`

Other special frontend helpers include:

- `torch.runtime.assert`
- `torch.onnx.rotary_embedding`
- `torch.hop_flex_attention`
- `torch.valsem.aten.bernoulli.float`

`torch.runtime.assert` keeps a runtime check in the Torch dialect until it can be converted. `torch.onnx.rotary_embedding` represents an ONNX-sourced rotary embedding operation. `torch.hop_flex_attention` represents a higher-order PyTorch FlexAttention placeholder before the regular JIT registry path can cover it. `torch.valsem.aten.bernoulli.float` is a value-semantic random helper for Bernoulli.

## Transformations

Torch-owned transformation passes prepare the dialect for backend lowering.

`torch-prepare-for-globalize-object-graph` prepares object-graph IR so it can be globalized. It normalizes call-like patterns and invariants that the object graph globalizer expects.

`torch-globalize-object-graph` flattens the TorchScript object graph into global-like declarations and functions. This is where `torch.nn_module`, slots, methods, attributes, and reachable object paths start turning into a compiler-friendly representation.

`torch-adjust-calling-conventions` rewrites public function conventions. It incorporates `torch.type_bound`, removes Python-style `None` returns, and turns tuple returns into multiple MLIR results where appropriate.

`torch-inline-global-slots` inlines `torch.global_slot` uses where safe. This helps remove object storage indirection after object graph lowering has exposed parameters or attributes.

`torch-reduce-op-variants` reduces the number of ATen forms the backend has to understand. It rewrites in-place variants and scalar variants toward more canonical value-semantic tensor forms when possible.

`torch-maximize-value-semantics` is one of the key Torch passes. It tries to move tensor operations from `!torch.tensor` into `!torch.vtensor`, roughly like converting mutable tensor state into SSA value flow.

`torch-refine-public-return` refines public function return types using intraprocedural shape and dtype information.

`torch-decompose-complex-ops` lowers complex Torch operations into simpler Torch operations when the decomposition is legal for the selected backend. For example, a high-level operator may become smaller arithmetic, reduction, or indexing pieces.

`torch-recompose-complex-ops` does the opposite in selected cases. It recognizes lower-level patterns produced by frontend decomposition and rebuilds a higher-level Torch operation when that is more useful for lowering.

`torch-fuse-quantized-ops` fuses quantize/dequantize style patterns into quantized Torch operations.

`torch-match-quantized-custom-ops` maps recognized quantization custom-op namespaces to known ATen quantized forms.

`torch-scalarize-shapes` rewrites shape calculations into scalar form so static shape information can propagate more effectively.

`torch-reify-shape-calculations` inserts explicit `torch.shape.calculate` operations for shape abstract interpretation, and `torch-simplify-shape-calculations` simplifies those calculations.

`torch-reify-dtype-calculations` inserts explicit `torch.dtype.calculate` operations for dtype abstract interpretation, and `torch-simplify-dtype-calculations` simplifies those calculations.

`torch-drop-abstract-interp-calculations` removes reified shape and dtype calculations after their information is no longer needed.

`torch-erase-module-initializer` removes `torch.global_slot.module_initializer` operations when the module initializer has become unnecessary or illegal for the target stage.

`torch-restructure-non-constant-axes` rewrites some reduction-style operations around non-constant axes so later conversion patterns that require constant axes can fire.

`torch-lower-to-backend-contract` runs the main simplification pipeline that tries to produce the Torch backend contract. It uses decomposition, shape/dtype refinement, value-semantics maximization, and operation-variant reduction to make the IR easier for backend conversions to consume.

`torch-verify-backend-contract-no-decompositions` checks that the IR satisfies the backend contract under a mode that does not assume further decompositions will happen.

## Conversions

The `torch` dialect has several direct conversion paths.

`convert-torch-to-arith` lowers Torch scalar arithmetic, boolean logic, constants, tensor literals, and `torch.runtime.assert`-style checks into `arith` and related standard operations when the values are no longer Torch-specific.

`convert-torch-to-scf` lowers `torch.prim.If`, `torch.prim.If.yield`, `torch.prim.Loop`, and `torch.prim.Loop.condition` into `scf` control-flow operations.

`convert-torch-to-linalg` lowers supported Torch tensor operations to `linalg`, `tensor`, `arith`, `math`, and related dialects. It covers categories such as tensor-scalar interop, linear algebra, pooling, random operations, reductions, data movement, indirect data movement, and tensor constructors. It may insert checks such as `cf.assert` for shape mismatches because PyTorch often defines safe runtime behavior where lower-level Linalg would otherwise have undefined behavior.

`convert-torch-to-tensor` lowers selected Torch operations to the upstream `tensor` dialect, including operations such as `torch.aten.item`, `torch.aten.tensor`, and shape-as-tensor forms.

`convert-torch-to-tmtensor` lowers selected Torch operations to torch-mlir's `tm_tensor` dialect. This is used for structured operations such as scan, scatter, sort, top-k, and attention when a plain Linalg form would lose too much meaning.

`convert-torch-to-tosa` lowers supported Torch operations to TOSA. This path is useful for backends that consume the TOSA tensor operator set.

`convert-torch-to-stablehlo` lowers supported Torch operations to StableHLO. It has options for static-shape behavior, index-width behavior, and non-finite constants. This path is important when torch-mlir is used as a PyTorch frontend for StableHLO-based compiler stacks.

`convert-torch-conversion-to-mlprogram` is technically for the `torch_c` helper dialect rather than the main `torch` dialect, but it belongs to the same conversion layer. It converts torch-mlir's conversion support constructs into `ml_program` globals and related IR.

## Three ways to carry the same computation

Run these independently on the **original** value-semantic file:

```bash
torch-mlir-opt examples/ecosystem/scaled-bias.mlir \
  --torch-backend-to-stablehlo-backend-pipeline
torch-mlir-opt examples/ecosystem/scaled-bias.mlir \
  --torch-backend-to-tosa-backend-pipeline
```

In [StableHLO](stablehlo-stablehlo.md), find the conversion of
the integer 2 to floating point, the scaling of the length-three
vector, and `broadcast_in_dim` with `dims = [1]`. In
[TOSA](tosa.md), find the reshape of the vector to `1x3`.
The singleton first dimension lets the elementwise add broadcast
over rows. Compare these with Linalg's missing row index.
Looking for the same operation name in the three dumps would
miss the connection.

Here is one way to check all three results with an
[IREE](iree-flow.md) build that includes the relevant input
dialects and VMVX. Run the commands from the manual's root:

```bash
set -eo pipefail
for target in linalg-on-tensors stablehlo tosa; do
  torch-mlir-opt examples/ecosystem/scaled-bias.mlir \
    --torch-backend-to-"$target"-backend-pipeline \
    --mlir-print-op-generic |
    iree-compile - --iree-hal-target-backends=vmvx -o "$target.vmfb"
  iree-run-module --module="$target.vmfb" --device=local-task \
    --function=scaled_bias --input='2x3xf32=1 2 3 4 5 6' \
    --input='3xf32=10 20 30'
done
```

All three should give `[21 42 63][24 45 66]`. The generic
printer is deliberate. In the builds used here the TOSA producer
printed `tosa.const_shape values(...)`, while the consumer expected
a colon. Generic assembly bypassed that custom parser. It cannot
repair a missing operation, an incompatible schema, or changed
semantics. For a production pipeline align compiler revisions
and test the results, not just whether the file parses.

To see why a single conversion pass can leave Torch types
behind, continue to [TorchConversion](torch-mlir-torch_c.md).

## Sources and tests

- [Dialect definitions](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/include/torch-mlir/Dialect/Torch/IR/TorchOps.td)
- [ATen addition schemas, including the in-place variant](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/include/torch-mlir/Dialect/Torch/IR/GeneratedTorchOps.td#L3790)
- [Conditions for replacing mutable tensors](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/lib/Dialect/Torch/Transforms/MaximizeValueSemantics.cpp)
- [How the lowering applies alpha](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/lib/Conversion/TorchToLinalg/Uncategorized.cpp#L1165)
- [Elementwise conversion tests](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/test/Conversion/TorchToLinalg/elementwise.mlir)
