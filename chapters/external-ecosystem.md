# The External MLIR Ecosystem

You receive a file called `model.mlir`. Its first function looks
familiar, but `mlir-opt` stops at `stablehlo.broadcast_in_dim`.
A colleague says the file compiles on their machine. Do you have
a broken model, the wrong compiler, or simply the wrong tool?

MLIR is a common way to represent programs, not a promise that
every program named `*.mlir` can be read by every MLIR executable.
A project can register its own operations, types, verifiers,
passes and translations. An application may include several
projects' dialects, or a carefully chosen subset. The first
diagnostic often tells you which boundary you have reached.

## One program, three questions

[Channel bias](../examples/ecosystem/channel-bias.mlir) adds
`[10, 20, 30]` to **each row** of a two-by-three tensor. Work
out the second row first: `[4, 5, 6]` becomes `[14, 25, 36]`.
Use that fact as a check while the representation changes.

```mlir
func.func @bias(%x: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<2x3xf32> {
  %rows = stablehlo.broadcast_in_dim %b, dims = [1] :
      (tensor<3xf32>) -> tensor<2x3xf32>
  %sum = stablehlo.add %x, %rows : tensor<2x3xf32>
  return %sum : tensor<2x3xf32>
}
```

**What does the model promise?** The bias has one axis. The
`[1]` maps that axis to dimension 1 of the output, the column.
At coordinate `(r, c)` the result is `x[r, c] + b[c]`. This
is why the third element of *both* rows gets 30. The column
mapping is part of the computation. Whether the backend makes
an expanded copy of the bias is not.

**How could a compiler implement it?** With the StableHLO
project's tools:

```bash
stablehlo-opt examples/ecosystem/channel-bias.mlir --stablehlo-legalize-to-linalg
```

Find the map `(d0, d1) -> (d1)` in the first `linalg.generic`.
The input index ignores the row. In this conversion a second
`linalg.generic` performs the addition. This is a convenient
representation for subsequent fusion. The presence of two
operations in a tensor program is not a count of final kernels
or allocations.

**What actually runs?** Start again from the original file,
this time using an IREE build with StableHLO input and the VMVX
backend. VMVX lets us try the calculation with a matching local
runtime, without a GPU. The IREE compiler runs its own pipeline;
the output of the previous command is not an extra input.

```bash
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-hal-target-backends=vmvx -o bias.vmfb
iree-run-module --module=bias.vmfb --device=local-task --function=bias \
  --input='2x3xf32=1 2 3 4 5 6' --input='3xf32=10 20 30'
```

The result from the run used for this book is:

```text
result[0]: hal.buffer_view
2x3xf32=[11 22 33][14 25 36]
```

The [Flow](iree-flow.md) chapter stops that compilation early
to count dispatches. [Stream](iree-stream.md) accounts for the
bytes and the completion dependencies. [HAL](iree-hal.md)
explains why the result comes back in a buffer view. The
arithmetic question has stayed the same.

## Start with the tool that owns the spelling

| In the file | First place to look | The decision to recover |
|---|---|---|
| `onnx.Add`, `krnl.iterate` | ONNX-MLIR's `onnx-mlir-opt`, [model import](onnx-mlir-onnx.md) | Which source operator, shapes and loop schedule? |
| `torch.aten.add.Tensor` | `torch-mlir-opt`, [Torch](torch-mlir-torch.md) | Which overload, dtype, scalar parameters and aliasing rules? |
| `stablehlo.add`, `chlo.broadcast_add` | `stablehlo-opt`, [StableHLO](stablehlo-stablehlo.md) | Is broadcasting implicit, explicit, or already eliminated? |
| `flow.dispatch`, `stream.cmd.execute` | `iree-opt` or `iree-compile`, [Flow](iree-flow.md) | Where is the host/device boundary? |
| `hw.module`, `seq.compreg` | `circt-opt`, [CIRCT](circt-ecosystem.qmd) | What circuit is present and when can a signal change? |
| `ndarray.*`, `region.*` | `imex-opt`, [Intel IMEX](imex-ndarray.md) | Which array or execution-environment semantics are still needed? |
| `sdfg.state`, `sdfg.tasklet` | `sdfg-opt`, [MLIR-DaCe](mlir-dace-sdfg.md) | Which state moves which data, and what computation consumes it? |

These are **alternative starting points**, not a seven-stage
pipeline. A hardware module is not a slower or faster version
of a software function. The same SSA syntax can describe a wire
in one project and a tensor value in another.

## Same dialect, different registrations

Compiler projects can also add operations to an **existing**
dialect. In [full-groups.mlir](../examples/ecosystem/full-groups.mlir)
the payload doubles 96 floating-point values. The
[transform sequence](transform.md) asks whether the input can be
divided into groups of 32 with no remainder. Its key lines are:

```mlir
%input = transform.get_operand %add[0]
    : (!transform.any_op) -> !transform.any_value
transform.iree.match.dim_is_multiple_of %input[0], 32 : !transform.any_value
```

The two zeros do different jobs. The first selects **operand
zero** of the addition. The second selects **dimension zero**
of that operand. The matcher checks the length of the tensor,
not whether its first element is divisible by 32.

```bash
iree-opt examples/ecosystem/full-groups.mlir --transform-interpreter
```

With 96 elements the match succeeds and the interpreter prints the
addition under `full groups`. It has not tiled the operation.
Change all three `96xf32` spellings to `97xf32` in a scratch
copy and the match fails. Three full groups would leave one
element. A compiler could choose a masked tail or a different
schedule; this sequence has no fallback.

Now give the **original** file to upstream `mlir-opt`. Even
though it recognizes `transform.get_operand`, this build reports
an unknown operation at the next line. The [matcher](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Preprocessing/TransformExtensions/PreprocessingExtensionsOps.td#L121)
is supplied by IREE. A dialect name in `--show-dialects` is
therefore not a list of all the extensions registered by a tool.

The lookup here contains only IREE's additions to `transform`.
It includes the `transform.util.*` operations as well as
`transform.iree.*` and `transform.apply_patterns.iree.*`.
The [LLVM lookup](transform.md#operation-index) is separate.

::: {.op-index dialect="iree.transform"}
:::

## Diagnose the boundary before changing the file

- **Unknown dialect or operation.** Check the executable, its
  build options, and its registry with `--show-dialects` where
  available. The quoted generic form may round-trip with
  unregistered dialects allowed, but this skips the very semantic
  checks you may need. It doesn't teach a pass to lower the op.
- **Known operation, rejected input.** Check the types, attributes,
  version and region terminators at that instruction. Compare a
  nearby positive and negative test from the same source revision.
- **Failed to legalize.** The parser got past the operation.
  Determine whether a supported subset, a decomposition, a
  [type conversion](terminology/type-conversion.md) or a target
  feature is missing.
- **Compilation succeeds, answer differs.** Return to the smallest
  example with a known answer. Compare results before and after
  one boundary at a time. For our example, use different row and
  column counts, and three different bias values. A square matrix
  and a constant bias can hide an axis error.

The [source guide](terminology/source-map.md) lists the exact source
snapshots used in the operation references. An inventory describes
definitions at that revision, not a guarantee that every plugin,
experimental operation, or test-only pass is enabled in a binary.
The short paths in commands assume you are at the manual's root.
A linked input can also be used on its own by adjusting the path.
