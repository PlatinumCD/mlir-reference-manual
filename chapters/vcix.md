# `vcix` Dialect

A processor designer gives you a custom vector instruction. It
takes a vector, a small immediate and an opcode. The instruction
works on your board, but its arithmetic is not a standard RISC-V
operation. How do you preserve that request through compilation
without pretending it is an ordinary add or multiply?

The SiFive Vector Coprocessor Interface (VCIX) connects a RISC-V
processor to custom hardware. MLIR's `vcix` dialect describes two
forms of request to that interface. It tells the compiler how to
package values for the corresponding LLVM intrinsics. **The
meaning of an opcode comes from the particular coprocessor.**
There is no portable numerical answer for “what does opcode 3
return?” in the dialect definition.

This is an instructive limit of a reference manual. From the IR we
can determine operand order, types and which intrinsic is emitted.
To check a numerical result we also need the custom device's
specification or a reference model. A verifier cannot infer that
specification from the type of a vector.

## The complete operation set

::: {.op-index dialect="vcix"}
:::

At the [revision used here](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/VCIXOps.td)
there are two operations. Both produce a vector and take a vector
input called `vs2` in the definitions. Both carry an integer
`opcode` attribute and can take an explicit vector length.

| Operation | Other input | When to use it |
|---|---|---|
| `vcix.v.iv` | `imm` attribute | The requested instruction encodes a small immediate |
| `vcix.v.sv` | SSA operand | The other value comes from an integer register, a floating-point register or a vector |

The immediate is part of the instruction description, not a
runtime parameter. The encoding described for `v.iv` has a signed
five-bit field. An attribute stored as `i64` doesn't turn that into
a 64-bit immediate field. A dynamic operand doesn't become an
immediate merely because you expect it to be small. The selected
instruction and its constraints must permit the chosen form.

## Read two calls without guessing the arithmetic

[The example](../examples/coprocessor.mlir) uses the generic
operation spelling in two `llvm.func` definitions. The first
uses a fixed vector and a constant immediate. The second uses a
scalable vector, a scalar floating-point argument and an explicit
length.

```text
llvm.func @configure(%v: vector<4xf32>) -> vector<4xf32> {
  %r = "vcix.v.iv"(%v) <{opcode = 3 : i64, imm = 5 : i64}>
      : (vector<4xf32>) -> vector<4xf32>
  llvm.return %r : vector<4xf32>
}

llvm.func @apply(%v: vector<[4]xf32>, %x: f32, %vl: i64)
    -> vector<[4]xf32> {
  %r = "vcix.v.sv"(%v, %x, %vl) <{opcode = 1 : i64}>
      : (vector<[4]xf32>, f32, i64) -> vector<[4]xf32>
  llvm.return %r : vector<[4]xf32>
}
```

Use the LLVM IR translator, which registers this dialect through
its translation interface:

```bash
mlir-translate --mlir-to-llvmir examples/coprocessor.mlir
```

In the first function, find a call whose name starts with
`llvm.riscv.sf.vc.v.iv.se`. Ignore the type suffix for a moment
and reconstruct the arguments:

| Position | Emitted value | Source |
|---:|---|---|
| 1 | `i64 3` | Opcode attribute |
| 2 | `<4 x float>` value | Input vector |
| 3 | `i64 5` | Immediate attribute |
| 4 | `i64 4` | Length derived from the fixed vector |

The three constants have different jobs. Changing the immediate
to 2 should affect the third argument, not the opcode or the
number of elements. The length is four **elements**, not sixteen
bytes. These are simple facts you can check even without the
coprocessor.

In the second function the vector becomes `<vscale x 4 x float>`.
Its base size is not a claim that exactly four lanes participate.
The call takes the supplied `%vl` as its final argument. This is
a useful contrast with [Arm SVE predicates](arm_sve.md): here
the instruction request contains a length, not one Boolean
operand per lane. Check the hardware contract for behavior
outside the requested length.

### One MLIR spelling, three register forms

The type of the second data input to `vcix.v.sv` determines
the intrinsic family. Follow the builder in the operation
definition rather than inferring the form from the name alone.

| Input type category | LLVM name fragment | What to check |
|---|---|---|
| Floating scalar, as in `@apply` | `.v.fv.se` | One floating-point argument, not a splatted vector |
| Integer scalar | `.v.xv.se` | Register-width integer argument |
| Vector | `.v.vv.se` | A second vector with the intended element type and shape |

In a scratch copy of `@apply`, change `%x: f32` to `%x: i64`
and change the corresponding entry in the operation's operand
type list. Translate again. The name now contains `.v.xv.se`.
That change checks register selection. It says nothing about
whether the device implements the same operation for both forms.

## Where the conversion happens

There is no separate general-purpose VCIX optimization pipeline
in this revision. The [translation implementation](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVMIR/Dialect/VCIX/VCIXToLLVMIRTranslation.cpp)
registers an LLVM translation interface. The operation builders
construct intrinsic calls during export. The helper chooses the
integer width from the opcode attribute's type and adapts the
length to it. Use the conventions for the intended target; a
64-bit development machine doesn't decide the width for a
32-bit device. The [RV32](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Target/LLVMIR/vcix-rv32.mlir)
and [RV64](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Target/LLVMIR/vcix-rv64.mlir)
translation tests make useful comparisons.

This also explains a tooling puzzle. In the build used for this
book, `mlir-opt --show-dialects` doesn't list `vcix`, but the
translation command above succeeds. The list describes that
**executable's registry**, not all dialects defined in the source
tree. Passing `--allow-unregistered-dialect` to another tool may
let it carry the quoted generic operations through a round trip;
it doesn't install their verifier or translation interface.

## Design a test for a custom instruction

Start with an LLVM export test for the opcode, immediate or
register form, vector shape and length. Add a second test against
the device model with unequal lane values, a short active length
and representative boundary cases for the custom operation.
Verify any side effects separately. Do not replace, reorder or
delete requests based on algebraic assumptions about their names.
Even an unused result does not establish that a custom request
has no other observable behavior.

If the program must run on machines without that coprocessor,
retain the higher-level computation long enough to select a
fallback. Once the only surviving description is an opcode and
a set of registers, the portable algorithm may no longer be
recoverable from the IR.
