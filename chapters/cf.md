# `cf` Dialect

A lookup should return the requested element when the index is
valid and a fallback value otherwise. A tempting implementation
loads the element, tests the index and chooses the answer with
`arith.select`. Try that on an empty array. The program has already
performed the invalid load before the select can choose the fallback.

This is where the control-flow dialect, `cf`, earns its place.
A branch chooses **which instructions will execute**. It can also
carry values to the next block. When a program has several ways to
reach the same point, the combination lets us say both how we got
there and what data arrived with us.

## Trace a guarded load

The input in [read-or.mlir](../examples/read-or.mlir) is a valid
rank-one memref. The length is known at runtime. The position is
interpreted as an unsigned index.

```mlir
func.func @read_or(%data: memref<?xi32>, %pos: index, %fallback: i32) -> i32 {
  %c0 = arith.constant 0 : index
  %n = memref.dim %data, %c0 : memref<?xi32>
  %inside = arith.cmpi ult, %pos, %n : index
  cf.cond_br %inside, ^read, ^done(%fallback : i32)
^read:
  %v = memref.load %data[%pos] : memref<?xi32>
  cf.br ^done(%v : i32)
^done(%answer: i32):
  return %answer : i32
}
```

The first block has no printed label. It reads the length of
dimension zero, then checks `pos < length`. The comparison uses
`ult`, strictly less than under unsigned interpretation. The first
invalid position is the length itself. A negative position
represented by the high end of the unsigned range also fails this
check for an ordinary nonnegative, signed-representable length.

There are two paths into `^done`, and they do **not** enter from two
copies of `cf.br`. One comes directly from the false edge of
`cf.cond_br`. That edge carries `%fallback`. The other comes from
`^read` and carries the loaded value. Both supply the single `i32`
needed by `%answer`. No slot in memory is required to hold a shared
temporary result.

| Data | Position | Path | Answer with fallback -1 |
|---|---|---|---|
| `[8, 3, 5]` | 2 | Entry, read, done | 5 |
| `[8, 3, 5]` | 3 | Entry, done | -1 |
| `[]` | 0 | Entry, done | -1 |

The two invalid cases are different tests. The first catches an
inclusive upper bound. The second catches implementations that load
element zero unconditionally to initialize their result.

## Recover structure or move toward a target

Try both directions on the original input.

```bash
mlir-opt examples/read-or.mlir --lift-cf-to-scf --canonicalize
mlir-opt examples/read-or.mlir --convert-to-llvm
```

In the first output, the two arrows into `^done` become two yields
from an `scf.if`. The load stays inside the true region. The result
is useful to a pass that expects explicit then and else regions.
Arbitrary graphs need not have such a simple structured description.

In the second output, look past the instructions that unpack the
[memref descriptor](memref.md). Find `llvm.cond_br` and follow the
true destination. That block computes the address and loads the
element. Follow the false destination and verify that it skips
both instructions. This is the behavior to preserve across all the
extra target detail.

Choose `cf` when edges are the useful unit, for example when importing
a graph with shared exits or connecting blocks produced by a lowering.
Choose [`scf`](scf.md) when the next transformation needs the loop
bounds or the two arms of a conditional as a unit. If both candidate
values have already been computed safely and no control decision
remains, [`arith.select`](arith.md) can express just the data choice.

## Core concepts

### Blocks and Terminators

`cf.br`, `cf.cond_br`, and `cf.switch` are terminators. They end a block and
choose the next block.

In MLIR, successor blocks may have block arguments. Branch operands provide the
values for those block arguments.

Example:

```text
cf.br ^done(%x : i32)
^done(%y: i32):
```

The branch operand `%x` becomes the block argument `%y` in `^done`.

### Structured versus Unstructured

Structured control flow nests regions:

```text
scf.if %cond {
  ...
} else {
  ...
}
```

Unstructured control flow links blocks:

```text
cf.cond_br %cond, ^then, ^else
```

Both can represent conditionals, but they are useful at different stages.
Structured control flow is easier for many high-level transformations.
Unstructured control flow is closer to LLVM IR and many target CFGs.

### Branch Interfaces

The branch operations implement MLIR branch interfaces so generic analyses can
ask:

- Which successors can this operation branch to?
- What operands are passed to each successor?
- Which successor is chosen for known operands?

`cf.cond_br` also implements weighted branch behavior through optional branch
weights.

## Operations

::: {.op-index dialect="cf"}
:::

Three operations choose successors. The fourth, `cf.assert`, checks a
condition without requiring the programmer to spell out the failure block.

### `cf.assert`

`cf.assert` checks a one-bit integer condition at runtime.

If the condition is true, execution continues. If the condition is false, the
program aborts. The operation carries a string message for diagnostics.

Use it for runtime assumptions that should fail loudly when violated.

### `cf.br`

`cf.br` is an unconditional branch to one successor block.

It may pass operands to the destination block. The operand count and types must
match the destination block arguments.

Use it when control always continues at the same successor.

### `cf.cond_br`

`cf.cond_br` branches on an `i1` condition.

If the condition is true, it jumps to the true successor. Otherwise, it jumps to
the false successor. Each successor may receive a different operand list.

The operation may also carry branch weights.

Use it for low-level if/else control flow.

### `cf.switch`

`cf.switch` branches on a signless integer value.

It has:

- A default destination.
- Zero or more integer case values.
- One destination per case.
- Optional operands for each destination.

Use it for low-level multi-way dispatch.

## Transformations

The `cf` dialect does not have a large standalone transform-pass library like
`vector` or `memref`. Its main transformations are conversions to or from other
control-flow representations.

### Canonicalization

An always-true `cf.assert` can disappear. A `cf.cond_br` with a
known condition can become an unconditional branch. A switch with
a constant flag needs only its chosen destination. Check the operands
as well as the label: two cases can target the same block while
supplying different answers. In the switch example below, flag 42
and flag 43 share a destination but must return different inputs.

### Bufferization and Type Conversion Support

The ControlFlow dialect has support files for:

- Buffer deallocation interfaces.
- Bufferizable operation interfaces.
- Structural type conversions.

This matters because branch operands and block arguments form type boundaries.
If a conversion changes the type of a value, it must update both the branch
operand and the successor block argument consistently.

## Conversions and lowering

### From SCF

`convert-scf-to-cf` lowers structured control flow to ControlFlow dialect
branches.

This is the usual path from structured loops and conditionals to an explicit
CFG. It replaces structured `scf` operations with blocks, `cf.br`, and
`cf.cond_br`.

The pass has an `allow-pattern-rollback` option.

### To SCF

`lift-cf-to-scf` attempts to lift ControlFlow dialect operations back into
structured `scf` operations.

The pass is named "lift" because it is not guaranteed to replace every
ControlFlow operation. If a region has a single kind of return-like operation,
the pass can replace all ControlFlow operations successfully. Otherwise, it may
leave a `cf.switch` that branches to one block per return-like operation kind.

This path is useful when a CFG can be recovered into structured control flow for
further high-level optimization.

### To LLVM

`convert-cf-to-llvm` lowers ControlFlow operations to the LLVM dialect.

The conversion includes patterns for:

- `cf.br`
- `cf.cond_br`
- `cf.switch`
- `cf.assert`

`cf.assert` lowers through an abort-style runtime path by default.

The pass has an `index-bitwidth` option. The generic `convert-to-llvm` driver can
also use the ControlFlow dialect's LLVM conversion interface.

### To SPIR-V

`convert-cf-to-spirv` lowers supported ControlFlow operations to the SPIR-V
dialect.

The direct pattern set covers:

- `cf.br` to `spirv.Branch`
- `cf.cond_br` to `spirv.BranchConditional`

This path is useful after the surrounding IR has been shaped into forms SPIR-V
can represent legally.

## More examples

### Direct Branch

```mlir
func.func @direct(%x: i32) -> i32 {
  cf.br ^done(%x : i32)
^done(%y: i32):
  func.return %y : i32
}
```

The value `%x` is passed as the block argument `%y`.

### Conditional Branch

```mlir
func.func @select_cf(%a: i32, %b: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^true(%a : i32), ^false(%b : i32)
^true(%x: i32):
  cf.br ^done(%x : i32)
^false(%y: i32):
  cf.br ^done(%y : i32)
^done(%z: i32):
  func.return %z : i32
}
```

This is the CFG version of a simple if/else select.

### Switch

```mlir
func.func @switch_cf(%flag: i32, %a: i32, %b: i32, %c: i32) -> i32 {
  cf.switch %flag : i32, [
    default: ^done(%a : i32),
    42: ^done(%b : i32),
    43: ^done(%c : i32)
  ]
^done(%x: i32):
  func.return %x : i32
}
```

All cases branch to the same block here, but they pass different values.

### Runtime Assert

```mlir
func.func @assert_cf(%ok: i1) {
  cf.assert %ok, "expected ok"
  func.return
}
```

This keeps a runtime check in the IR until it is canonicalized away or lowered.

## Repair a broken edge

Delete `(%fallback : i32)` from the false destination in the opening
example. The destination still declares one block argument. The edge
now supplies none. A common attempted repair is to return `%v`
directly from `^done` instead. That name has no definition along
the false path. Even when the parser can resolve a name, the
[dominance check](terminology/analysis.md) can reject its use.

The correct repair gives each incoming edge a value and uses the
block argument after the merge. For a lowering that changes the
element type, repeat this check on **every incoming edge**, not
only on the block where the conversion happened.

## Branches and assertions at a boundary

A branch terminates its block. Put any work that must run before
the decision above the branch. Put work needed by only one path in
a successor. The entry block of an ordinary SSA control-flow region
does not admit predecessors. For a loop, use a separate header as
the destination of the backedge.

`cf.assert` describes a different policy from the lookup in this
chapter. A failed check aborts instead of returning a fallback.
Use it only when aborting is the behavior you intend. If a failed
check is recoverable, the error path needs a real successor and
an explicit result or return.

## Source references

- [`mlir/include/mlir/Dialect/ControlFlow/IR/ControlFlowOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ControlFlow/IR/ControlFlowOps.td)
- [`mlir/lib/Dialect/ControlFlow/IR/ControlFlowOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/ControlFlow/IR/ControlFlowOps.cpp)
- [`mlir/include/mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h)
- [`mlir/lib/Dialect/ControlFlow/Transforms/StructuralTypeConversions.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/ControlFlow/Transforms/StructuralTypeConversions.cpp)
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td)
- [`mlir/lib/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.cpp)
- [`mlir/lib/Conversion/ControlFlowToSCF/ControlFlowToSCF.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ControlFlowToSCF/ControlFlowToSCF.cpp)
- [`mlir/lib/Conversion/ControlFlowToSPIRV/ControlFlowToSPIRV.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ControlFlowToSPIRV/ControlFlowToSPIRV.cpp)
- [`mlir/lib/Conversion/SCFToControlFlow/SCFToControlFlow.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/SCFToControlFlow/SCFToControlFlow.cpp)

To generate the operation reference from an LLVM source tree, set
`LLVM_BUILD` to its build directory and run this at the source root.

```bash
mlir-tblgen --gen-op-doc -dialect=cf -I mlir/include \
  -I "$LLVM_BUILD/tools/mlir/include" \
  mlir/include/mlir/Dialect/ControlFlow/IR/ControlFlowOps.td
```
