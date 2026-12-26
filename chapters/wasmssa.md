# `wasmssa` Dialect

You have a WebAssembly binary, not the source that produced it.
Somewhere in one function there is a subtraction. Which two
instructions supply its operands? In the binary the answer depends
on what was pushed onto the operand stack and in what order. A
compiler analysis would prefer to follow two explicit edges from
the subtraction to its inputs.

WasmSSA makes those edges visible. It keeps WebAssembly concepts
such as locals, structured branches, imports and linear memory
while representing instruction results with MLIR SSA values. This
is an **import** path. It answers a different question from “how
do I compile this tensor program for the web?”

## Reconstruct one expression by hand

Here is [margin.wat](../examples/margin.wat) in WebAssembly's text
format. It doubles the difference between two counters. The order
of subtraction matters, which makes this a better test of an
importer than a sum.

```wat
(module
  (func (export "margin") (param i32 i32) (result i32)
    local.get 0
    local.get 1
    i32.sub
    i32.const 2
    i32.mul))
```

Call `margin(9, 4)`. Place the top of the stack on the **right**.
An instruction pops what it needs and pushes what it produces.

| After | Operand stack | Explanation |
|---|---|---|
| Entry | `[]` | The two parameters occupy locals, not the operand stack |
| `local.get 0` | `[9]` | Read the first parameter |
| `local.get 1` | `[9, 4]` | Keep the earlier read underneath it |
| `i32.sub` | `[5]` | The first value popped is the right operand |
| `i32.const 2` | `[5, 2]` | Push a multiplier |
| `i32.mul` | `[10]` | One result remains for the caller |

Reading an empty stack at entry does not mean there are no
arguments. Reading two locals does not modify them. A stack
entry is a temporary value; a local is a slot the program can
read and update. Keeping those apart explains the apparently
unusual function signature you are about to see.

## Import a binary, not a text file

Use `wat2wasm` from WABT to assemble the text. In a build with
the Wasm importer registered, ask the MLIR translator to read the
result. The importer may also print remarks about module sections.

```bash
wat2wasm examples/margin.wat -o margin.wasm
mlir-translate --import-wasm margin.wasm -o margin.mlir
mlir-opt margin.mlir
```

The imported function has this shape:

```mlir
module {
  wasmssa.func exported @margin(%arg0: !wasmssa<local ref to i32>,
                                 %arg1: !wasmssa<local ref to i32>) -> i32 {
    %0 = wasmssa.local_get %arg0 : ref to i32
    %1 = wasmssa.local_get %arg1 : ref to i32
    %2 = wasmssa.sub %0 %1 : i32
    %3 = wasmssa.const 2 : i32
    %4 = wasmssa.mul %2 %3 : i32
    wasmssa.return %4 : i32
  }
}
```

The multiplication now *names* its source, `%2`. To learn where
that value came from, follow its definition. No analysis has to
replay the stack from the start of the function. The two parameters
are references to locals. Two reads separated by a `local_set`
can have different results even though they use the same reference.
Reusing a prior read requires a reason to know there was no
intervening update.

Likewise, SSA does not make traps disappear. Replacing a division
whose result is unused with nothing can remove a trap. An imported
call may modify memory even when it returns a number. Consult the
operation semantics before applying arithmetic simplifications.

## Core concepts

### WebAssembly Stack Values Become SSA Values

In WebAssembly, an addition conceptually pops two values from the stack and
pushes one result. In `wasmssa`, those inputs and outputs are explicit:

```mlir
%a = wasmssa.const 8 : i32
%b = wasmssa.const 12 : i32
%sum = wasmssa.add %a %b : i32
```

That is the main idea behind the dialect name: WebAssembly in SSA form.

### Value Types

The dialect recognizes WebAssembly value types:

- Integer values: `i32`, `i64`.
- Floating-point values: `f32`, `f64`.
- Vector-like value: `i128` for the current WasmSSA vector type constraint.
- Reference values: `!wasmssa.funcref` and `!wasmssa.externref`.

The dialect also defines supporting types:

- `!wasmssa<local ref to T>` for local variable references.
- `!wasmssa<limit[min:max]>` for memory and table limits.
- `!wasmssa<tabletype REF LIMIT>` for tables.

### Functions and Locals

`wasmssa.func` represents a WebAssembly function.

WebAssembly function arguments and locals are both accessed with local
instructions. WasmSSA models this by wrapping function arguments as local
references, such as:

```text
!wasmssa<local ref to i32>
```

Local operations include `wasmssa.local`, `wasmssa.local_get`,
`wasmssa.local_set`, and `wasmssa.local_tee`.

### Imports, Globals, Memories, and Tables

The dialect models WebAssembly module-level objects:

- `wasmssa.import_func` and `wasmssa.call` for functions.
- `wasmssa.import_global`, `wasmssa.global`, and `wasmssa.global_get` for
  globals.
- `wasmssa.memory` and `wasmssa.import_mem` for linear memories.
- `wasmssa.table` and `wasmssa.import_table` for tables.

Exported functions, globals, memories, and tables use the `exported` marker.
Imported objects carry an import module name and import name.

### Label-Based Control Flow

WebAssembly structured control flow uses nesting levels and labels. The dialect
models this with:

- `wasmssa.block`
- `wasmssa.loop`
- `wasmssa.if`
- `wasmssa.block_return`
- `wasmssa.branch_if`

The important beginner idea is that branch levels are not arbitrary symbolic
labels in the source format. They refer to WebAssembly nesting levels. WasmSSA
uses interfaces to map those levels onto MLIR blocks and successors.

## Operations

::: {.op-index dialect="wasmssa"}
:::

### Module, Function, Import, and Return Operations

- `wasmssa.func` defines a WebAssembly function.
- `wasmssa.import_func` imports a function from another WebAssembly module.
- `wasmssa.call` calls a defined or imported function.
- `wasmssa.return` returns from a function or initializer region.
- `wasmssa.const` creates a numeric constant.

### Globals, Memories, Tables, and Locals

- `wasmssa.global` defines a WebAssembly global with an initializer region.
- `wasmssa.import_global` imports a global.
- `wasmssa.global_get` reads a global.
- `wasmssa.memory` defines a linear memory.
- `wasmssa.import_mem` imports a linear memory.
- `wasmssa.table` defines a table.
- `wasmssa.import_table` imports a table.
- `wasmssa.local` declares a local variable.
- `wasmssa.local_get` reads a local.
- `wasmssa.local_set` writes a local.
- `wasmssa.local_tee` writes a local and returns the written value.

### Control-Flow Operations

- `wasmssa.block` creates a nested block with an exit label.
- `wasmssa.loop` creates a nested loop with an entry label.
- `wasmssa.if` represents a WebAssembly conditional with optional else region.
- `wasmssa.block_return` exits the current block-like construct.
- `wasmssa.branch_if` conditionally branches to a nesting level.

### Numeric Operations

Integer and floating-point arithmetic:

- `wasmssa.add`
- `wasmssa.sub`
- `wasmssa.mul`
- `wasmssa.div`
- `wasmssa.div_si`
- `wasmssa.div_ui`
- `wasmssa.rem_si`
- `wasmssa.rem_ui`
- `wasmssa.neg`
- `wasmssa.abs`
- `wasmssa.sqrt`
- `wasmssa.min`
- `wasmssa.max`
- `wasmssa.copysign`

Bit operations:

- `wasmssa.and`
- `wasmssa.or`
- `wasmssa.xor`
- `wasmssa.shl`
- `wasmssa.shr_s`
- `wasmssa.shr_u`
- `wasmssa.rotl`
- `wasmssa.rotr`
- `wasmssa.clz`
- `wasmssa.ctz`
- `wasmssa.popcnt`

Comparisons:

- `wasmssa.eq`
- `wasmssa.ne`
- `wasmssa.eqz`
- `wasmssa.lt`
- `wasmssa.le`
- `wasmssa.gt`
- `wasmssa.ge`
- `wasmssa.lt_si`
- `wasmssa.lt_ui`
- `wasmssa.le_si`
- `wasmssa.le_ui`
- `wasmssa.gt_si`
- `wasmssa.gt_ui`
- `wasmssa.ge_si`
- `wasmssa.ge_ui`

Rounding and conversion:

- `wasmssa.ceil`
- `wasmssa.floor`
- `wasmssa.trunc`
- `wasmssa.nearest`
- `wasmssa.convert_s`
- `wasmssa.convert_u`
- `wasmssa.trunc_si`
- `wasmssa.trunc_ui`
- `wasmssa.extend_i32_s`
- `wasmssa.extend_i32_u`
- `wasmssa.extend`
- `wasmssa.demote`
- `wasmssa.promote`
- `wasmssa.wrap`
- `wasmssa.reinterpret`

### Check conversions at the limits

A trapping conversion and a saturating conversion agree on
`3.75`: both truncate toward zero to give 3. For `-5.0` converted
to an unsigned 32-bit integer, `wasmssa.trunc_ui` traps while
`wasmssa.trunc_sat_ui` gives 0. The corresponding signed
saturating conversion is `wasmssa.trunc_sat_si`. Choosing one
changes observable behavior, not just the generated instruction.

Two other operations are easy to confuse with control flow.
`wasmssa.select` chooses between values already computed; it
cannot guard a trapping producer. `wasmssa.global_set` updates
a mutable global, so a later get may observe a new value even
when a local SSA value of the same type has not changed.

## Transformations

This revision does not define WasmSSA-specific transform passes under
`mlir/include/mlir/Dialect/WasmSSA/Transforms`, and it does not register a
standard `convert-*-wasmssa` pass in [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td).

The transformations that matter most for this dialect are structural:

- The WebAssembly importer converts stack-machine bytecode into explicit SSA
  operations.
- WasmSSA verifier logic checks details such as function argument local-ref
  types, local set/get type consistency, global initializer restrictions, and
  branch-level structure.
- Generic MLIR infrastructure can still parse, print, walk, and analyze the
  operations once they are in MLIR.

For this reason, a beginner should think of WasmSSA less as an optimization
dialect and more as an import/inspection dialect for WebAssembly semantics.

## Conversions and lowering

The main path into this dialect is:

- `mlir-translate --import-wasm`: translates a WebAssembly binary into MLIR
  using the `wasmssa` dialect.

The corresponding source code is in [`mlir/lib/Target/Wasm/TranslateFromWasm.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/Wasm/TranslateFromWasm.cpp)
and the registration name is defined in
[`mlir/lib/Target/Wasm/TranslateRegistration.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/Wasm/TranslateRegistration.cpp).

There is no general WasmSSA exporter or `convert-wasmssa-to-*` pass visible in
this revision's standard pass registry. If a project wants to lower WasmSSA to
another dialect or emit WebAssembly from another dialect, that would require an
additional conversion pipeline beyond the dialect definitions shown here.

The direction of this pipeline matters:

```text
wasm binary
  -> mlir-translate --import-wasm
  -> wasmssa.func / wasmssa.global / wasmssa.memory / wasmssa.table
  -> analysis or custom transformations
```

Look at the importer tests for supported instructions and features before
assuming that an arbitrary WebAssembly application will import.

## More examples

### Function and Arithmetic

```mlir
module {
  wasmssa.func @add_i32() -> i32 {
    %a = wasmssa.const 8 : i32
    %b = wasmssa.const 12 : i32
    %sum = wasmssa.add %a %b : i32
    wasmssa.return %sum : i32
  }
}
```

The WebAssembly stack operands are explicit SSA operands to `wasmssa.add`.

### Locals

```mlir
module {
  wasmssa.func @local_example() -> i32 {
    %local = wasmssa.local of type i32
    %value = wasmssa.const 7 : i32
    wasmssa.local_set %local : ref to i32 to %value : i32
    %out = wasmssa.local_get %local : ref to i32
    wasmssa.return %out : i32
  }
}
```

Locals are represented by `!wasmssa<local ref to T>` values. `local_set`
updates the local, and `local_get` reads it.

### Imports, Memory, Table, and Global

```mlir
module {
  wasmssa.import_func "print" from "env" as @print : (i32) -> () {sym_visibility = "nested"}
  wasmssa.import_global "seed" from "env" as @seed : i32
  wasmssa.memory exported @mem !wasmssa<limit[1:10]>
  wasmssa.table @tab !wasmssa<tabletype !wasmssa.funcref [1:]>

  wasmssa.global @answer i32 : {
    %c42 = wasmssa.const 42 : i32
    wasmssa.return %c42 : i32
  }
}
```

This models the WebAssembly module-level surface: imported functions and
globals, a linear memory, a table, and a global initializer.

### If

```mlir
module {
  wasmssa.func @if_example(%arg0 : !wasmssa<local ref to i32>) -> f32 {
    %cond = wasmssa.local_get %arg0 : ref to i32
    wasmssa.if %cond : {
      %then_value = wasmssa.const 5.000000e-01 : f32
      wasmssa.block_return %then_value : f32
    } else {
      %else_value = wasmssa.const 2.500000e-01 : f32
      wasmssa.block_return %else_value : f32
    } >^after
  ^after(%result: f32):
    wasmssa.return %result : f32
  }
}
```

The `wasmssa.if` operation transfers the selected result to the successor
block through `wasmssa.block_return`.

### Loop

```mlir
module {
  wasmssa.func @loop_example() {
    wasmssa.loop : {
      wasmssa.block_return
    } > ^after
  ^after:
    wasmssa.return
  }
}
```

A `wasmssa.loop` creates a WebAssembly nesting level. Branching operations use
nesting levels to decide which label they target.

## Test the stack order independently

Run the original binary with Node.js:

```bash
node -e "WebAssembly.instantiate(require('fs').readFileSync('margin.wasm')).then(({instance}) => console.log(instance.exports.margin(9, 4)))"
```

The answer is 10. Swap the **two reads** in the WAT file, assemble
and import again. The arithmetic instructions are unchanged, but
the first read now comes from the second local. Node will report
-10 for the same call. Calling with equal arguments would have
hidden this error.

This checks our interpretation of the original binary and gives
an expected answer for a future lowering. Node hasn't executed
`margin.mlir`. In this revision `--import-wasm` is not paired with
a general inverse exporter. A test that stops at successful import
also doesn't establish that a later rewrite respects WebAssembly's
control flow, traps or memory semantics.

For the next step inspect `wasmssa.if` below. Each arm can leave a
value on its conceptual stack. The import represents their join
with a successor block argument. Compare that to [SCF](scf.md),
where an `scf.if` can itself produce an SSA result, and
[CF](cf.md), where branches explicitly pass values to blocks.

## Common mistakes

- WasmSSA is close to WebAssembly semantics. It is not a high-level portable
  optimization dialect.
- WebAssembly value types are limited. Do not expect arbitrary MLIR types.
- Function arguments are local references, not ordinary raw value parameters.
- `wasmssa.global` initializers must be WebAssembly constant expressions.
- Control flow uses WebAssembly nesting levels. This differs from ordinary MLIR
  branch labels.
- `wasmssa.branch_if` tests whether an `i32` condition is nonzero.
- This revision exposes an importer, `mlir-translate --import-wasm`, but no
  standard WasmSSA-to-LLVM, WasmSSA-to-CF, or WasmSSA exporter pass in the
  pass registry.

## Source references

- [`mlir/include/mlir/Dialect/WasmSSA/IR/WasmSSABase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/WasmSSA/IR/WasmSSABase.td)
- [`mlir/include/mlir/Dialect/WasmSSA/IR/WasmSSAOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/WasmSSA/IR/WasmSSAOps.td)
- [`mlir/include/mlir/Dialect/WasmSSA/IR/WasmSSATypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/WasmSSA/IR/WasmSSATypes.td)
- [`mlir/include/mlir/Dialect/WasmSSA/IR/WasmSSAInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/WasmSSA/IR/WasmSSAInterfaces.td)
- [`mlir/lib/Dialect/WasmSSA/IR/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/WasmSSA/IR)
- [`mlir/include/mlir/Target/Wasm/WasmImporter.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Target/Wasm/WasmImporter.h)
- [`mlir/lib/Target/Wasm/TranslateFromWasm.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/Wasm/TranslateFromWasm.cpp)
- [`mlir/lib/Target/Wasm/TranslateRegistration.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/Wasm/TranslateRegistration.cpp)

Useful tests:

- [`mlir/test/Dialect/WasmSSA/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/WasmSSA)
- [`mlir/test/Dialect/WasmSSA/custom_parser/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/WasmSSA/custom_parser)
- [`mlir/test/Target/Wasm/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Target/Wasm)
