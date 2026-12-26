# `ml_program` Dialect

A model receives one measurement at a time. Each invocation should
return both the previous measurement and the new one. The first
call with 12 returns `(0, 12)`; the next call with 7 returns
`(12, 7)`. A graph that only sees today's argument cannot recover
yesterday's value without some additional input or stored state.

The `ml_program` dialect lets an importer represent a **program
around the tensor computation**. It has named globals, operations
that read and update them, and ways to order those operations in
a graph. A learned parameter that never changes and a measurement
that changes at every call need different rules, even when both
are tensors of the same type.

## Identify the three versions

Open [state.mlir](../examples/state.mlir). We assume serial calls
using the same program state and an independent input on each call.

```mlir
module {
  ml_program.global private mutable @last(dense<0> : tensor<i32>) : tensor<i32>

  func.func @record(%new: tensor<i32>) -> (i32, i32) {
    %before = ml_program.global_load @last : tensor<i32>
    %prev = tensor.extract %before[] : tensor<i32>
    ml_program.global_store @last = %new : tensor<i32>
    %after = ml_program.global_load @last : tensor<i32>
    %now = tensor.extract %after[] : tensor<i32>
    return %prev, %now : i32, i32
  }
}
```

The initializer `dense<0>` supplies the starting value. The type
`tensor<i32>` is a rank-zero tensor containing one integer. There
are no coordinates to supply, which explains the empty brackets
on `tensor.extract`.

Trace the first call. The global initially contains zero. The
load and extract obtain the ordinary integer zero before the
store. The store updates the global to the tensor containing 12.
The second load sees that update. The function returns two scalars.
On the next call, the state left by the first invocation supplies
the first result. The three states across these two calls are
0, then 12, then 7.

Notice that the function uses `func.func` rather than
`ml_program.func`. A dialect can contribute useful state operations
to an existing function representation. You don't have to migrate
every enclosing operation to start modeling globals.

## Which load is redundant?

```bash
mlir-opt examples/state.mlir --mlprogram-pipeline-globals
```

In the output the first load still reads `@last`. The extract
after the store now uses `%new` directly. No other operation can
have overwritten `@last` between the store and that second read.
The pass knows the last value stored there, so it can forward the
value rather than read it back.

Reusing the **first** load instead would return `(0, 0)` on the
first call. Removing the store would let the first call return the
right pair but make the *next* one return `(0, 7)`. This is why a
test of a stateful optimization needs a sequence of calls. A
single output check can miss a lost effect entirely.

## Inspect the storage decision

```bash
mlir-opt examples/state.mlir --mlprogram-pipeline-globals \
  --one-shot-bufferize='bufferize-function-boundaries' \
  --buffer-deallocation-pipeline --canonicalize
```

The global becomes a `memref.global`. Locate `memref.get_global`
and the scalar load from it before the update. In this build the
new data travels through a temporary allocation and copies into
the global. The final scalar can be read from the input buffer.
The temporary is deallocated, but the global survives. Keeping the
old value as a scalar before the write made its lifetime clear.

A different storage policy could eliminate some movement. It must
still preserve what the next invocation sees. In particular, a
reference into a mutable buffer is not automatically an independent
snapshot of its old contents. See the [memory effects example](terminology/memory-effects.md)
for the same issue with explicit aliases.

## Would an extra argument be easier?

If each caller owns an independent stream of measurements, passing
state in and out explicitly can be a better interface. It makes
two streams independent by construction and lets a caller decide
where to store the returned state. A global is useful when the
model's contract really includes a shared named parameter or state
that persists between invocations.

For a read-only parameter, use an immutable global and
`ml_program.global_load_const`. For a mutable one, preserve
ordering. Ordinary global stores do not supply atomicity or a
cross-thread synchronization protocol. In a graph region, the
token dependencies below express the required order within the
graph. They do not by themselves serialize independent callers.

## Core concepts

### SSACFG Functions

`ml_program.func` is a function-like op with an SSACFG region. It behaves like a
simple callable symbol and terminates with `ml_program.return`.

Use it when ordinary SSA dominance and control-flow structure are appropriate.

### Graph Subgraphs

`ml_program.subgraph` is also function-like, but its body is a single-block
Graph region. It terminates with `ml_program.output`.

Graph regions are useful for ML graph representations where operation ordering
is not purely textual. Side effects in graph regions need explicit ordering.

### Globals

`ml_program.global` declares a module-level value. A global can be immutable or
mutable. Immutable globals must have an initial value. Mutable globals may have
an initial value, an external value marker, or be left undefined.

Globals are symbols, and load/store operations refer to them by symbol.

### Extern Attribute

`#ml_program.extern` marks a global whose actual value should be resolved
externally. The global symbol name is the lookup key.

This is useful for weights, parameters, or runtime-provided state.

### Tokens

`!ml_program.token` and `ml_program.token` are used to order side-effecting
operations in graph regions. Graph variants of load/store consume and produce
tokens so dependencies are explicit.

## Operations

::: {.op-index dialect="ml_program"}
:::

The dialect has 11 operations.

| Operation | Purpose |
| --- | --- |
| `ml_program.func` | Function-like callable with an SSACFG region. |
| `ml_program.return` | Terminator for `ml_program.func`. |
| `ml_program.subgraph` | Function-like callable with a Graph region. |
| `ml_program.output` | Terminator for `ml_program.subgraph`. |
| `ml_program.global` | Declares an immutable or mutable module-level value. |
| `ml_program.global_load` | Side-effecting load from a mutable global in ordinary regions. |
| `ml_program.global_load_const` | Pure load from an immutable global. |
| `ml_program.global_store` | Side-effecting store to a mutable global in ordinary regions. |
| `ml_program.global_load_graph` | Token-ordered load from a mutable global in graph regions. |
| `ml_program.global_store_graph` | Token-ordered store to a mutable global in graph regions. |
| `ml_program.token` | Produces a token for graph-side-effect ordering. |

### Function and Subgraph Ops

`ml_program.func` and `ml_program.subgraph` both implement function-like
interfaces and are symbols.

The difference is region kind:

- `ml_program.func` contains an SSACFG region and uses `ml_program.return`.
- `ml_program.subgraph` contains a Graph region and uses `ml_program.output`.

Both terminators verify that operand count and operand types match the callable
signature.

### Global Ops

`ml_program.global` has:

- A symbol name.
- A type.
- Optional `mutable`.
- Optional initial value.
- Optional symbol visibility.

Use `ml_program.global_load_const` only for immutable globals. Use
`ml_program.global_load` and `ml_program.global_store` for mutable globals in
ordinary regions.

### Graph Global Ops

`ml_program.global_load_graph` and `ml_program.global_store_graph` exist because
ordinary side-effecting loads and stores may not be sufficiently ordered inside
Graph regions.

The graph forms consume zero or more tokens and produce a token. This makes
ordering dependencies explicit.

## Types and Attributes

| Name | Kind | Meaning |
| --- | --- | --- |
| `!ml_program.token` | Type | Ordering token for side-effecting graph operations. |
| `#ml_program.extern` | Attribute | Externally resolved global value marker. |

Example external global:

```mlir
ml_program.global private mutable @weights(#ml_program.extern : tensor<4xi32>)
  : tensor<?xi32>
```

## Transformations

`mlprogram-pipeline-globals` optimizes `ml_program` global loads and stores. It can remove
redundant loads and stores when the value is already known in IR. The pass is
designed to handle nested regions and function calls safely.

Common effects include:

- Reusing a previous `ml_program.global_load` when the global has not been
  overwritten.
- Removing redundant consecutive stores of the same known value.
- Preserving correctness when an intervening region or call may affect global
  state.

## Conversions and lowering

For tensor globals, start with One-Shot Bufferize. The dialect provides
bufferization interface implementations so tensor globals can lower toward
memref globals and accesses:

```text
ml_program.global tensor<T>
  -> memref.global

ml_program.global_load
  -> memref.get_global plus memref.load/copy behavior

ml_program.global_store
  -> memref.get_global plus memref.copy/store behavior
```

The exact IR depends on tensor shape, read/write conflicts, and the surrounding
bufferization analysis.

## More examples

### Globals and SSACFG Functions

```mlir
ml_program.global private @weights(dense<4> : tensor<4xi32>) : tensor<4xi32>
ml_program.global private mutable @state(dense<0> : tensor<4xi32>) : tensor<4xi32>

ml_program.func @read_weights() -> tensor<4xi32> {
  %w = ml_program.global_load_const @weights : tensor<4xi32>
  ml_program.return %w : tensor<4xi32>
}

ml_program.func @round_trip_state() {
  %s = ml_program.global_load @state : tensor<4xi32>
  ml_program.global_store @state = %s : tensor<4xi32>
  ml_program.return
}
```

`@weights` is immutable and can be loaded with `global_load_const`. `@state` is
mutable and must use the side-effecting load/store ops.

### Graph Subgraph with Tokens

```mlir
ml_program.global private mutable @state(dense<0> : tensor<i64>) : tensor<i64>

ml_program.subgraph @ordered_state() -> (tensor<i64>, !ml_program.token) {
  %t0 = ml_program.token
  %v, %t1 = ml_program.global_load_graph @state
    ordering(%t0 -> !ml_program.token) : tensor<i64>
  %t2 = ml_program.global_store_graph @state = %v
    ordering(%t1 -> !ml_program.token) : tensor<i64>
  ml_program.output %v, %t2 : tensor<i64>, !ml_program.token
}
```

The token chain says that the store depends on the load.

### Global Pipeline Optimization

Before `-mlprogram-pipeline-globals`, a function may load the same global twice:

```mlir
ml_program.global private mutable @state(dense<4> : tensor<4xi32>)
  : tensor<4xi32>

func.func @global_double_load() {
  %0 = ml_program.global_load @state : tensor<4xi32>
  %1 = ml_program.global_load @state : tensor<4xi32>
  %2 = arith.addi %0, %1 : tensor<4xi32>
  ml_program.global_store @state = %2 : tensor<4xi32>
  return
}
```

After the pass, the second load can be replaced by the first load if nothing in
between may overwrite the global.

## Read a token as an ordering edge

In `@ordered_state` above, `%v` is the data and `%t1` is evidence
that the load precedes the dependent store. The store's result
`%t2` gives a later graph operation something to depend on even
though the store itself has no new tensor to return.

Suppose the store instead writes a constant that has no data
dependence on the load. A data-only graph could no longer tell
which access must happen first. Keeping the token edge preserves
the intended ordering. This is the reason the graph operations
have more than just the ordinary tensor operands.

## Common mistakes

- `ml_program.func` and `ml_program.subgraph` are both callable, but their
  region kinds differ.
- `ml_program.global_load_const` is only legal for immutable globals.
- Storing to an immutable global is invalid.
- Load/store result types must match the referenced global type.
- Graph regions need token-ordered global side effects.
- The `#ml_program.extern` attribute does not load data by itself; it marks that
  external resolution is required by some implementation-specific mechanism.
- One-Shot Bufferize can lower MLProgram tensor globals, but this relies on
  bufferization interface models being registered.

## Source references

Important source files in the LLVM tree:

- [`mlir/include/mlir/Dialect/MLProgram/IR/MLProgramBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MLProgram/IR/MLProgramBase.td) defines the dialect.
- [`mlir/include/mlir/Dialect/MLProgram/IR/MLProgramOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MLProgram/IR/MLProgramOps.td) defines the 11 ops.
- [`mlir/include/mlir/Dialect/MLProgram/IR/MLProgramTypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MLProgram/IR/MLProgramTypes.td) defines
  `!ml_program.token`.
- [`mlir/include/mlir/Dialect/MLProgram/IR/MLProgramAttributes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MLProgram/IR/MLProgramAttributes.td) defines
  `#ml_program.extern`.
- [`mlir/lib/Dialect/MLProgram/IR/MLProgramOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/MLProgram/IR/MLProgramOps.cpp) implements custom parsing,
  printing, and verification.
- [`mlir/include/mlir/Dialect/MLProgram/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MLProgram/Transforms/Passes.td) declares
  `mlprogram-pipeline-globals`.
- [`mlir/lib/Dialect/MLProgram/Transforms/PipelineGlobalOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/MLProgram/Transforms/PipelineGlobalOps.cpp) implements the
  global load/store optimization pass.
- [`mlir/lib/Dialect/MLProgram/Transforms/BufferizableOpInterfaceImpl.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/MLProgram/Transforms/BufferizableOpInterfaceImpl.cpp)
  implements One-Shot Bufferize integration.
- [`mlir/test/Dialect/MLProgram/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/MLProgram) contains parser, verifier, pipeline, and
  bufferization tests.
