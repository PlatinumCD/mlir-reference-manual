# MLIR-DaCe `sdfg` Dialect

Add two four-element arrays, then sum the result. Both steps
use integer addition. Why might you run all four additions
in the first step at once, but hesitate to do that with the
second step?

The answer is in **who reads whose result**. In the first
step, position 2 does not need position 1. In the second,
a running total is an input to the next addition. A
**Stateful DataFlow Graph** (SDFG) separates the movement
of values *inside* a state from the decisions that take
execution *between* states. That separation lets you study
parallel work and control dependencies in the same program.

MLIR-DaCe is a bridge to DaCe, with a toolchain of its own.
Its latest project revision pins an
[older LLVM](https://github.com/llvm/llvm-project/tree/67760d7e315ff90198bccfd4b0a3934f7a30e6ce).
Use that build's `mlir-opt`, `mlir-translate` and `llc` for
this chapter. An unmodified contemporary `mlir-opt` does not
know `sdfg`, and even the spelling of the parallel-loop
terminator in the lowered output has changed.

## Inside one state: four independent sums

[add-map.mlir](../examples/ecosystem/add-map.mlir) uses three
separate buffers. Take `A = [2, 5, 8, 11]` and
`B = [1, 4, 7, 10]`. Trace position 2 before looking at
the whole graph.

```mlir
sdfg.sdfg (%A: !sdfg.array<4xi32>, %B: !sdfg.array<4xi32>)
    -> (%C: !sdfg.array<4xi32>) {
  sdfg.state @add {
    sdfg.map (%i) = (0) to (4) step (1) {
      %x = sdfg.load %A[%i] : !sdfg.array<4xi32> -> i32
      %y = sdfg.load %B[%i] : !sdfg.array<4xi32> -> i32
      %z = sdfg.tasklet(%x: i32, %y: i32) -> (i32) {
        %sum = arith.addi %x, %y : i32
        sdfg.return %sum : i32
      }
      sdfg.store %z, %C[%i] : i32 -> !sdfg.array<4xi32>
    }
  }
}
```

- **Containers.** `%A` and `%B` supply four integers apiece.
  `%C` represents output storage. The graph does not allocate
  a new array for each sum.
- **Map.** `%i` identifies a point in the iteration space.
  At point 2, the two loads produce 8 and 7. They say where
  data comes from. They do not perform the addition.
- **Tasklet.** Two scalars go in and one comes out. From
  inside this computation it is irrelevant whether 8 was
  fetched from a vector, a matrix diagonal or a temporary.
  `sdfg.return` returns 15 to the map body.
- **Movement.** The store carries 15 to `C[2]`. In a DaCe
  graph a *memlet* on a dataflow edge describes the data
  being transferred, including the subset of a container.
  Here each input contributes a single indexed element.

The MLIR lowering visits indices 0 through 3. There are
eight logical reads and four writes, or 48 bytes of scalar
payload for four additions. Cache behavior can change the
actual memory traffic. Combining this map with a following
consumer could save a write and a reload of each intermediate
value **if no other use needs that stored array**.

Now change the store on paper to `C[0]`. All four instances
would target the same address. The arithmetic is still pure,
but the writes conflict. The map syntax does not invent a
reduction policy for competing writers.

## Between states: the running total

[sum-states.mlir](../examples/ecosystem/sum-states.mlir)
contains a conventional [SCF loop](scf.md) with a carried
integer. Feed it the result `[3, 9, 15, 21]`.

```bash
sdfg-opt examples/ecosystem/sum-states.mlir --convert-to-sdfg
```

Ignore generated numeric suffixes. Find `for_guard` and its
two outgoing `sdfg.edge` operations. One condition admits an
iteration, its negation chooses the exit. The edge back from
`for_return` increments the loop index. These are **control**
edges, not descriptions of the elements being loaded.

| Index at guard | Accumulator entering | Action |
|--:|--:|:--|
| 0 | 0 | Read 3, pass 3 onward |
| 1 | 3 | Read 9, pass 12 onward |
| 2 | 12 | Read 15, pass 27 onward |
| 3 | 27 | Read 21, pass 48 onward |
| 4 | 48 | Exit without a fifth load |

The converter preserved a sequential recurrence. A parallel
reduction would need a way to combine partial sums; simply
renaming the loop as a map would discard that dependency.

## Operation reference

::: {.op-index dialect="sdfg"}
:::

The dialect defines two main public types: `!sdfg.array<...>` and `!sdfg.stream<...>`. Both are built from an internal sized type that carries an element type, symbolic dimensions, integer dimensions, and shape information. This is how the dialect can represent arrays and streams whose sizes may be partly symbolic.

## Graph Structure

`sdfg.sdfg` is the top-level SDFG operation. It is a module-level symbol table operation with one body region. Its attributes include an integer ID, an optional entry state symbol, and the number of arguments. Its region contains states, interstate edges, top-level allocations, and top-level symbols. If the `entry` attribute is present, it names the first state; otherwise, the first state in the body is treated as the start state by the translator.

`sdfg.nested_sdfg` is the scoped version of the same idea. It can appear inside a state, map, or consume scope. Use it when a part of a larger dataflow graph should itself contain states and edges. Nested SDFGs are important because real programs often contain structured computations that should be optimized as subgraphs without flattening every state into one global graph.

`sdfg.state` represents a state region inside an SDFG. A state is a symbol, has an ID, and owns a single block of dataflow operations. Within one state, the compiler sees data movement and computation nodes. Between states, the compiler sees explicit transitions through `sdfg.edge`.

`sdfg.edge` represents an interstate transition. It names source and destination states by symbol reference, has an `assign` attribute for symbol assignments, has a `condition` attribute with default true behavior, and may carry an optional reference value. Edges are where control-like behavior enters the SDFG model. A loop in source code may become states connected by edges that update a loop symbol and test a condition.

## Data Containers and Memlet-Like Movement

`sdfg.alloc` creates an SDFG array or stream value. It can appear at top level, in nested SDFGs, or inside a state. Its optional name records the container name, and its `transient` unit attribute marks temporary storage. The distinction between persistent arguments and transient arrays matters because DaCe optimizations often reason about which data is external and which data can be introduced, removed, or relocated by the compiler.

`sdfg.load` reads an element from an `!sdfg.array` at index operands and returns the array element type. `sdfg.store` writes a value to an array at index operands. Both are constrained so the loaded or stored scalar type matches the array element type. `sdfg.copy` represents a copy from one SDFG array to another.

`sdfg.subview` returns a view of an array using offsets, sizes, and strides. `sdfg.view_cast` changes the array view type without describing a new allocation. These are useful when a program needs to express that the same underlying data is being seen through a different shape or slice. In a data-centric IR, this is not a minor detail: views and subviews affect dependence analysis, data movement, and storage layout.

## Computation Scopes

`sdfg.tasklet` represents a pure computation region with operands, results, and a body. The body usually contains ordinary MLIR computation, followed by `sdfg.return`. Tasklets are the local compute units of an SDFG. They are intentionally separated from array movement: values are loaded or connected into the tasklet, the tasklet computes, and results are stored or connected outward.

`sdfg.return` terminates a tasklet and returns its computed values. Its operands must match the tasklet result expectations. When reading SDFG IR, tasklets are often where familiar arithmetic or scalar logic still appears.

`sdfg.map` represents a parametric loop-like scope. It has entry and exit IDs, lower bounds, upper bounds, and steps. It implements MLIR's loop-like interface. Where `scf.for` emphasizes sequential loop control, a map emphasizes a range of data-parallel work.

`sdfg.consume` represents a stream-processing scope. It has entry and exit IDs, an optional number of processing elements, an optional condition, and a stream type. Its region has access to a processing element value and the popped stream element. Use it for computations driven by streams rather than statically bounded array iteration.

`sdfg.libcall` represents a direct call to a DaCe library node, such as a BLAS node. It implements MLIR's call operation interface, carries a string callee, and has variadic operands and results. This lets the dialect keep high-level library intent instead of immediately lowering a library call into scalar code.

## Streams and Symbols

`sdfg.stream_push` pushes a value into an `!sdfg.stream`, and `sdfg.stream_pop` pops one value from a stream. Their type constraints ensure that the pushed or popped value matches the stream element type. `sdfg.stream_length` returns an `i32` length for a stream. These operations make streaming dataflow explicit enough for a compiler to distinguish it from random array access.

`sdfg.alloc_symbol` declares a symbolic name. `sdfg.sym` materializes a symbolic arithmetic expression as an integer or index value. Symbols are important because SDFGs frequently describe shapes, bounds, and conditions that are not compile-time constants. A symbol such as `N` can appear in array dimensions, map bounds, or interstate assignments.

## Transformations and conversions

MLIR-DaCe registers three main conversion passes in `sdfg-opt`.

`convert-to-sdfg` converts generic MLIR into the SDFG dialect. Its TableGen summary says it converts SCF, Arith, Math, and Memref dialects to SDFG. The implementation also contains conversion patterns for `func.func`, `func.call`, `func.return`, many `memref` operations, `scf.for`, `scf.while`, `scf.condition`, `scf.if`, `scf.yield`, several LLVM pointer and memory operations, and a fallback pattern that wraps remaining operations as tasklets. It also converts memref-like and LLVM pointer-like types into SDFG array types where appropriate. The pass has a `main-func-name` option to specify which function should be treated as the main function.

`linalg-to-sdfg` is registered as a module pass for converting `linalg` to SDFG. In this revision, the pattern population function for that pass is empty, so the pass is part of the intended interface but should not be read as a complete Linalg lowering by itself.

`lower-sdfg` converts SDFG back to more generic MLIR: `func`, `cf`, `memref`, `arith`, and `scf`. Its patterns lower top-level and nested SDFGs to functions, states to blocks, edges to branches, arrays to memrefs, loads and stores to memref operations, tasklets to functions, tasklet returns to returns, maps to parallel-style control, and symbols to ordinary arithmetic operations through the symbolic parser. The implementation contains a placeholder-style conversion for consume nodes, so stream-consume lowering is less complete than core arrays, states, and maps.

MLIR-DaCe also registers an `mlir-to-sdfg` translation in `sdfg-translate`. That translation walks a module containing exactly one top-level `sdfg.sdfg`, collects states, edges, allocations, symbols, tasklets, maps, consumes, copies, loads, stores, stream operations, library calls, and nested SDFGs, and emits SDFG JSON. This is the bridge from MLIR syntax to the DaCe SDFG representation.

## Check the two exits from the graph

### Lower to ordinary MLIR and execute

```bash
sdfg-opt examples/ecosystem/add-map.mlir --lower-sdfg -o loops.mlir
mlir-opt loops.mlir --canonicalize --convert-scf-to-cf
```

In `loops.mlir`, find a private function for the tasklet,
a public `@sdfg` with **three** memref arguments and an
`scf.parallel`. The output array has become the third argument.
In the second listing, find the signed less-than comparison
against 4. This is the guard that excludes index 4.

Use the [native harness](../examples/ecosystem/check-map.c)
on a 64-bit Linux host with the pinned LLVM tools:

```bash
mlir-opt loops.mlir --canonicalize --convert-scf-to-cf \
  --llvm-request-c-wrappers --finalize-memref-to-llvm \
  --convert-func-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts |
  mlir-translate --mlir-to-llvmir |
  llc -filetype=obj -relocation-model=pic -o add.o
cc -std=c11 examples/ecosystem/check-map.c add.o -o check-map
./check-map
```

Expected: `3 9 15 21; guards intact`. The harness checks every
output and places an extra sentinel on each side. A loop that
writes one extra result can get all four expected numbers
right and still fail this test.

### Translate to DaCe JSON and inspect the range

Translation writes a graph for a different consumer. This
is **not** the same route as the MLIR lowering. With DaCe
1.0.2 installed in an isolated Python environment, use the
[range check](../examples/ecosystem/inspect-map.py):

```bash
sdfg-translate --mlir-to-sdfg examples/ecosystem/add-map.mlir |
  python examples/ecosystem/inspect-map.py
```

**Expected failure on these revisions.** The translator writes
`start: 0`, `end: 4`, `step: 1`. DaCe's
[range implementation](https://github.com/spcl/dace/blob/v1.0.2/dace/subsets.py#L309)
counts the endpoint. The imported map prints as `0:5` and has
**five** iterations. The check exits with a diagnostic before
executing the graph. Do not run this exported graph against the
four-element buffers.

Changing the source upper bound to 3 would drop the last
element on the MLIR route. The disagreement is at the
translation boundary. Compare the **set of visited indices**,
not just the numerals printed in two representations.

## Sources and tests

- [Dialect definitions](https://github.com/spcl/mlir-dace/blob/c33a8975b9291cec72a95fb062d96ee6d0a9980d/include/SDFG/Dialect/Ops.td)
- [How control flow becomes states and edges](https://github.com/spcl/mlir-dace/blob/c33a8975b9291cec72a95fb062d96ee6d0a9980d/lib/SDFG/Conversion/GenericToSDFG/ConvertGenericToSDFG.cpp)
- [Map bounds passed to the parallel loop](https://github.com/spcl/mlir-dace/blob/c33a8975b9291cec72a95fb062d96ee6d0a9980d/lib/SDFG/Conversion/SDFGToGeneric/ConvertSDFGToGeneric.cpp#L623)
- [Map ranges written by the translator](https://github.com/spcl/mlir-dace/blob/c33a8975b9291cec72a95fb062d96ee6d0a9980d/lib/SDFG/Translate/translateToSDFG.cpp#L512)
- [Pattern registration for Linalg](https://github.com/spcl/mlir-dace/blob/c33a8975b9291cec72a95fb062d96ee6d0a9980d/lib/SDFG/Conversion/LinalgToSDFG/ConvertLinalgToSDFG.cpp)
- [A second loop with a carried sum](https://github.com/spcl/mlir-dace/blob/c33a8975b9291cec72a95fb062d96ee6d0a9980d/test/SDFG/Integration/Converter-Translator/vec_sum_for.mlir)
