# CIRCT `handshake` Dialect

In an ordinary SSA function, using `%a` twice is unremarkable. In a
dataflow circuit, the two consumers may accept it on different clock
edges. If one is blocked, how do you keep the other from accepting
the same item twice? And how do you prevent the producer from replacing
it with the next item too soon?

The Handshake dialect makes communication part of the design. A token
is one occurrence of a value on a channel. Two consecutive tokens can
carry exactly the same bits and still represent different transactions.
A transfer on a valid-ready interface occurs when the producer presents
a valid item **and** the consumer is ready to accept it. A consumer
that is not ready can slow upstream producers. This is backpressure.

Use this model for a design whose progress depends on the arrival of
data or the readiness of downstream blocks. Compare it with the explicit
group schedule for the same function in [Calyx](circt-calyx.md).

## Where a second use becomes hardware

Start from [mix.mlir](../examples/circt/mix.mlir). Compute
`(a + b) XOR a` on eight bits. The input `a` travels down two paths,
one through the adder and one directly to the XOR.

```mlir
func.func @mix(%a: i8, %b: i8) -> i8 {
  %sum = arith.addi %a, %b : i8
  %result = arith.xori %sum, %a : i8
  return %result : i8
}
```

```bash
circt-opt examples/circt/mix.mlir --lower-cf-to-handshake -o graph.mlir
circt-opt graph.mlir --handshake-materialize-forks-sinks -o explicit.mlir
circt-opt explicit.mlir --lower-handshake-to-hw -o channels.mlir
```

Look at the body of `handshake.func` in the first two files. Its custom
printer can omit the `handshake.` prefix. In the second file, a fragment
looks like this:

```mlir
%a = merge %arg0 : i8
%copies:2 = fork [2] %a : i8
%b = merge %arg1 : i8
%control = merge %arg2 : none
%sum = arith.addi %copies#1, %b : i8
%mixed = arith.xori %sum, %copies#0 : i8
return %mixed, %control : i8, none
```

`%copies:2` binds two results, not a two-element vector. One feeds
the adder, one feeds the XOR. The separate `none` token carries no
data bits but can still participate in control. In `channels.mlir`,
look for a fork instance and `!esi.channel<i8, ValidReady>`. The
control channel can have a zero-bit payload. Its handshake is still
meaningful.

Try lowering `graph.mlir` directly with `--lower-handshake-to-hw`.
The conversion reports multiple uses of a merge result. This is a
precondition on **that lowering**, not a claim that the intermediate
graph can never be printed with implicit fanout. The materialization
pass supplies the missing protocol structure.

## What happens if one consumer stalls?

Consider an eager fork with a pending input 5. Assume the adder has
already received 3 on its other input. These are possible events, not
a fixed cycle count imposed by the dialect:

| Event | Adder path | Direct XOR path |
|---|---|---|
| Input 5 arrives | Accepts 5 and can compute 8 | Not yet ready |
| A later opportunity | Must not receive a second copy of this 5 | Accepts its outstanding 5 |
| Both operands reach XOR | Supplies 8 | Supplies 5, so result is 13 |

The fork has to remember which output has already consumed its copy.
It cannot retire the input while a copy is outstanding. A lazy fork
instead waits for simultaneous acceptance. Requiring that agreement
on a reconverging path can introduce a circular readiness dependency.
Whether progress is possible depends on buffering and the actual graph.

## Core Model

A Handshake program is a graph of operations inside `handshake.func`. Operations fire when their required inputs are available and their successors can accept output. This is the valid-ready discipline that appears in many hardware interfaces.

The dialect separates data movement from control movement. A branch operation forwards a token to a successor. A join operation waits until multiple predecessor tokens have arrived. A control merge records which predecessor path fired. A mux uses that recorded choice to select the matching data value.

The single-use rule shapes how you read the IR. If an operation result appears to be needed by multiple successors, look for a `handshake.fork`. If it has no meaningful successor, look for a `handshake.sink`. If the lowering has temporarily removed those operations, `handshake-materialize-forks-sinks` can insert them again before lowerings that require explicit fanout and discard points.

Buffers are also part of the semantic story, not just an optimization detail. A `handshake.buffer` can break cycles, hold values, and affect throughput. Buffer placement can change whether a cyclic dataflow graph is implementable and how well it pipelines.

Memory is modeled as request and response ports. Loads and stores talk to `handshake.memory` or `handshake.extmemory` operations. This is different from a normal `memref.load` or `memref.store`: the address, data, and control dependencies are explicit tokens.

## Operation reference

::: {.op-index dialect="handshake"}
:::

| Operation | What It Means |
| --- | --- |
| `handshake.func` | Defines a handshaked function with a graph region. Its body is a dominance-free dataflow graph. The form required by hardware lowering has one use per value. |
| `handshake.return` | Terminates a `handshake.func`. It returns data results and includes the control-only exit of the function's token network. |
| `handshake.instance` | Instantiates or calls another Handshake function. Different instances of the same function have distinct state. The last operand and last result are control tokens. |
| `handshake.esi_instance` | Instantiates a Handshake circuit from outside a Handshake design using ESI channels, plus clock and reset. This is a boundary operation for integrating Handshake with ESI-based systems. |
| `handshake.buffer` | Inserts storage into a token path. It has a positive slot count and is either `seq` or `fifo`. Sequential buffers may have reset initialization values. |
| `handshake.fork` | Eagerly replicates one input token to multiple outputs. Each output can proceed as its successor becomes available. |
| `handshake.lazy_fork` | Replicates one input token to multiple outputs only when all successors are available. This is useful when the consumers must stay synchronized. |
| `handshake.merge` | Nondeterministically forwards one available input to one output. It represents a merge point where any predecessor may provide the next token. |
| `handshake.mux` | Deterministically selects one data input using a select token, usually from `handshake.control_merge`. It is for control-plus-dataflow selection, not ordinary pure data selection. |
| `handshake.control_merge` | Merges control or data tokens and also produces the index of the chosen input. That index commonly drives a `handshake.mux`. |
| `handshake.br` | Unconditionally forwards a token to one successor. It is the Handshake form of a simple branch edge. |
| `handshake.cond_br` | Forwards a data token to either the true or false output according to an `i1` condition token. |
| `handshake.sink` | Consumes and discards a token. It makes intentionally unused values explicit in the dataflow graph. |
| `handshake.source` | Produces a continuously valid token that a successor can consume. It is often used to seed control or constants. |
| `handshake.never` | Produces a disconnected source that never asserts valid. It represents a path that never fires. |
| `handshake.constant` | Emits a constant value when triggered by a control token. The constant is not just globally present; it participates in the handshaked network. |
| `handshake.memory` | Represents an independent flat memory or memory region. It receives load and store requests and returns loaded data plus completion tokens. |
| `handshake.extmemory` | Wraps a memref argument to a Handshake function as an external memory interface. Lowering can turn it into explicit load and store ports. |
| `handshake.load` | Sends address and control request tokens to a memory operation, then forwards returned data to its successor. |
| `handshake.store` | Sends store data, address, and control request tokens to a memory operation. |
| `handshake.join` | Waits for all inputs and produces one control-only output. It is the basic synchronization operation. |
| `handshake.sync` | Synchronizes an arbitrary set of inputs and forwards the same typed values after all are ready. |
| `handshake.unpack` | Splits a tuple token into separate element tokens. Its outputs can move onward as successors become ready. |
| `handshake.pack` | Builds a tuple token from separate inputs. Like a join, it waits until all tuple elements are ready. |

## Transformations and conversions

| Pass | Role |
| --- | --- |
| `lower-cf-to-handshake` | Lowers `func` and control-flow IR into Handshake. It exposes branches, merges, muxes, memory requests, and dataflow-style control. Options include `source-constants` and `disable-task-pipelining`. |
| `handshake-remove-block-structure` | Removes block structure from Handshake IR after control-flow lowering, producing a flatter dataflow form. |
| `handshake-materialize-forks-sinks` | Inserts explicit forks and sinks so every value has exactly one use. This is often needed before hardware lowering. |
| `handshake-dematerialize-forks-sinks` | Removes explicit forks and sinks when a pass wants a less materialized graph. |
| `handshake-insert-buffers` | Inserts buffers, commonly to break graph cycles. It supports strategies such as `cycles`, `allFIFO`, and `all`, with configurable `buffer-size`. |
| `handshake-remove-buffers` | Removes buffers from Handshake functions, useful for cleanup or experiments. |
| `handshake-lock-functions` | Adds a locking mechanism so only one control token can be active in a function at a time. |
| `handshake-legalize-memrefs` | Lowers selected memref operations into a form suitable for `lower-cf-to-handshake`. |
| `handshake-split-merges` | Decomposes merge and control-merge operations with more than two inputs into two-input merge structures plus support logic. |
| `handshake-add-ids` | Assigns per-operation IDs inside a `handshake.func` so later lowered IR can be mapped back to Handshake operations. |
| `handshake-print-dot` | Prints a DOT graph for the top-level Handshake function, with called functions shown as subgraphs. |
| `handshake-op-count` | Counts operation resources in Handshake functions. This is useful for quick design-size inspection. |
| `handshake-lower-extmem-to-hw` | Lowers `handshake.extmemory` and memref inputs to explicit hardware memory ports. The `wrap-esi` option can create an ESI wrapper. |
| `lower-handshake-to-hw` | Lowers Handshake to CIRCT `hw`, `esi`, `comb`, and `seq` operations. This is the main route toward concrete hardware IR. |
| `lower-handshake-to-dc` | Lowers Handshake to the CIRCT `dc` dialect. At the time of the source inspected here, `handshake.func` is converted into `hw.module` as a container because DC has no generic graph-function container. |

## Typical Lowering Flow

A common path starts with ordinary MLIR function and control-flow IR. Before conversion, memory operations may be prepared with `handshake-legalize-memrefs`. Then `lower-cf-to-handshake` creates `handshake.func`, branches, merges, muxes, loads, stores, and memory interfaces.

After that, the graph is normalized. `handshake-remove-block-structure` removes leftover block structure. `handshake-materialize-forks-sinks` makes fanout and discards explicit. `handshake-split-merges` can simplify large merges into smaller pieces. `handshake-insert-buffers` can make cyclic graphs implementable and tune dataflow timing.

For hardware generation, `lower-handshake-to-hw` lowers to `hw`, `esi`, `comb`, and `seq`. This step cares about the structural details that the earlier passes prepared. In particular, explicit fork and sink materialization helps satisfy the one-use form expected by the lowering.

For dataflow-channel experimentation, `lower-handshake-to-dc` sends the design into CIRCT `dc`. This can be useful when you want to study dataflow communication separately from immediate RTL emission.

## Add capacity deliberately

```bash
circt-opt explicit.mlir \
  --handshake-insert-buffers='strategy=all buffer-size=2'
```

For this experiment the pass inserts two-slot sequential buffers,
including on the branches of the fork. Find the two uses of its
results again. Both now enter buffers before their arithmetic consumers.
Buffering can allow an upstream producer to hand off an item before
the final consumer accepts it, at a cost in state and possibly latency.
Adding buffers everywhere is a diagnostic experiment, not a throughput
guarantee. A cyclic graph may also require a specific initial token.

When testing the circuit, record **accepted transactions**, not every
cycle in which valid is high. Send `(5, 3)` twice and then `(2, 1)`.
The expected result sequence is `13, 13, 1`. Stall the output during
the first result. Counting each displayed 13 as a transfer can hide
both duplication and loss; advance the scoreboard only on acceptance.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Handshake/Handshake.td)
- [Explicit forks and sinks](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Handshake/materialize.mlir)
- [Fork implementation in hardware](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/HandshakeToHW/test_fork.mlir)
- [Buffer placement strategies](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Handshake/insert-buffer-all.mlir)
- [Why cyclic graphs need separate treatment](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Handshake/insert-buffer-cycles.mlir)
