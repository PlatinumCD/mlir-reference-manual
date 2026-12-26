# CIRCT `dc` Dialect

One sensor reading goes to a display and a recorder. The display
accepts it immediately. The recorder is stalled. On the next edge
the display is still ready. **What prevents it from displaying the
same sample twice?**

Duplicating the eight data wires is easy. Duplicating the
*transaction* is different: each receiver must accept it exactly
once. CIRCT's DC dialect separates the event (a token) from the
bits attached to the event (the payload). That lets the compiler
rewrite synchronization without cloning the entire data path.

## Use one value twice

[fork.mlir](../examples/circt/fork.mlir) is deliberately short.
There is no explicit register, comparison or arithmetic.

```mlir
hw.module @Split(in %clk: !seq.clock {dc.clock}, in %rst: i1 {dc.reset},
                 in %v: !dc.value<i8>,
                 out first: !dc.value<i8>, out second: !dc.value<i8>) {
  hw.output %v, %v : !dc.value<i8>, !dc.value<i8>
}
```

In DC, using `%v` twice means both outputs must get each transaction.
In [ESI](circt-esi.md), an ordinary ready/valid channel result
cannot simply be consumed twice. We need to make the distribution
policy explicit before moving between those representations.

```bash
circt-opt examples/circt/fork.mlir --dc-materialize-forks-sinks \
  -o forked.mlir
```

The module body now has this shape:

```mlir
%t, %data = dc.unpack %v : !dc.value<i8>
%copies:2 = dc.fork [2] %t
%a = dc.pack %copies#0, %data : i8
%b = dc.pack %copies#1, %data : i8
hw.output %a, %b : !dc.value<i8>, !dc.value<i8>
```

Only the token forks. Both pack operations can refer to the same
`i8` payload because sampling an ordinary wire does not consume it.
The two token results express separate obligations. A `dc.join`
would solve the opposite problem: wait for **all** required input
events before producing one new event.

## Find the two bits of state

```bash
circt-opt forked.mlir --lower-dc-to-hw --lower-esi-ports \
  --lower-esi-to-hw --canonicalize -o fork-hw.mlir
```

Look for two `seq.compreg` operations called `emitted_0` and
`emitted_1`. Each remembers whether its receiver already took the
current transaction. Neither stores the eight-bit payload. The
sender is responsible for keeping that payload stable until the
fork finishes. This is why we identified the clock and reset
arguments, even though the original module body was just `hw.output`.

Read each row of this trace as one rising edge after reset. A
receiver takes a value only when its valid and ready bits are both
high. The sender may advance only when the fork accepts its input.

| Offered | First ready | Second ready | First takes | Second takes | Sender advances? |
|--:|--:|--:|:--|:--|:--|
| 42 | 1 | 0 | 42 | Nothing | No |
| 42 | 1 | 0 | Nothing | Nothing | No |
| 42 | 1 | 1 | Nothing | 42 | Yes |
| 7 | 1 | 1 | 7 | 7 | Yes |
| 9 | 0 | 1 | Nothing | 9 | No |
| 9 | 1 | 0 | 9 | Nothing | Yes |

On the second edge the first receiver is ready but its valid is
suppressed. On the last edge the sender can advance **even though
the second receiver is no longer ready**: its earlier acceptance
is remembered. Simply ANDing the two ready signals would miss that
case and could wait forever if the receivers alternate.

## Types

DC defines two custom types.

`!dc.token` represents a control value with handshaking semantics. It carries no payload data. It says that a control transaction exists.

`!dc.value<T>` represents a payload value of type `T` wrapped with token semantics. The inner value may be any type. This is how data joins the dynamic-control network.

All DC-typed values have latency-insensitive semantics and FIFO ordering. Thinking of them as channels is usually the right mental model. A channel may be buffered without changing the logical program behavior, and the order of transactions is preserved.

## Operation reference

::: {.op-index dialect="dc"}
:::

### Buffering, Forking, and Sinking

`dc.buffer` buffers a `!dc.token` or `!dc.value<T>` channel. The operation has a size attribute and optional initial values. The dialect itself does not define the exact implementation as cycles, stages, or storage cells; lowering decides how a buffer becomes hardware or another protocol.

`dc.fork` splits one incoming token into multiple outgoing tokens. DC values have implicit fork semantics by default, so this operation is only required when a lowering or analysis wants explicit one-use structure.

`dc.sink` consumes and discards an incoming token. Like forks, sinks are implicit at the semantic level but can be materialized for lowerings that require every DC value to have exactly one consumer.

`dc.source` always produces a token. It is useful for introducing a control source into a graph.

### Synchronization and Routing

`dc.join` synchronizes multiple incoming tokens and emits one outgoing token. It is commutative and has canonicalization support. In a dataflow graph, a join says that several control events must all be ready before the next event proceeds.

`dc.branch` takes a `!dc.value<i1>` condition and emits either a true token or a false token. Only the selected output transacts.

`dc.select` is the inverse shape: it takes a `!dc.value<i1>` condition plus true and false input tokens, then propagates the selected input token to one output token.

`dc.merge` deterministically selects one of two incoming tokens and emits a `!dc.value<i1>` saying which input was selected. If both tokens are ready at the same time, the first input has priority. This deterministic behavior is important because DC intentionally does not lower nondeterministic Handshake merge behavior.

### Packing and Unpacking Data

`dc.pack` combines a `!dc.token` with a regular data value and produces a `!dc.value<T>`. This is common when a data-dependent control decision needs a condition value, such as producing a `!dc.value<i1>` for `dc.branch` or `dc.select`.

`dc.unpack` splits a `!dc.value<T>` into a `!dc.token` and the regular payload value `T`. This is how data-side operations can operate on the payload while control remains explicit.

The pack/unpack pair is the main way DC keeps data and control separate without losing their relationship.

### ESI Boundary Operations

`dc.to_esi` converts a DC-typed value to an ESI channel. `dc.from_esi` converts an ESI channel back to a DC-typed value.

These operations mark the boundary between the abstract DC control language and the ESI channel implementation used by CIRCT's hardware lowering path.

### Complete Op List

For reference, the exact DC operation names in this revision are:

## Transformations and conversions

`dc-materialize-forks-sinks` inserts explicit `dc.fork` and `dc.sink` operations so that all DC-typed values have exactly one use. For a `!dc.value<T>`, the implementation unpacks the value, forks or sinks the token, and repacks the payload with the forked token where needed. This is useful for lowerings that want an explicit one-consumer discipline.

`dc-dematerialize-forks-sinks` removes explicit `dc.fork` and `dc.sink` operations. Fork results are replaced by the fork input, and sinks are erased. This is useful before canonicalization because DC's semantic model already allows values to be used multiple times or not at all.

`dc-print-dot` prints a `.dot` graph for a DC module. It emits graph nodes for DC operations and selected `comb` operations, and it can show called functions as subgraphs. This is an analysis/debugging pass rather than a lowering pass.

`lower-handshake-to-dc` lowers Handshake IR into DC. A `handshake.func` is currently converted into an `hw.module` because DC does not define its own graph-function container. The lowering converts Handshake dataflow constructs into DC control operations plus ordinary data operations. For example, Handshake conditional branch behavior becomes unpacking data and condition channels, joining tokens, packing a condition, branching control, and repacking data with the selected branch tokens. Nondeterministic Handshake operations are not generally representable because DC is deterministic.

`lower-dc-to-hw` lowers DC to ESI, HW, Comb, and Seq operations. DC values are converted into ESI channels. `!dc.value<T>` becomes an ESI channel carrying the hardware-compatible form of `T`, and `!dc.token` becomes a zero-width ESI channel. When the IR contains clocked operations such as buffers or forks, the parent function-like operation must provide clock and reset arguments marked with `dc.clock` and `dc.reset`.

The Kanagawa pipeline also has `kanagawa-convert-handshake-to-dc` for dataflow methods.

## Run the stalled transaction

```bash
firtool fork-hw.mlir --format=mlir --verilog --strip-debug-info \
  --lowering-options=svVarDeclStyle=logic -o Split.sv
iverilog -g2012 -s tb -o fork-sim Split.sv examples/circt/fork-tb.sv
vvp fork-sim
```

The [testbench](../examples/circt/fork-tb.sv) checks each transfer
before updating the registers. Both consumers get 42, 7 and 9
exactly once. As a diagnostic exercise, remove just the `{dc.clock}`
attribute from a scratch copy and repeat the two conversion commands.
The materialization still describes the correct token graph, but the
hardware lowering cannot place the fork's state. An argument named
`clk` is not a substitute for the marked argument.

The same separation appears when lowering [Handshake](circt-handshake.md).
If a computation appears twice, ask whether the data needs to be
computed twice or whether a single result merely has two delivery
obligations. That distinction determines where state belongs.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/DC/DC.td)
- [Implicit copies and unused values](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/DC/materialize-forks-sinks.mlir)
- [How tokens become channels and registers](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/DCToHW/basic.mlir)
- [From Handshake to control and data](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/HandshakeToDC/basic.mlir)
- [Local simplifications](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/DC/canonicalization.mlir)
