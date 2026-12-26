# CIRCT `chirrtl` Dialect

You can describe a four-entry memory by saying "read the element at
this address" and "when write is asserted, store these eight bits."
A concrete memory interface needs more detail: how many ports, which
direction each port carries data, what drives each enable, and when
the read data is valid. The `chirrtl` dialect keeps the first description
around long enough for CIRCT to infer the second.

This is a temporary layer inside the [FIRRTL](circt-firrtl.md) flow.
Its five operations are enough to describe behavioral memories and
their accesses. If you already have a `firrtl.mem` with explicit ports,
you are looking at the result of this decision or at an input that
already specified it.

## Infer two different ports on one memory

In [store.fir](../examples/circt/store.fir) the memory has four
locations, each storing eight bits. Two bits suffice to select a
location. Both port declarations say `infer`.

```text
FIRRTL version 4.0.0
circuit Store:
  public module Store:
    input clk : Clock
    input addr : UInt<2>
    input data : UInt<8>
    input write : UInt<1>
    output q : UInt<8>

    smem cells : UInt<8>[4], undefined
    node ra = addr
    infer mport rd = cells[ra], clk
    connect q, rd
    when write:
      infer mport wr = cells[addr], clk
      connect wr, data
```

Ignore the port names for a moment. In `connect q, rd`, the port supplies
the value. In `connect wr, data`, the port is the destination. The uses
tell you the directions even if you rename both ports. The write is
conditional; the read address node is defined outside the conditional.
Keep that node in the first experiment.

```bash
firtool examples/circt/store.fir --parse-only -o ports.mlir
circt-opt ports.mlir \
  --pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-lower-chirrtl)))' \
  -o explicit.mlir
firtool examples/circt/store.fir --ir-fir -o normalized.mlir
```

The middle command nests the pass under `firrtl.circuit` and then
`firrtl.module`. Giving a module-level pass to a driver at the wrong
level can leave the input unchanged. Verify the **postcondition**:
`chirrtl.seqmem` and both `chirrtl.memoryport` declarations should have
given way to one `firrtl.mem` with two port bundles.

| File | Evidence to look for |
|---|---|
| `ports.mlir` | A four-entry `!chirrtl.cmemory`. Each port produces data and a separate access handle. |
| `explicit.mlir` | Port names `rd` and `wr`, read and write latencies of 1, and subfields for each port. The write data and mask are driven in the conditional. |
| `normalized.mlir` | The write enable is connected to the input `write`. The read is enabled independently. |

The read port's data field points **out** of the memory, while the
write port's data field points **in**. A write mask is separate from the
address. It says which parts of the selected element are written. A
single byte treated as one element only needs a single mask bit here.

## Predict a trace without relying on a collision

At a rising edge, request a write of 42 to location 2. The circuit
simultaneously addresses location 2 on the read side. The memory is
declared `undefined` for read-under-write. Do not assert either the
old or the new byte for that read. At the next opportunity turn off
the write and request location 2 again. Check 42 on the response to
**that** read, respecting the one-cycle read latency.

For a controlled change, replace `smem cells : UInt<8>[4], undefined`
with `cmem cells : UInt<8>[4]`. In the lowered memory, read latency
becomes 0 and write latency remains 1. The address and data widths
are unchanged. A testbench aligned to the old read latency can now
compare the correct data to the wrong request.

## Core concepts

### Behavioral Memories

The main CHIRRTL type is `!chirrtl.cmemory<element-type, element-count>`.

It represents a behavioral memory with an element type and depth, but without
fixed ports. For example:

```mlir
!chirrtl.cmemory<uint<32>, 16>
!chirrtl.cmemory<bundle<a : uint<1>>, 16>
```

The element type is a FIRRTL base type. The element count is the memory depth.

### Memory Ports

The second CHIRRTL type is `!chirrtl.cmemoryport`.

It represents a declared port on a CHIRRTL memory. A port has a data result and
a port-token result. The data result is used by ordinary FIRRTL operations.
The token result is passed to `chirrtl.memoryport.access` to define address,
clock, and enable behavior.

### Port Kind Inference

`chirrtl.memoryport` has a declared direction attribute, but the lowering pass
also inspects uses of the port data.

The port can become:

- `Read`, if the data is only read;
- `Write`, if the data is only written;
- `ReadWrite`, if the data is both read and written;
- deleted, if the port is unused and has no meaningful inferred direction.

Read the uses before assigning a direction to an inferred port.

### Combinational and Sequential Memories

CHIRRTL distinguishes:

- combinational memory, created by `chirrtl.combmem`;
- sequential memory, created by `chirrtl.seqmem`.

Combinational memories have read latency `0` and write latency `1`.
Sequential memories have both read latency and write latency `1`.

Sequential memories also carry FIRRTL read-under-write behavior, represented
by the `RUWBehavior` attribute.

### Enable Inference

The lowering pass wires memory enables when it creates FIRRTL memory ports.
Most port kinds are enabled at the port access point.

Sequential read ports are trickier. The pass may infer enable points from the
operation that defines the address:

- if the address is a wire or register, enable is associated with valid drives
  to that address;
- if the address is a node, enable is placed at the node;
- otherwise, the pass may fail to infer an enable and warn that the port is
  never enabled.

This behavior is one reason CHIRRTL is a temporary dialect. It captures source
intent until the compiler can make these port and enable decisions.

## Types

| Type | Meaning |
| --- | --- |
| `!chirrtl.cmemory<element, depth>` | Behavioral memory with FIRRTL element type and fixed depth. |
| `!chirrtl.cmemoryport` | Token-like handle for a declared memory port. |

## Operations

::: {.op-index dialect="chirrtl"}
:::

The CHIRRTL dialect currently defines five operations:

| Operation | Purpose |
| --- | --- |
| `chirrtl.combmem` | Define a behavioral combinational memory. |
| `chirrtl.seqmem` | Define a behavioral sequential memory. |
| `chirrtl.memoryport` | Declare a port on a CHIRRTL memory. |
| `chirrtl.memoryport.access` | Provide address and clock for a memory port access. |
| `chirrtl.debugport` | Declare a debug observation port on a CHIRRTL memory. |

### `chirrtl.combmem`

`chirrtl.combmem` defines a combinational behavioral memory.

It produces a `!chirrtl.cmemory` value. A combinational memory has read latency
`0` and write latency `1`. It may carry a name, name-kind, annotations, an
inner symbol, an initialization attribute, and a prefix.

Example shape:

```mlir
%mem = chirrtl.combmem : !chirrtl.cmemory<uint<8>, 256>
```

Use this operation when reads are intended to be combinational before memory
lowering determines concrete ports.

### `chirrtl.seqmem`

`chirrtl.seqmem` defines a sequential behavioral memory.

It also produces a `!chirrtl.cmemory`, but it models a memory whose reads and
writes both have latency `1`. It carries read-under-write behavior, because
sequential memory semantics depend on what happens when the same address is
read and written in the same cycle.

Example shape:

```mlir
%mem = chirrtl.seqmem Undefined : !chirrtl.cmemory<uint<8>, 256>
```

Use it when a memory should be treated as a clocked memory rather than a
combinational lookup.

### `chirrtl.memoryport`

`chirrtl.memoryport` declares a port on a `chirrtl.combmem` or
`chirrtl.seqmem`.

It takes a `!chirrtl.cmemory` and returns two values:

- the port data value, whose type is the memory element type;
- a `!chirrtl.cmemoryport` handle used by `chirrtl.memoryport.access`.

The operation also has a direction such as `Read`, `Write`, `ReadWrite`, or
`Infer`. If the direction is `Infer`, the lowering pass decides the final kind
from uses of the data value.

Example shape:

```mlir
%data, %port = chirrtl.memoryport Infer %mem {name = "p0"}
  : (!chirrtl.cmemory<uint<8>, 256>)
    -> (!firrtl.uint<8>, !chirrtl.cmemoryport)
```

### `chirrtl.memoryport.access`

`chirrtl.memoryport.access` enables a declared memory port at a particular
address and clock.

It takes:

- the `!chirrtl.cmemoryport` handle;
- a FIRRTL integer index;
- a FIRRTL clock.

Example shape:

```mlir
chirrtl.memoryport.access %port[%addr], %clock
  : !chirrtl.cmemoryport, !firrtl.uint<8>, !firrtl.clock
```

The operation does not itself read or write data. Instead, it supplies the
access metadata that the lowering pass uses to wire the generated FIRRTL memory
port's `addr`, `en`, and `clk` fields.

### `chirrtl.debugport`

`chirrtl.debugport` declares a debug memory port.

It takes a CHIRRTL memory and returns a FIRRTL reference type. In lowering, it
becomes a debug port on the generated FIRRTL memory. Use it for observation and
debugging paths rather than normal read/write hardware behavior.

## Transformations and conversions

### `firrtl-lower-chirrtl`

This is the key CHIRRTL pass.

It runs on `firrtl.module` operations. It finds `chirrtl.combmem` and
`chirrtl.seqmem` operations, collects their `chirrtl.memoryport` and
`chirrtl.debugport` users, infers port kinds, and creates standard FIRRTL
memory operations.

Important rewrite behavior:

- portless memories are deleted;
- unused ports are deleted;
- CHIRRTL memory ports are sorted by name before the FIRRTL memory is created;
- combinational memories become FIRRTL memories with read latency `0` and
  write latency `1`;
- sequential memories become FIRRTL memories with read latency `1` and write
  latency `1`;
- read ports produce FIRRTL `data` fields;
- write ports produce FIRRTL `data` and `mask` fields;
- read-write ports produce FIRRTL `rdata`, `wmode`, `wdata`, and `wmask`
  fields;
- debug ports become debug memory ports;
- annotations, inner symbols, prefixes, names, and memory initialization
  attributes are preserved where applicable.

This pass is a conversion from CHIRRTL to FIRRTL. After it succeeds, the
CHIRRTL memory operations should be gone.

### Port Use Rewriting

While lowering, the pass tracks how port data values are used.

If a use writes to the port data, it rewrites the destination to the generated
FIRRTL write-data field and drives the appropriate mask. If the port is
read-write, it also drives write mode.

If a use reads from the port data, it rewrites the source to the generated
FIRRTL read-data field.

For aggregate element access, such as `firrtl.subfield`, `firrtl.subindex`, or
`firrtl.subaccess`, the pass may clone the access operation so reads go through
read-data paths and writes go through write-data/mask paths.

### Related Memory Passes

These are not CHIRRTL dialect passes, but they commonly appear after CHIRRTL
has been lowered:

- `firrtl-flatten-memory`: flattens aggregate memory element types to UInt and
  inserts bitcasts around accesses;
- `firrtl-lower-memory`: lowers FIRRTL memory operations to generated modules;
- `firrtl-add-seqmem-ports`: adds extra ports to lowered memory modules when
  annotations request it;
- `lower-firrtl-to-hw` / FIRRTLToHW conversion: eventually lowers FIRRTL structures
  toward CIRCT HW and SV.

These passes consume the explicit memory structure produced by CHIRRTL lowering.

## A node that looks redundant

Remove `node ra = addr` from a scratch copy and use `cells[addr]`
directly in the read declaration. Run the first two steps again.
This version of the pass warns `memory port is never enabled`.
The address bits are identical. Why did changing the expression
change the enable?

For this sequential read-only port the implementation uses the
**definition of the address** to infer where it should assert the
enable. For a named node it can attach the enable at the node.
For a wire or register it looks for non-invalid drivers. A module
input is a block argument with no defining operation in the body.
In this case the pass does not find the enable point.

This is a specific inference rule, not a general hardware requirement
that an input address pass through a buffer. It is also an example of
why a seemingly harmless cleanup can be wrong **before** lowering.
Compare the generated enable connections, not just the expression
feeding `addr`. Once the enable has been made explicit, subsequent
simplification need not reconstruct that source-level information.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/FIRRTL/CHIRRTL.td)
- [How sequential read enables are inferred](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Dialect/FIRRTL/Transforms/LowerCHIRRTL.cpp#L445)
- [Why node and wire cleanup must respect enable inference](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/firtool/chirrtl.fir)
- [Port direction and access lowering](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/FIRRTL/lower-chirrtl.mlir)
- [Malformed memory accesses](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/FIRRTL/lower-chirrtl-errors.mlir)
