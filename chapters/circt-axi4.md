# CIRCT `axi4` Dialect

A processor can issue four reads before the first response comes
back. A peripheral can handle one read at a time. Both have a
64-bit data bus. Can we connect them?

Matching widths answer only one part of the question. We also
need to know what addresses the processor may use, what transfers
the peripheral accepts, how many requests may be in flight and
whether both sides use the same clock. The `axi4` dialect lets us
ask these questions about a **network of endpoints** before their
implementations exist.

Use [ESI](circt-esi.md) to describe a message channel. Use `axi4`
when the relation between read and write requests, responses,
address ranges and endpoint capabilities is itself the subject of
the design. One port here represents several coordinated channels,
not one enormous payload.

## Describe one connection

In [link.mlir](../examples/circt/link.mlir) the *manager* issues
requests and the *subordinate* serves them. Both are abstract:
there is no processor implementation, memory array or test traffic.
The second clock is for an experiment below.

```mlir
!bus = !axi4.port<
  addr_width = 32, data_width = 64,
  write_id_width = 4, read_id_width = 4, user_width = 0,
  windows = <<base = 0x0, last = 0xfff,
              burst_specs = <<fixed, len = 4>>>>,
  outstanding_writes = 4, outstanding_reads = 4>

hw.module @Link(in %clk: !seq.clock, in %other: !seq.clock,
                in %rst_n: i1) {
  %bus = axi4.abstract_manager %clk, %rst_n : !bus
  axi4.abstract_subordinate %clk, %rst_n, %bus
      concurrent_writes 4 concurrent_reads 4 : !bus
}
```

`!bus` is a type alias. `%bus` is the value produced by a specific
manager. Changing the alias changes the contract for both endpoints;
changing which value feeds the subordinate changes the wiring.

| Field | How to read this instance |
|:--|:--|
| `addr_width = 32` | An address contains 32 bits. This alone says nothing about which addresses are serviced. |
| `base` through `last` | The inclusive interval `0x0000` through `0x0fff` contains 4,096 byte addresses. `0x1000` is outside. |
| `data_width = 64` | A full-width beat transfers eight bytes. |
| `fixed, len = 4` | Fixed-address bursts of up to four beats. Four full beats move 32 bytes of data, repeatedly using the same address. |
| `read_id_width = 4` | There are 16 possible read ID bit patterns. |
| `outstanding_reads = 4` | The port describes up to four reads awaiting completion. This is a request count, not a burst length. |
| `concurrent_reads 4` | This particular subordinate says it can handle four reads concurrently. |

The two fours in the last rows describe different participants.
That distinction lets a compiler flag a bottleneck without treating
it as an impossible type.

## Try three changes, one at a time

```bash
circt-opt examples/circt/link.mlir --verify-axi4-networks -o /dev/null
```

The original passes without a diagnostic. Make each change in a
scratch copy of the original and repeat the command.

1. **Reduce `concurrent_reads` to 1.** The network pass warns that
   the endpoint can handle fewer reads than the port may have
   outstanding. A slower device may apply backpressure. The warning
   is a performance question, not evidence that data has been lost.
2. **Reduce `read_id_width` to 1.** The type verifier rejects four
   outstanding reads with only two available ID values. This is a
   constraint of this dialect's model. It fails even without the
   optional network pass.
3. **Change the subordinate's clock to `%other`.** The types still
   match. The network verifier reports a clock-domain mismatch and
   points back to the connected manager. A width check cannot
   establish that a signal is sampled in the right domain.

The third case is a reason to investigate the actual clock
relationship, not to rename a clock until the diagnostic disappears.
Conversely, a clean static check does not prove a future hardware
implementation handles every transfer correctly.

## Grow the network

Do not pass the same port to two responding devices. For a manager
covering `0x0000` through `0x1fff`, a crossbar could route the lower
4 KiB to one device and the upper 4 KiB to another. The boundary
addresses `0x0fff` and `0x1000` should each have exactly one
destination. If the second range starts at `0x1001`, one address has
no destination. If it starts at `0x0fff`, that address has two.
`axi4.xbar` also needs the destination to support the burst kinds
and lengths the manager can issue there.

The two channel-structure operations connect the port model to
hardware-level signals. AW carries write addresses, W write data,
B write responses, AR read addresses and R read data and responses.
There are ready signals going against each payload direction.
`axi4.channel_structs_to_port` and `axi4.port_to_channel_structs`
represent opposite sides of that boundary.

## What works in this revision

`axi4.cut` describes adding a register boundary in each direction.
`axi4.cdc` describes a clock-domain crossing, not a reset crossing.
For example, this replacement for the direct connection parses:

```mlir
%crossed = axi4.cdc from %clk to %other, %rst_n, %bus : !bus
axi4.abstract_subordinate %other, %rst_n, %crossed
    concurrent_writes 4 concurrent_reads 4 : !bus
```

The network pass in this revision does **not** handle `axi4.cdc`
or `axi4.cut` in its clock-domain analysis. It reports an unsupported
operation for this replacement. The registered `--lower-axi4-to-hw`
pass also reports that lowering is not yet implemented, even on the
original module. Use this revision for describing networks and
checking the supported subset, not for generating interconnect RTL.

## Operation reference

::: {.op-index dialect="axi4"}
:::

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/AXI4/AXI4.td)
- [Widths and outstanding request limits](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/AXI4/AXI4Types.td)
- [Burst sets and windows](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/AXI4/AXI4Attributes.td)
- [Endpoints, bridges and crossbar semantics](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/AXI4/AXI4Ops.td)
- [Legal networks, warnings and errors](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/AXI4/verify-networks.mlir)
- [Which operations the domain check recognizes](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Dialect/AXI4/Transforms/VerifyAXI4Networks.cpp)
- [Current status of hardware conversion](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/AXI4ToHW/errors.mlir)
