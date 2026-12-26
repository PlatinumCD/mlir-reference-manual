# CIRCT `esi` Dialect

A sender offers a byte. The receiver has nowhere to put it. If we
connect the two modules with just an `i8`, how does the sender know
whether to move on or keep offering the same byte?

The Elastic Silicon Interconnect (`esi`) dialect makes the **rules
for moving a value** part of the connection. A `ValidReady` channel
carries data and an indication that it is valid in one direction.
Permission to accept the data travels in the other direction.
A transfer takes place when both signals are asserted at the
sampling edge. A plain integer describes none of that.

This is useful when connecting independently developed hardware
blocks. You can route, group or buffer whole channels while the
compiler still knows which signals belong together. Once the
compiler splits the channel into ordinary ports, that relationship
is much harder to reconstruct.

## Increment a byte without losing a message

[increment.mlir](../examples/circt/increment.mlir) describes a
combinational adapter. It changes each payload by one, modulo 256.
It has no storage for a message the receiver refuses.

```mlir
hw.module @Increment(in %x: !esi.channel<i8, ValidReady>,
                     out y: !esi.channel<i8, ValidReady>) {
  %data, %valid = esi.unwrap.vr %x, %ready : !esi.channel<i8, ValidReady>
  %one = hw.constant 1 : i8
  %next = comb.add %data, %one : i8
  %out, %ready = esi.wrap.vr %next, %valid : !esi.channel<i8, ValidReady>
  hw.output %out : !esi.channel<i8, ValidReady>
}
```

Read it twice, in opposite directions.

1. Follow the payload forward. `esi.unwrap.vr` exposes the input
   data and validity. `comb.add` computes a new value. `esi.wrap.vr`
   puts that value back on a channel with the same validity.
2. Follow permission backwards. The receiver's readiness comes out
   of `esi.wrap.vr` as its **second result**, `%ready`. The input
   unwrap uses it to tell the sender whether to advance.

The use of `%ready` appears before its definition. The body of this
[HW module](circt-hw.md) is a graph of connected hardware, not a
sequence of instructions. There is no circular dependency in the
equations below: the environment supplies readiness independently.

```bash
circt-opt examples/circt/increment.mlir --verify-esi-connections \
  --lower-esi-ports --lower-esi-to-hw -o inc-hw.mlir
```

Trace the operands of `hw.output`. The two logical channels have
become six scalar ports. One of the **outputs** is `x_ready`, even
though `x` was the input channel.

```text
x_ready = y_ready
y       = (x + 1) mod 256
y_valid = x_valid
```

## Stall the receiver

| Edge | x | x_valid | y_ready | x_ready | y | Transfer? |
|--:|--:|--:|--:|--:|--:|:--|
| 1 | 41 | 1 | 0 | 0 | 42 | No |
| 2 | 41 | 1 | 0 | 0 | 42 | No |
| 3 | 41 | 1 | 1 | 1 | 42 | Yes |
| 4 | 255 | 1 | 1 | 1 | 0 | Yes |

At the first two edges, the adder has produced an answer, but the
receiver has not taken it. The sender holds the byte. Tying input
ready high would let the sender discard 41 at edge one while the
receiver still had not accepted 42. To accept early, **add storage**
and track its occupancy. Simply changing an enable wire cannot
provide that storage.

For this particular combinational adapter we can test all 256 bytes
and all four valid/ready combinations:

```bash
firtool inc-hw.mlir --format=mlir --verilog --strip-debug-info -o Increment.sv
iverilog -g2012 -s tb -o inc-sim Increment.sv examples/circt/increment-tb.sv
vvp inc-sim
```

The [testbench](../examples/circt/increment-tb.sv) checks both flow
control equations and the payload whenever valid. It intentionally
varies even stalled inputs to exercise the combinational function.
It does not test whether a real producer holds them stable over time.
Use a clocked [monitor](circt-sim.md) or [assertion](circt-verif.md)
for that separate obligation.

## Type Inventory

The ESI type system extends hardware types with communication and message-shaping types.

- `!esi.channel<T>` is a typed unidirectional message channel carrying `T`. It has a signaling mode: `ValidReady`, `FIFO`, or `ValidOnly`, and can carry a data-delay parameter.
- `!esi.bundle<[...]>` groups named channels with directions `to` and `from`. A common use is a request-response pair where one channel goes to the receiver and the other comes back.
- `!esi.list<T>` represents runtime-variable-sized data. In hardware, this is naturally sent over multiple cycles.
- `!esi.any` is a placeholder used in service declarations when the concrete type is selected later.
- `!esi.window<...>` is a data window. It describes how a large logical message is broken into frames.
- `!esi.window.frame<...>` declares a frame inside a data window.
- `!esi.window.field<...>` names a field included in a frame, optionally with an item count or bulk-transfer count width.

The most common type you will see is `!esi.channel<T>`. The others become important when a design has bidirectional service ports, variable-length messages, or wide payloads that should be moved over several cycles.

## Attribute Inventory

The main ESI attributes are:

- `#esi.appid<...>` identifies an application-relevant instance. AppIDs let later passes and software-facing metadata find meaningful components through hierarchy.
- `#esi.appid_path<...>` records a hierarchical path of AppID components rooted at a top symbol.
- `#esi.blob<...>` stores a binary blob, used for compressed manifest data.
- `#esi.null<...>` marks an unconnected channel value.

The channel type also uses enum-like values for signaling and direction. Channel signaling can be `ValidReady`, `FIFO`, or `ValidOnly`. Bundle channel direction can be `to` or `from`, where the direction is described from the perspective of the bundle sender or service.

## Operation reference

::: {.op-index dialect="esi"}
:::

### Channel Observation and Wrapping

`esi.wrap.vr` wraps raw data plus a valid bit into a valid-ready channel and returns the downstream ready signal.

`esi.unwrap.vr` unwraps a valid-ready channel with a supplied ready signal and returns raw data plus valid.

`esi.wrap.fifo` wraps raw data and an empty signal into a FIFO-signaled channel and returns a read-enable signal.

`esi.unwrap.fifo` unwraps a FIFO-signaled channel with a read-enable signal and returns raw data plus empty.

`esi.wrap.vo` wraps raw data and valid into a valid-only channel. Valid-only has no backpressure.

`esi.unwrap.vo` unwraps a valid-only channel and returns raw data plus valid.

`esi.snoop.vr` observes a channel's valid, ready, and data signals without becoming a channel consumer.

`esi.snoop.xact` observes transaction occurrence and data without becoming a channel consumer.

These operations are the boundary between abstract channel values and signal-level logic. Wraps and unwraps are also canonicalized when they meet directly.

### Buffers, FIFOs, and endpoints

`esi.buffer` is an abstract channel buffer. It says a connection should receive buffering or pipeline stages, optionally with a stage count and name.

`esi.stage` is a physical elastic pipeline stage. `lower-esi-to-physical` lowers `esi.buffer` into one or more `esi.stage` operations.

`esi.fifo` is a physical FIFO connecting ESI channels with FIFO-compatible behavior. The physical lowering turns it into a `seq.fifo` and wrapping logic.

`esi.cosim.to_host` and `esi.cosim.from_host` are co-simulation endpoints. They connect simulated hardware channels to an outside software process.

`esi.null` creates a channel that never produces messages.

### Bundles and Data Windows

`esi.bundle.pack` packs named channels into an `!esi.bundle`.

`esi.bundle.unpack` unpacks an `!esi.bundle` into its constituent channels.

`esi.window.wrap` wraps a lowered frame value into an ESI data window.

`esi.window.unwrap` unwraps a data window into the lowered frame representation.

Bundles are used for grouped interfaces such as request-response services. Windows are used when a logical payload should be transferred as multiple frames rather than one wide data value.

### Services

`esi.service.decl` declares a custom service interface at module scope.

`esi.service.port` declares a named service port inside `esi.service.decl`.

`esi.service.req` requests a connection to a service port. The result is a channel bundle for the client.

`esi.service.instance` instantiates a service implementation point. It may target a specific service symbol or act as a default implementation point.

`esi.service.impl_req` is the canonical implementation request produced by `esi-connect-services`. It gathers the surfaced client requests that must be implemented at a service instance.

`esi.service.impl_req.req` records one surfaced client request inside a service implementation request.

The beginner model is that clients emit `esi.service.req`, implementations emit `esi.service.instance`, and `esi-connect-services` rewrites the design so requests are gathered and routed to implementation points.

### Standard Services

`esi.mem.ram` declares a random-access memory service with read and write ports.

`esi.service.std.channel` declares a simple host-to-device or device-to-host channel service.

`esi.service.std.func` declares a function-call-style service exposed by a hardware client to software.

`esi.service.std.call` declares a service against which hardware can call into software.

`esi.service.std.mmio` declares an MMIO-backed service expected to be implemented by a board support package.

`esi.service.std.hostmem` declares host-memory read/write service ports, useful for DMA-like access.

`esi.service.std.telemetry` declares a telemetry reporting service.

These are built-in service declarations. They do not make the hardware implementation by themselves; they define the typed service contract that later code or BSP-specific generators can implement.

### Pure Modules

`esi.pure_module` describes an ESI-only module with no ordinary top-level ports. Its non-local interaction is expected to happen through services.

`esi.pure_module.input` creates an input that becomes an HW module input when the pure module is lowered.

`esi.pure_module.output` creates an output that becomes an HW module output when the pure module is lowered.

`esi.pure_module.param` creates a parameter that becomes an HW module parameter during lowering.

Pure modules are useful for service-generated modules and simulation-oriented designs where the external top-level wiring is supplied later.

### Manifest and Metadata

`esi.manifest.req` records an original service request for software-visible metadata.

`esi.manifest.service_impl` records a service implementation and details needed to connect to it.

`esi.manifest.impl_conn` records per-client connection details under a service implementation record.

`esi.manifest.hier_root` is the root of an AppID instance hierarchy.

`esi.manifest.hier_node` is a node in that AppID hierarchy.

`esi.manifest.constants` stores constant values associated with a symbol.

`esi.manifest.sym` stores optional symbol metadata such as name, repository, commit, version, and summary.

`esi.manifest.compressed` stores the zlib-compressed JSON manifest as a blob.

The manifest operations are how the hardware-side design communicates its shape and access points to software tools.

## Transformations and conversions

ESI lowering is staged because communication abstractions need different decisions at different times.

`verify-esi-connections` checks that channel and bundle values obey the single-consumer rules. Bundles must have exactly one use; channels are verified through channel-type rules.

`esi-connect-services` connects service requests to service providers. It converts `esi.service.req` into implementation connection requests, surfaces those requests through hierarchy, records `esi.manifest.req`, and replaces service instances with `esi.service.impl_req`.

`esi-appid-hier` builds an AppID hierarchy rooted at a chosen top module. It uses AppID paths and clones manifest data into `esi.manifest.hier_root` and `esi.manifest.hier_node` structure.

`esi-build-manifest` builds a JSON-style ESI system manifest. It serializes service declarations, service implementations, type information, channel bundles, AppIDs, symbols, windows, and other manifest data. The result can be stored as `esi.manifest.compressed`.

`esi-clean-metadata` erases service declarations and manifest metadata once that information is no longer needed in the hardware IR.

`lower-esi-bundles` lowers channel bundle ports into individual channel ports. It inserts `esi.bundle.pack` and `esi.bundle.unpack` during conversion, then canonicalizes them away.

`lower-esi-to-physical` lowers abstract ESI ops to physical ESI ops. In this implementation, it lowers `esi.buffer` into `esi.stage`, lowers `esi.fifo` toward `seq.fifo` plus wrappers, and lowers `esi.pure_module` into `hw.module`.

`lower-esi-ports` lowers ESI channel ports on HW modules and extern modules. Depending on the selected channel signaling, it explodes channel ports into valid-ready, FIFO or valid-only signals.

`lower-esi-types` lowers high-level ESI data types, especially data windows. It inserts `esi.window.wrap` and `esi.window.unwrap` materializations and rewrites types nested in structs, arrays, aliases, and ports.

`lower-esi-to-hw` lowers remaining physical ESI operations to HW/SV where possible. It handles pipeline stages, null sources, snoops, co-simulation endpoints, and manifest ROM-style lowering. It also verifies that channel-typed values are gone when they should be.

A typical flow verifies channels, connects services, builds metadata, lowers bundles and ports, lowers abstract physical choices, lowers ESI-specific types, and finally lowers to HW/SV.

## Why copying the channel is not a broadcast

Add a second output port with the same channel type, then return
`%out` twice. Run `--verify-esi-connections` **before** lowering
the ports. The operation result now has two consumers. Expect the
diagnostic `channels must have at most one consumer`.

If one consumer is ready and the other is not, who decides whether
the sender advances? A real broadcast needs an agreed policy for
delivery and possibly storage to remember which receivers have
already accepted. If all you need is a trace, use `esi.snoop.xact`.
It observes the transfer without creating another participant in
the handshake.

The verifier in this revision walks *operation results*. Passing it
is not a proof of correct timing, progress, or even every use of a
module block argument. For shared address spaces and multiple
requesters, the [AXI4](circt-axi4.md) chapter introduces a different
set of connection checks.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/ESI/ESI.td)
- [Channel, port and buffer lowering](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/ESI/lowering.mlir)
- [Exactly which connections the pass checks](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Dialect/ESI/Passes/ESIVerifyConnections.cpp)
- [Channels with no ready signal](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/ESI/valid-only.mlir)
- [Service declarations and requests](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/ESI/services.mlir)
- [Building host-visible metadata](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/ESI/manifest.mlir)
