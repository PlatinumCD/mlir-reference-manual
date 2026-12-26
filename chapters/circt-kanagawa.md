# CIRCT `kanagawa` Dialect

A hardware generator says “read the byte exposed by this instance.”
To print a Verilog connection, the compiler needs to know **which
instance**, **which member** of that instance, and **which value**
flows from it. Those are three different things. A string such as
`unit.data` hides the intermediate decisions.

The `kanagawa` dialect represents constructs used by the Kanagawa
hardware language. At one end it can describe classes and methods
whose computations still need scheduling. At the other it describes
containers, ports and paths that have not yet become the explicit
connections of an [HW module](circt-hw.md). Start at the latter end:
one constant is enough to see why the reference types exist.

## Resolve a member access

[source.mlir](../examples/circt/source.mlir) has two containers in
one design. `Source` provides the byte 42. `Top` exposes that same
byte as its own result.

```mlir
kanagawa.design @Board {
  kanagawa.container sym @Source {
    %port = kanagawa.port.output "data" sym @byte : i8
    %n = hw.constant 42 : i8
    kanagawa.port.write %port, %n : !kanagawa.portref<out i8>
  }
  kanagawa.container sym @Top top_level {
    %out = kanagawa.port.output "result" sym @result : i8
    %unit = kanagawa.container.instance @unit, <@Board::@Source>
    %ref = kanagawa.get_port %unit, @byte
        : !kanagawa.scoperef<@Board::@Source> -> !kanagawa.portref<out i8>
    %v = kanagawa.port.read %ref : !kanagawa.portref<out i8>
    kanagawa.port.write %out, %v : !kanagawa.portref<out i8>
  }
}
```

Trace the access from the consumer, not from the constant.

| Value | What it identifies | What you can do with it here |
|:--|:--|:--|
| `%unit` | One instance of `@Board::@Source` | Select a member. |
| `%ref` | That instance's output port `@byte` | Read the port. |
| `%v` | The eight-bit payload | Use it as data or drive another port. |
| `%out` | The enclosing container's result port | Write the payload to it. |

Both `%ref` and `%out` have an output-port reference type. Why do
we read one and write the other? Direction is stated from the
owning container's perspective. `Source` drives its own output,
which the parent reads. The parent in turn drives *its* output
for a consumer outside `Top`.

## Inspect the hardware boundary

```bash
kanagawatool examples/circt/source.mlir --lo --post-kanagawa-ir
kanagawatool examples/circt/source.mlir --lo --verilog -o Top.sv
iverilog -g2012 -s Top -t null Top.sv
```

The low-level driver first resolves the container structure.
The first command stops in time to see the new child and parent:

```mlir
hw.module @Board_Source(out data: i8) {
  %c = hw.constant 42 : i8
  hw.output %c : i8
}
hw.module @Top(out result: i8) {
  %v = hw.instance "unit" @Board_Source() -> (data: i8)
  hw.output %v : i8
}
```

The design name became part of the generated child name. The
top-level marker kept `Top` as the entry module. The explicit
read and write have disappeared; the instance result itself
carries the byte. In `Top.sv` the child assigns `8'h2A` and the
instance binds `.data(result)`. The last command checks that the
emitted hierarchy elaborates. It is not a timing simulation.

Try changing the quoted name `"data"` to `"score"` while leaving
`sym @byte` and `kanagawa.get_port %unit, @byte` unchanged.
The generated child now exports `score`. This shows why symbol
identity is useful even before a design gets large. The output
spelling changed, but the member access still selects the same
port.

## Types and attributes

`!kanagawa.scoperef` is a reference to a Kanagawa scope. It may be opaque or may carry an inner reference to a specific scope. Instances and paths produce scope references, and operations such as `kanagawa.get_port` and `kanagawa.get_var` use them to access members of a referenced scope.

`!kanagawa.portref<in T>` and `!kanagawa.portref<out T>` are references to Kanagawa ports. The direction says how the reference is intended to be used. A port reference is not the same thing as the payload value `T`; it is a handle that can later be read, written, tunneled, or lowered.

The `Direction` enum has `in` and `out` cases for port references and port definitions.

The `PathDirection` enum has `parent` and `child` cases for walking relative hierarchy paths.

`#kanagawa.step<...>` is the path-step attribute used by `kanagawa.path`. A path step records whether to move to a parent or child scope, the step type, and optionally the child symbol.

The dialect also defines several interfaces for named inner symbols, ports, scopes, static blocks, and method-like operations. These interfaces matter because many Kanagawa references are inner-symbol references rather than ordinary MLIR symbols.

## Operation reference

::: {.op-index dialect="kanagawa"}
:::

### Design, Classes, Instances, and Methods

`kanagawa.design` is the top-level Kanagawa design container. It is isolated, has a symbol name, contains an inner symbol table, and holds Kanagawa classes and low-level containers.

`kanagawa.class` models a Kanagawa class. A class can contain methods, member variables, ports, containers, and logic for member variables. It is a graph region and participates in CIRCT's instance graph as a module-like operation.

`kanagawa.instance` instantiates a Kanagawa class and returns a `!kanagawa.scoperef` to the instance. It carries an inner symbol for the instance name and an inner reference to the target class.

`kanagawa.method` is a function-like Kanagawa method with named arguments, unnamed results, and imperative control flow.

`kanagawa.method.df` is the dataflow form of a method. It has the same method-like interface as `kanagawa.method`, but its body is a graph region and control flow is expected to be represented with dataflow operations, especially during Handshake/DC lowering.

`kanagawa.return` terminates `kanagawa.method` and `kanagawa.method.df` bodies.

`kanagawa.call` dispatches a call to a Kanagawa method through an inner reference. It implements the MLIR call interface.

`kanagawa.var` defines a class member variable. Its type is a memref type, and it can represent a singleton or one-dimensional array of values.

`kanagawa.get_var` dereferences a member variable through a `!kanagawa.scoperef`.

### Static Blocks and Scheduling Markers

`kanagawa.sblock` defines a group of operations expected to be statically schedulable. It is not initially isolated from above, which makes construction easier.

`kanagawa.sblock.isolated` is the isolated form of `kanagawa.sblock`. Values used inside the block are passed as block arguments, and values produced by the block are passed as results.

`kanagawa.sblock.dc` is a DC-interfaced static block. Its inputs and outputs use `dc.value`-typed wrappers, and the block is isolated from above.

`kanagawa.sblock.return` terminates `kanagawa.sblock`, `kanagawa.sblock.isolated`, and `kanagawa.sblock.dc`.

`kanagawa.sblock.inline.begin` and `kanagawa.sblock.inline.end` are marker operations used while static blocks are temporarily inlined into method CFG form. They preserve the boundaries and attributes of a source `kanagawa.sblock` while passes such as mem2reg and SSA maximization operate on the method.

`kanagawa.pipeline.header` produces the hardware-like control values used to drive a scheduled pipeline: clock, reset, go, and stall. It is an intermediate operation used while static blocks are prepared for pipeline scheduling.

### Paths, Containers, Ports, and Wires

`kanagawa.path` describes a relative path through the instance hierarchy. It uses `#kanagawa.step` attributes to move to parent or child scopes and returns a `!kanagawa.scoperef` for the final scope.

`kanagawa.container` is the low-level Kanagawa module-like container. It describes logic nested within a class or design and is the operation that eventually converts to `hw.module`.

`kanagawa.container.instance` instantiates a `kanagawa.container` and returns a `!kanagawa.scoperef`.

`kanagawa.get_port` takes a scope reference and a port symbol and returns a `!kanagawa.portref`. The requested portref direction records how the caller intends to use the port: read from it or write to it. That requested direction is independent of the target port's declared direction, which is why tunneling and portref lowering need to inspect uses.

`kanagawa.port.input` declares an input port in a class or container and returns a port reference.

`kanagawa.port.output` declares an output port in a class or container and returns a port reference.

`kanagawa.wire.input` defines an input-style wire. It returns both a `!kanagawa.portref<in T>` and a value of type `T` representing the value to be written to the wire.

`kanagawa.wire.output` defines an output-style wire. It takes a value of type `T` and returns a `!kanagawa.portref<out T>` that can be read.

`kanagawa.port.read` reads the payload value from a port reference.

`kanagawa.port.write` writes a payload value to a port reference.

## Transformations and conversions

The passes work on two related problems: normalizing method bodies and resolving hardware connections.

`kanagawa-inline-sblocks` inlines `kanagawa.sblock` operations into MLIR blocks and `cf` operations. It preserves static-block metadata on the parent operation under `kanagawa.blockinfo`.

`kanagawa-reblock` reconstructs `kanagawa.sblock` operations from CFG blocks after the IR has been put into maximal SSA form. It expects calls to be isolated into their own basic blocks and turns statically schedulable regions back into explicit Kanagawa blocks.

`kanagawa-argify-blocks` converts values captured from outside a `kanagawa.sblock` into explicit block arguments, producing `kanagawa.sblock.isolated` operations.

`kanagawa-prepare-scheduling` prepares isolated static blocks for scheduling by creating `kanagawa.pipeline.header` and moving operations into a pipeline unscheduled region connected to that header.

`kanagawa-convert-cf-to-handshake` converts a `kanagawa.method` using `cf` blocks into `kanagawa.method.df` using Handshake fine-grained dataflow operations.

`kanagawa-convert-handshake-to-dc` converts `kanagawa.method.df` from Handshake operations to DC operations and legalizes blocks into `kanagawa.sblock.dc` where needed.

`kanagawa-convert-methods-to-containers` converts dataflow methods into `kanagawa.container` operations.

`kanagawa-call-prep` prepares method calls by converting them to use `dc.value` values.

`kanagawa-add-operator-library` injects the Kanagawa operator library into the module. The implementation adds an `ssp`-based operator library symbol used during scheduling.

`kanagawa-containerize` converts high-level classes to containers. It outlines containers nested inside classes, converts `kanagawa.class` to `kanagawa.container`, and converts `kanagawa.instance` to `kanagawa.container.instance`.

`kanagawa-eliminate-redundant-ops` removes redundant operations inside containers, especially duplicate operations that would otherwise cause problems for tunneling and later lowering.

`kanagawa-tunneling` resolves relative `kanagawa.get_port` requests through `kanagawa.path` operations. It creates new in/out `!kanagawa.portref<...>` ports through the instance hierarchy so that port references can be forwarded to the scope where they are needed.

`kanagawa-lower-portrefs` lowers nested port references such as `!kanagawa.portref<in !kanagawa.portref<out T>>` to ordinary `T`-typed container ports by analyzing reads and writes. For example, reading a referenced output becomes an input value on the current container, while writing a referenced input becomes an output value that drives the target.

`kanagawa-clean-selfdrivers` removes cases where a container ends up driving its own input ports or reading an instance port that is also written within the same container.

`kanagawa-convert-containers-to-hw` converts `kanagawa.container` operations to `hw.module` operations. It gathers `kanagawa.port.input` and `kanagawa.port.output` operations into an HW module interface, replaces port reads with block arguments, replaces output ports with `hw.output` operands, and converts container instances into HW instances.

## Lowering Flow

The low-level Kanagawa pipeline is:

1. Verify the inner reference namespace.
2. Run `kanagawa-containerize`.
3. Remove redundant container operations with `kanagawa-eliminate-redundant-ops`.
4. Run `kanagawa-tunneling`.
5. Run `kanagawa-lower-portrefs`.
6. Canonicalize and run `kanagawa-eliminate-redundant-ops` again.
7. Run `kanagawa-clean-selfdrivers`.
8. Run `kanagawa-convert-containers-to-hw`.

The high-level normalization steps are:

1. Run `kanagawa-inline-sblocks`.
2. Run mem2reg and CIRCT SSA maximization.
3. Run `kanagawa-reblock`.
4. Run `kanagawa-argify-blocks`.
5. Canonicalize.

The driver selects a flow based on the input. `--hi` also prepares control flow before normalization. Continuing past that stage can introduce Handshake operations, schedule static blocks and convert control to DC. `--lo` starts with the structural flow used in this chapter.

## When one reference needs several wires

A port on a sibling is not a direct output of the current child.
An explicit implementation might carry a value up to the nearest
common parent and down into a different branch. Tunneling creates
the intervening connections while the compiler can still see
the path and port directions. Port-reference lowering then makes
the transported values concrete.

Inspect a transformation at the level of the question you have.
A missing connection belongs in the path and port stages. An
incorrect launch interval belongs in method scheduling. An
unexpected stalled transaction belongs in the [Handshake](circt-handshake.md)
or [DC](circt-dc.md) representation. Running all the way to
Verilog first can obscure which decision introduced the problem.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Kanagawa/Kanagawa.td)
- [Container names, inner symbols and generated ports](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Kanagawa/Transforms/containers_to_hw.mlir)
- [Nested port references](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Kanagawa/Transforms/portref_lowering.mlir)
- [Routing through a hierarchy](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Kanagawa/Transforms/scoperef_tunneling.mlir)
- [Static blocks before scheduling](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Kanagawa/Transforms/prepare_scheduling.mlir)
- [High-level and low-level driver paths](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/tools/kanagawatool/kanagawatool.cpp)
