# IREE `vm` Dialect

You compiled a model, found a function name inside the binary,
and the runtime still says “no function exported.” How can
the code be present and the function be missing?

The IREE virtual machine (VM) distinguishes **what a module
implements**, **what other modules may call**, and **what
the module needs somebody else to supply**. A string search
cannot tell these apart. The VM dialect can. It is the right
place to look when an application fails to load or call a
module, when a runtime import is unavailable, or when you
want to understand what the host does between device launches.

## A module has two audiences

Compile the [bias example](../examples/ecosystem/channel-bias.mlir)
once for reading and once for running:

```bash
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-hal-target-backends=vmvx --compile-to=vm -o vm.mlir
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-hal-target-backends=vmvx -o bias.vmfb
iree-dump-module bias.vmfb
```

Open `vm.mlir`. At this point there are three useful places to
begin. The names in the table are from the tested VMVX build.

| Look for | Who provides it? | Why you care |
|---|---|---|
| `vm.func private @bias` | This module | The implementation, including argument checks and queue submission. |
| `vm.export @bias` | This module | Associates a callable public entry with the implementation. |
| `vm.import private @hal.buffer_view.assert` | A runtime module | Declares the function the VM calls to validate incoming tensors. |

A private implementation and a public export are compatible.
The export is an explicit part of the module interface. In
`iree-dump-module`, check **Exported Functions** for `bias`
and **Imported Functions** for `hal.buffer_view.assert`.
A well-formed file can still require a runtime module or a
device format your installation does not provide.

### Where did the matrix type go?

The VM function takes two `!vm.ref<!hal.buffer_view>`
arguments and returns another reference. It does not accept
six floating-point arguments followed by three more. Look at
the export's `iree.abi.declaration` metadata: the high-level
declaration still describes a `2x3` matrix and a three-element
bias. In the disassembly you may see a more generic reference
type than in the textual IR.

Follow the first reference through `vm.call.variadic` to
`@hal.buffer_view.assert`. A list of two expected dimensions
travels with it. The second argument's check passes only one
dimension. Variadic calling conventions let one import serve
both ranks. The view validation from [HAL](iree-hal.md) has
become a call to a runtime function, not an inlined matrix
shape comparison written in the VM dialect.

### Where did the addition go?

Search for the dispatch name near the `vm.rodata` declarations.
This build packages a VMVX device executable as immutable data
and has host code to create or look it up, prepare commands
and submit them. The host function need not contain a
`vm.add.f32` for every matrix element. A different device
backend could embed a different executable while the public
call still consumes the same two buffer views.

The **VM** runs the host-side program. **[VMVX](iree-vmvx.md)**
is one choice for the dispatch implementation. The similar
names don't make those stages interchangeable.

## VM types and attributes

`!vm.ref<T>` represents an `iree_vm_ref_t`-style reference to a runtime object.
The dialect also has predicates for any VM ref and for typed references. These
refs are important because the compiler can track ownership, insert cleanup, and
mark last uses before bytecode emission.

`!vm.buffer` represents a byte buffer. Buffer operations load, store, copy,
fill, hash, compare, clone, allocate, and query length.

`!vm.list<T>` represents a VM list reference. List operations allocate, reserve,
resize, get, set, and query size for primitive and ref element values.

The dialect uses i32 and i64 integers, f32 and f64 floats, and a 32-bit integer
condition convention where zero is false and nonzero is true. It also defines
symbol-reference attributes for globals and functions, ordinal attributes used
by bytecode layout, and `#vm.ordinal_counts` metadata recording counts for
imports, exports, internals, globals, rodata, and mutable data.

## Operation reference

::: {.op-index dialect="vm"}
:::

This snapshot has 315 operations. To follow calls, start with `vm.import`, `vm.func`, `vm.export` and `vm.call`. For data ownership, search for `ref` or `rodata`.

### Operation families

Structural operations are the module shell: `vm.module`, `vm.func`,
`vm.import`, `vm.export`, `vm.initializer`, and `vm.module_terminator`. These
define what the runtime module contains, what it exposes, and what external
runtime functions it expects.

Global and rodata operations model module state. `vm.global.*` declares mutable
or reference globals. `vm.global.load.*` and `vm.global.store.*` access them.
The indirect forms access globals through an address value. `vm.rodata`,
`vm.rodata.inline`, and `vm.rodata.table.inline` represent immutable data that
can be hoisted, deduplicated, and serialized into the module.

Reference operations model runtime object ownership. `vm.assign.ref`,
`vm.cast.any.ref`, `vm.cast.ref.any`, `vm.const.ref.zero`,
`vm.const.ref.rodata`, `vm.discard.refs`, and the ref comparison/select/switch
ops make reference values explicit enough for the compiler to analyze last uses
and cleanup obligations.

Buffer and list operations are runtime containers. `vm.buffer.*` is byte-buffer
storage with primitive loads and stores. `vm.list.*` is a VM list abstraction
with get and set variants for i32, i64, f32, f64, and refs.

For a floating-point base and an integer exponent, look for
`vm.fpowi.f32` or `vm.fpowi.f64`. The suffix describes the
floating type. For instance, a base of 2.0 and exponent -3
give 0.125. Distinguish these from `vm.pow.f32` and `vm.pow.f64`,
which take floating-point exponents.

Scalar integer and floating-point operations cover the arithmetic that remains
in the VM module: constants, add/sub/mul/div/rem, min/max, shifts, bitwise ops,
casts, truncations, extensions, comparisons, selects, switches, and math
functions. They are used for shape math, offset math, runtime decisions, and
small host-side calculations.

Control-flow and call operations define executable behavior. `vm.br`,
`vm.cond_br`, `vm.br_table`, `vm.call`, `vm.call.variadic`,
`vm.call.yieldable`, `vm.return`, `vm.fail`, `vm.cond_fail`, and `vm.yield`
describe ordinary branches, runtime calls, resumable calls, returns, errors,
and fiber yields.

Debug and compiler-hint operations include `vm.trace`, `vm.print`, `vm.break`,
`vm.cond_break`, and `vm.optimization_barrier`. These are useful during
debugging or during optimization staging, but some are removed or stripped
before final output depending on target options.

## Transformations and conversions

The central lowering pass is `iree-vm-conversion`. It converts from a mix of
MLIR and IREE dialects into `vm`. In this revision it registers conversions for
IREE `util`, `arith`, `math`, `func`, affine-to-standard patterns, and any used
dialect that implements IREE's VM conversion dialect interface. The conversion
pass also builds VM import declarations, configures index bit width, controls
the f32 and f64 VM extensions, and can optimize for smaller VM stack usage.

The core VM transform passes are:

```text
iree-vm-annotate-functions
iree-vm-conversion
iree-vm-convert-to-yieldable-calls
iree-vm-deduplicate-rodata
iree-vm-drop-empty-module-initializers
iree-vm-drop-optimization-barriers
iree-vm-drop-unused-calls
iree-vm-global-initialization
iree-vm-hoist-inlined-rodata
iree-vm-materialize-ref-discards
iree-vm-ordinal-allocation
iree-vm-reify-rodata-tables
iree-vm-resolve-rodata-loads
iree-vm-sink-defining-ops
```

`iree-vm-transformation-pipeline` is the full pipeline registration for VM
lowering and cleanup. It performs inlining and symbol DCE, verifies and combines
initializers, lowers loops and affine pieces, propagates subranges, runs
`iree-vm-conversion`, reifies and hoists rodata, resolves rodata loads, creates
global initialization functions, canonicalizes, annotates yield and unwind
requirements, converts calls to yieldable forms, optionally sinks definitions
for stack size, drops optimization barriers, and inserts explicit ref discards.

The VM-to-C path uses `iree-convert-vm-to-emitc`. It rewrites VM functions and
ops into EmitC using the calling convention expected by IREE's C module output.
The C target also uses `iree-vm-drop-excluded-exports` to remove exports that
should not be emitted in that target.

The target translations registered by the VM dialect are:

```text
iree-vm-ir-to-bytecode-module
iree-vm-ir-to-c-module
```

The first serializes a `vm.module` to IREE VM bytecode. The second translates a
`vm.module` to a C module through the VM-to-EmitC conversion path.

## Try a private name

Start with the public function:

```bash
iree-run-module --module=bias.vmfb --device=local-task \
  --function=bias --input='2x3xf32=1 2 3 4 5 6' \
  --input='3xf32=10 20 30'
```

Expect `[11 22 33][14 25 36]`. Now ask for a generated
dispatch symbol instead. Use the name in your dump if it
differs from this one:

```bash
iree-run-module --module=bias.vmfb --device=local-task \
  --function=bias_dispatch_0_elementwise_2x3_f32
```

The second invocation should fail at **lookup**, before
argument validation. The executable's internal entry is not
an export of the enclosing host module. Supplying more input
values won't fix this error.

To debug another failure, ask what the runtime had already
done when it failed:

- A missing **import** points to a dependency or a mismatch
  between the compiler and runtime. Check the imported functions
  and the modules registered with the VM context.
- An unavailable device or executable format can surface during
  initialization. Inspect `@__init` and the requested target.
- A missing **export** calls for the public name from the
  dumped module. A shape diagnostic **inside** an import
  means lookup already worked. Check the caller's buffer views.

These failures can occur with exactly the same model math.
Keep the compiled file that triggered the problem alongside
the input command. Regenerating it with a different backend
can change the very imports and exports you are investigating.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/VM/IR/VMOps.td)
- [Lowering buffer-view operations to calls](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/HAL/Conversion/HALToVM/ConvertBufferViewOps.cpp)
- [How module objects get numeric positions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/VM/Transforms/test/ordinal_allocation.mlir)
- [Serialization of VM modules](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/VM/Target/Bytecode/BytecodeModuleTarget.cpp)
- [Runtime lookup and diagnostics](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/runtime/src/iree/vm/bytecode/module.c#L331)
