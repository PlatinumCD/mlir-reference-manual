# CIRCT `firrtl` Dialect

A frontend knows that adding two unsigned bytes can require nine
bits. A hardware backend wants to see exactly which nine bits feed an
adder. FIRRTL is where the compiler can preserve the first fact and
work out the second, even if some internal widths are still unknown.

Use this dialect when a design arrives from a FIRRTL-producing frontend,
such as Chisel, and still depends on FIRRTL rules for widths, connections,
aggregates, resets or annotations. An early translation to a graph of
signless bit vectors would force you to choose concrete widths and
resolve conditional drivers before you have all the information.

## Watch a width become concrete

[sum.fir](../examples/circt/sum.fir) is **FIRRTL source text**. It is
not MLIR assembly. `firtool` knows how to read the former and print the
latter. There are two outputs so that losing a bit is easy to spot.

```text
FIRRTL version 4.0.0
circuit Sum:
  public module Sum:
    input a : UInt<8>
    input b : UInt<8>
    output full : UInt<9>
    output wrapped : UInt<8>

    wire wide : UInt
    connect wide, add(a, b)
    connect full, wide
    connect wrapped, bits(wide, 7, 0)
```

The unsigned inputs range from 0 to 255. The sum ranges from 0 to
510. Eight bits cannot represent the maximum, whereas nine can. Notice
that `wide` has no written width. The public ports do. This difference
is intentional: an internal declaration can participate in inference,
but the outside world needs a defined interface.

```bash
firtool examples/circt/sum.fir --parse-only -o parsed.mlir
circt-opt parsed.mlir --firrtl-infer-widths -o inferred.mlir
firtool examples/circt/sum.fir --ir-hw -o hardware.mlir
```

Read the three files in order:

1. In `parsed.mlir`, `firrtl.wire` has type `!firrtl.uint`. The
   `firrtl.add` already returns `!firrtl.uint<9>` from two
   `!firrtl.uint<8>` operands. An unknown width on the wire does
   not mean the input values are unknown at simulation time.
2. In `inferred.mlir`, the wire is `!firrtl.uint<9>`. The connection
   constrains the destination; there is no extra gate that computes
   widths while the hardware runs.
3. In `hardware.mlir` both inputs acquire a leading zero with
   `comb.concat`. The `comb.add` now has **two nine-bit inputs**
   and a nine-bit output. The low output comes from `comb.extract`.
   The source operation and the destination operation both mean
   addition here, but their width rules are different.

For inputs 250 and 10, `full` is 260 and `wrapped` is 4. For a
[saturating result](circt-comb.md), neither output is the answer:
test the high bit of `full` and select 255 on overflow. This is why
recognizing the width rule is not enough; follow the consumers of the
extra bit before declaring a truncation correct.

### A rejected interface

In a scratch copy remove only `<9>` from the declaration of `full`.
The parser reports `public module port must have known width`. The
same omission was legal on `wide`. If a frontend fails here, supply
the external port width in the design or generator. Rearranging
optimization passes that run after parsing will not fix that diagnostic.

## Types and attributes

The FIRRTL type system is richer than plain MLIR integer types. Hardware ground types include unsigned integers, signed integers, clocks, resets, asynchronous resets, and analog values. In assembly, common mnemonics include `firrtl.uint`, `firrtl.sint`, `firrtl.clock`, `firrtl.reset`, `firrtl.asyncreset`, and `firrtl.analog`.

Aggregate hardware types include vectors, open vectors, bundles, open bundles, and enums, with mnemonics such as `firrtl.vector`, `firrtl.openvector`, `firrtl.bundle`, `firrtl.openbundle`, and `firrtl.enum`. These are central to Chisel-style hardware because many module ports and wires are structured rather than flat.

FIRRTL also has reference and probe-related types such as `firrtl.ref`, `firrtl.lhs`, and `firrtl.rwprobe`. These support reference ports, writable probes, cross-module references, force/release behavior, and related verification or instrumentation features.

The dialect includes property and object-oriented types too: `firrtl.class`, `firrtl.anyref`, `firrtl.string`, `firrtl.integer`, `firrtl.list`, `firrtl.path`, `firrtl.bool`, `firrtl.double`, `firrtl.fstring`, and `firrtl.domain`. These are used by classes, object values, formal properties, strings, lists, paths, and domain analysis.

CHIRRTL, the higher-level memory subset inside the same dialect area, adds behavioral memory types such as `!chirrtl.cmemory<element-type, count>` and `!chirrtl.cmemoryport`.

Important attributes include annotation arrays, port annotations, domain information, Grand Central augmented bundle/vector/ground attributes, parameter declarations, memory initialization metadata, layer arrays, domain fields, and several enum attributes. Those enums cover name preservation, calling conventions, layer conventions, memory read-under-write behavior, memory port direction, event controls, and target kinds.

For a beginner, the key lesson is that FIRRTL types and attributes often encode information that will disappear later. If you are debugging lost names, split ports, reset behavior, or annotation behavior, inspect FIRRTL before the relevant lowering pass erases that structure.

## Operation reference

::: {.op-index dialect="firrtl"}
:::

The 186 operations are grouped by the information they preserve. The list is large because FIRRTL covers whole-circuit structure, declarations, statements, expressions, memory forms, verification, object/class support, probes, layers, domains, and intrinsics.

### Structure and Top-Level Design

These operations describe circuits, modules, classes, layers, options, and major compilation regions:

```text
firrtl.circuit
firrtl.module
firrtl.extmodule
firrtl.intmodule
firrtl.memmodule
firrtl.class
firrtl.extclass
firrtl.layer
firrtl.layerblock
firrtl.option
firrtl.option_case
firrtl.formal
firrtl.simulation
firrtl.domain
```

Read `firrtl.circuit` as the top-level FIRRTL design. `firrtl.module` is a normal FIRRTL module, while `firrtl.extmodule` represents an external Verilog or blackbox module. `firrtl.intmodule` and `firrtl.memmodule` are intermediate generated module forms. Class and object features use `firrtl.class`, `firrtl.extclass`, and object operations. Layers and options support conditional or specialized design structure.

### Declarations, Instances, State, and Memories

These operations introduce named hardware, instances, state, memories, and related handles:

```text
firrtl.instance
firrtl.instance_choice
firrtl.mem
firrtl.node
firrtl.reg
firrtl.regreset
firrtl.wire
firrtl.contract
firrtl.object
firrtl.domain.create
```

`firrtl.instance` instantiates another module-like operation. `firrtl.instance_choice` supports option-based specialization. `firrtl.wire`, `firrtl.node`, `firrtl.reg`, and `firrtl.regreset` are common declarations for combinational names and sequential state. `firrtl.mem` is a lower-level FIRRTL memory, while [`chirrtl.combmem` and `chirrtl.seqmem`](circt-chirrtl.md) are CHIRRTL-style memories whose ports are inferred and later made explicit.

### Statements, Connections, and Control

These operations describe imperative FIRRTL behavior, conditions, connections, simulation effects, and verification statements:

<details>
<summary>27 names in this group</summary>

```text
firrtl.attach
firrtl.bind
firrtl.connect
firrtl.matchingconnect
firrtl.propassign
firrtl.ref.define
firrtl.skip
firrtl.stop
firrtl.printf
firrtl.fprintf
firrtl.fflush
firrtl.assert
firrtl.assume
firrtl.cover
firrtl.property_assert
firrtl.int.verif.assert
firrtl.int.verif.assume
firrtl.int.verif.cover
firrtl.int.verif.ensure
firrtl.int.verif.require
firrtl.force
firrtl.ref.force
firrtl.ref.force_initial
firrtl.ref.release
firrtl.ref.release_initial
firrtl.when
firrtl.match
```

</details>

`firrtl.connect` is the ordinary connection operation. `firrtl.matchingconnect` handles connection by matching aggregate structure. `firrtl.bind` attaches companion behavior into a target module. `firrtl.when` and `firrtl.match` model conditional FIRRTL behavior before lower passes resolve it. `firrtl.assert`, `firrtl.assume`, `firrtl.cover`, and `firrtl.property_assert` preserve verification intent. Print, stop, force, release, require, and ensure operations carry simulation and verification side effects.

### Constants, Aggregates, Selects, and Casts

These operations construct values, select fields or elements, manipulate aggregate structure, and convert between related FIRRTL types:

<details>
<summary>22 names in this group</summary>

```text
firrtl.constant
firrtl.specialconstant
firrtl.aggregateconstant
firrtl.invalidvalue
firrtl.bundlecreate
firrtl.vectorcreate
firrtl.enumcreate
firrtl.subfield
firrtl.opensubfield
firrtl.subindex
firrtl.opensubindex
firrtl.subaccess
firrtl.istag
firrtl.subtag
firrtl.tagextract
firrtl.multibit_mux
firrtl.bitcast
firrtl.resetCast
firrtl.constCast
firrtl.hwStructCast
firrtl.verbatim.expr
firrtl.verbatim.wire
```

</details>

These operations are easiest to read from left to right in a use-def chain. Constants and aggregate constructors create structured values. Subfield, subindex, and subaccess operations pick pieces out of aggregates. Cast operations represent FIRRTL-level reinterpretation or compatibility steps that should be gone or simplified later.

### Numeric and Logical Expressions

These operations are the familiar arithmetic, comparison, bit, reduction, shift, cast, and mux primitives:

<details>
<summary>39 names in this group</summary>

```text
firrtl.add
firrtl.sub
firrtl.mul
firrtl.div
firrtl.rem
firrtl.lt
firrtl.leq
firrtl.gt
firrtl.geq
firrtl.eq
firrtl.neq
firrtl.pad
firrtl.asUInt
firrtl.asSInt
firrtl.asClock
firrtl.asAsyncReset
firrtl.asReset
firrtl.shl
firrtl.shr
firrtl.dshl
firrtl.dshlw
firrtl.dshr
firrtl.cvt
firrtl.neg
firrtl.not
firrtl.and
firrtl.or
firrtl.xor
firrtl.elementwise_and
firrtl.elementwise_or
firrtl.elementwise_xor
firrtl.andr
firrtl.orr
firrtl.xorr
firrtl.cat
firrtl.bits
firrtl.head
firrtl.tail
firrtl.mux
```

</details>

These look like ordinary expression operations, but FIRRTL width and signedness rules still matter. For example, an add may have widths inferred by `firrtl-infer-widths`, and conversions such as `firrtl.asUInt` or `firrtl.asSInt` preserve FIRRTL cast semantics before lowering. The elementwise operations apply logical operations across aggregate-shaped values.

### Object, Property, Path, Domain, and Reference Operations

FIRRTL also contains operations for classes, objects, properties, references, paths, domains, strings, booleans, integers, lists, and cross-module references:

<details>
<summary>42 names in this group</summary>

```text
firrtl.domain.anyref_cast
firrtl.integer.and
firrtl.integer.not
firrtl.integer.or
firrtl.list.contains
firrtl.list.length
firrtl.object.create
firrtl.option.create
firrtl.option.get_or_else
firrtl.registry.create
firrtl.registry.insert
firrtl.object.subfield
firrtl.object.anyref_cast
firrtl.string
firrtl.integer
firrtl.double
firrtl.bool
firrtl.list.create
firrtl.list.concat
firrtl.string.concat
firrtl.integer.add
firrtl.integer.mul
firrtl.integer.shr
firrtl.integer.shl
firrtl.bool.and
firrtl.bool.or
firrtl.bool.xor
firrtl.prop.eq
firrtl.unknown
firrtl.unresolved_path
firrtl.path
firrtl.ref.cast
firrtl.ref.resolve
firrtl.ref.send
firrtl.ref.sub
firrtl.ref.rwprobe
firrtl.xmr.ref
firrtl.xmr.deref
firrtl.domain.define
firrtl.domain.anon
firrtl.domain.subfield
firrtl.unsafe_domain_cast
```

</details>

*Property values* can describe a design without implementing a datapath. For example, `firrtl.list.length` counts list elements, and `firrtl.option.get_or_else` retrieves a value or a fallback. Neither is an adder for a hardware signal. A `firrtl.registry.create` plus `firrtl.registry.insert` builds a collection that can be used by an object model. Path and XMR operations often relate to annotations, probes, hierarchy references, or debug/instrumentation flows. Domain operations relate to clock-domain modeling and checking.

### Temporal, String, and Intrinsic Operations

These operations support temporal properties, formatted strings, clocks, reset or X checks, DPI, plusargs, FPGA probes, and generic intrinsics:

<details>
<summary>32 names in this group</summary>

```text
firrtl.int.ltl.accept_on
firrtl.int.ltl.and
firrtl.int.ltl.clock
firrtl.int.ltl.concat
firrtl.int.ltl.delay
firrtl.int.ltl.eventually
firrtl.int.ltl.goto_repeat
firrtl.int.ltl.implication
firrtl.int.ltl.intersect
firrtl.int.ltl.non_consecutive_repeat
firrtl.int.ltl.not
firrtl.int.ltl.or
firrtl.int.ltl.past
firrtl.int.ltl.repeat
firrtl.int.ltl.until
firrtl.fstring.time
firrtl.fstring.hierarchicalmodulename
firrtl.int.generic
firrtl.int.plusargs.test
firrtl.int.plusargs.value
firrtl.int.fpga_probe
firrtl.int.clock_gate
firrtl.int.clock_inv
firrtl.int.clock_div
firrtl.int.unclocked_assume
firrtl.int.isX
firrtl.int.has_been_reset
firrtl.int.dpi.call
firrtl.int.sizeof
firrtl.int.mux2cell
firrtl.int.mux4cell
firrtl.view
```

</details>

These operations show that FIRRTL is not only about datapath RTL. It also carries simulation hooks, formatted output, temporal verification, target-specific intrinsics, and compiler-recognized implementation requests.

## Transformations and conversions

The FIRRTL pipeline is large because it must translate a high-level, annotation-heavy design into explicit lower hardware IR. The [FIRRTL pass definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/FIRRTL/Passes.td) declare 64 passes. The conversion out to HW is defined separately.

### Input, Annotation, Debug, and Metadata Passes

`firrtl-resolve-paths` lowers unresolved path strings to path operations with annotation target identifiers. `firrtl-lower-annotations` normalizes supported semi-structured JSON annotations and paths. `firrtl-blackbox-reader` reads inline or path-based blackbox Verilog into emitted verbatim files. `firrtl-grand-central` processes Grand Central annotations, companion modules, views, interfaces, and XMRs. `firrtl-resolve-traces` updates trace annotations. `firrtl-emit-metadata` emits metadata such as sequence memory replacement metadata. `firrtl-assign-output-dirs` assigns output directories using the instance graph. `firrtl-materialize-debug-info` creates debug operations for FIRRTL ports, nodes, wires, registers, and instances. `firrtl-print-field-source`, `firrtl-print-instance-graph`, and `firrtl-print-nla-table` are analysis and debugging print passes.

### Inference and Checking Passes

`firrtl-infer-widths` infers all FIRRTL widths and errors if a width cannot be inferred. `firrtl-infer-resets` resolves abstract reset behavior. `firrtl-infer-rw` merges compatible read and write memory ports into read-write ports. `firrtl-infer-domains` performs domain inference and checking for clock-domain modeling. `firrtl-check-comb-loops` detects combinational cycles. `firrtl-check-recursive-instantiation` rejects recursive module or class instantiation. `firrtl-check-layers` checks illegal layer nesting. `firrtl-lint` reports static simulation failures, static false assertions, and problematic XMRs. `firrtl-module-summary` prints a module summary.

`firrtl-full-reset` applies reset domains requested by full-reset annotations. `firrtl-lower-sizeof` converts size queries into constants. `firrtl-strip-domains` erases domain information **without** checking it; do not use erasure as evidence that a clock-domain crossing is correct.

### FIRRTL Normalization Passes

`firrtl-lower-chirrtl` turns CHIRRTL memories into explicit FIRRTL memory operations and infers port directions. `firrtl-lower-matches` lowers `firrtl.match` to `firrtl.when`. `firrtl-expand-whens` resolves conditional last-connect semantics and removes `when` structure. `firrtl-lower-types` splits aggregate FIRRTL types into ground types where required. `firrtl-lower-signatures` lowers aggregate module signatures. `firrtl-lower-open-aggs` separates non-hardware open aggregate elements. `firrtl-drop-const` removes const modifiers and const casts. `firrtl-passive-wires` removes flips from wire aggregate types. `firrtl-merge-connections` merges compatible field-level connects. `firrtl-vb-to-bv` converts vector-of-bundles form to bundle-of-vectors form. `firrtl-sfc-compat` applies compatibility fixes for Scala FIRRTL Compiler behavior. `firrtl-finalize-ir` performs cleanup after export-oriented lowering.

### Optimization Passes

`firrtl-imconstprop` performs intermodule optimistic constant propagation. `firrtl-imdeadcodeelim` removes intermodule dead code. `firrtl-dedup` structurally deduplicates modules and classes. `firrtl-eliminate-wires` removes wires when writes dominate reads and no preservation rule prevents the rewrite. `firrtl-inliner` inlines annotated or selected modules. `firrtl-drop-names` changes preserved names to droppable names according to the chosen preservation mode. `firrtl-register-optimizer` applies classic FIRRTL register optimizations. `firrtl-inner-symbol-dce` removes unused inner symbols.

### Memory, DUT, and Extraction Passes

`firrtl-lower-memory` lowers FIRRTL memories to generated modules. `firrtl-flatten-memory` converts memory data types to flat unsigned integers with bitcasts. `firrtl-add-seqmem-ports` adds ports to memory modules from annotations. `firrtl-inject-dut-hier` adds hierarchy outside a DUT for extracted modules. `firrtl-extract-instances` moves annotated instances upward in the hierarchy. `firrtl-link-circuits` combines circuits and links external modules to implementations when available. `firrtl-annotate-input-only-modules` marks input-only modules for inlining to avoid outputless blackbox problems.

### Classes, Layers, Probes, Options, Intrinsics, and Domains

`firrtl-lower-classes` lowers FIRRTL class and object features to OM classes and objects. `firrtl-lower-layers` lowers layers and layer blocks to instances. `firrtl-layer-merge` merges layer blocks that reference the same layer. `firrtl-layer-sink` sinks operations into layers when possible. `firrtl-specialize-layers` permanently enables or disables layer specializations. `firrtl-specialize-option` specializes option groups and instance choices. `firrtl-populate-instance-choice-symbols` populates globally unique symbols for instance choices before SystemVerilog lowering. `firrtl-lower-domains` lowers domain information to properties and erases domain-specific structure. `firrtl-probes-to-signals` replaces probes with explicitly routed signals. `firrtl-lower-xmr` lowers reference ports to encoded XMR verbatim forms. `firrtl-lower-intmodules` replaces intmodule instances with generic intrinsic operations. `firrtl-lower-intrinsics` lowers generic intrinsics to implementation operations. `firrtl-lower-dpi` lowers DPI intrinsics to simulation DPI operations. `firrtl-randomize-register-init` creates randomized initialization bit vectors for registers.

### Conversion Out of FIRRTL

`lower-firrtl-to-hw` is the major conversion pass from FIRRTL to the lower CIRCT hardware family. It targets dialects such as `hw`, `comb`, `seq`, `sv`, `verif`, `ltl`, `sim`, and `emit`, depending on the operations present and conversion options. This is the point where FIRRTL-specific structure is expected to become lower-level hardware, verification, simulation, and emission IR.

### Pass lookup

<details>
<summary>All 64 FIRRTL dialect passes, alphabetically</summary>

- `firrtl-add-seqmem-ports`
- `firrtl-annotate-input-only-modules`
- `firrtl-assign-output-dirs`
- `firrtl-blackbox-reader`
- `firrtl-check-comb-loops`
- `firrtl-check-layers`
- `firrtl-check-recursive-instantiation`
- `firrtl-dedup`
- `firrtl-drop-const`
- `firrtl-drop-names`
- `firrtl-eliminate-wires`
- `firrtl-emit-metadata`
- `firrtl-expand-whens`
- `firrtl-extract-instances`
- `firrtl-finalize-ir`
- `firrtl-flatten-memory`
- `firrtl-full-reset`
- `firrtl-grand-central`
- `firrtl-imconstprop`
- `firrtl-imdeadcodeelim`
- `firrtl-infer-domains`
- `firrtl-infer-resets`
- `firrtl-infer-rw`
- `firrtl-infer-widths`
- `firrtl-inject-dut-hier`
- `firrtl-inliner`
- `firrtl-inner-symbol-dce`
- `firrtl-layer-merge`
- `firrtl-layer-sink`
- `firrtl-link-circuits`
- `firrtl-lint`
- `firrtl-lower-annotations`
- `firrtl-lower-chirrtl`
- `firrtl-lower-classes`
- `firrtl-lower-domains`
- `firrtl-lower-dpi`
- `firrtl-lower-intmodules`
- `firrtl-lower-intrinsics`
- `firrtl-lower-layers`
- `firrtl-lower-matches`
- `firrtl-lower-memory`
- `firrtl-lower-open-aggs`
- `firrtl-lower-signatures`
- `firrtl-lower-sizeof`
- `firrtl-lower-types`
- `firrtl-lower-xmr`
- `firrtl-materialize-debug-info`
- `firrtl-merge-connections`
- `firrtl-module-summary`
- `firrtl-passive-wires`
- `firrtl-populate-instance-choice-symbols`
- `firrtl-print-field-source`
- `firrtl-print-instance-graph`
- `firrtl-print-nla-table`
- `firrtl-probes-to-signals`
- `firrtl-randomize-register-init`
- `firrtl-register-optimizer`
- `firrtl-resolve-paths`
- `firrtl-resolve-traces`
- `firrtl-sfc-compat`
- `firrtl-specialize-layers`
- `firrtl-specialize-option`
- `firrtl-strip-domains`
- `firrtl-vb-to-bv`

</details>

## Read connections as drivers

A second common source of surprises is a default connection followed
by a conditional one. Suppose a combinational output is connected to
zero, then connected to the sum inside `when enabled`. In the enabled
case the later applicable connection wins. This expresses a selection
between the sum and zero. It does not write zero to a register before
writing the sum. Without the default, you must account for what drives
the output when the condition is false.

When a generated mux looks wrong, compare the connections before and
after `firrtl-expand-whens`. Check which side is driven, which guards
are active, whether a bundle field reverses direction, and which later
connection takes precedence. For a memory port, also preserve the
address and access context until [CHIRRTL](circt-chirrtl.md) has
inferred the port kind and enable. Those are facts about the source
design, not merely names the emitter can recreate.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/FIRRTL/FIRRTL.td)
- [Expression and property operations](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/FIRRTL/FIRRTLExpressions.td)
- [Width constraints across operations and ports](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/FIRRTL/infer-widths.mlir)
- [Unsolvable width constraints](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/FIRRTL/infer-widths-errors.mlir)
- [Pass anchors, summaries and options](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/FIRRTL/Passes.td)
