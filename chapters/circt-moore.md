# CIRCT `moore` Dialect

In SystemVerilog, `{tag, payload}` can mean two different things.
On the right of an assignment it builds a value. On the left it
describes **two places to update**. A compiler that translates both
cases to a bit-vector concatenation has lost the destinations of the
assignment.

The Moore dialect represents SystemVerilog **after elaboration**:
names and types have been resolved, and source-language distinctions
such as references, four-state logic, procedures and event controls
are still meaningful. Use it to investigate how a frontend interpreted
a design. The [SV dialect](circt-sv.md) serves a different role:
representing SystemVerilog constructs for output.

## One input, two destinations

[split.sv](../examples/circt/split.sv) takes one byte at a rising edge
and splits it into a three-bit tag and a five-bit payload.

```systemverilog
module Split(input logic clk, input logic [7:0] data,
             output logic [2:0] tag, output logic [4:0] payload);
  always_ff @(posedge clk)
    {tag, payload} <= data;
endmodule
```

Assume `data = 8'hB6` and a clean transition from clock level 0 to
1. In binary the input is `101 10110`. After the nonblocking updates,
`tag` should hold 5 and `payload` should hold 22. A change of `data`
between rising edges must **not** update either output. No reset is
specified, so do not assume a particular initial value.

Use CIRCT's SystemVerilog frontend, built with slang support. The
standalone optimizer expects MLIR, not the `.sv` file.

```bash
circt-verilog examples/circt/split.sv --ir-moore -o split-moore.mlir
circt-verilog examples/circt/split.sv --ir-llhd -o split-llhd.mlir
circt-verilog examples/circt/split.sv --ir-hw -o split-hw.mlir
```

Open the first file at `moore.procedure always_ff`. In the
`moore.wait_event` region a read of the clock supplies
`moore.detect_event posedge`. The event controls when the procedure
continues. In the body, look for this pattern, shown with short names:

```mlir
%byte = moore.read %data_net : net<l8>
%hi = moore.extract %byte from 5 : l8 -> l3
moore.nonblocking_assign %tag, %hi : l3
%lo = moore.extract %byte from 0 : l8 -> l5
moore.nonblocking_assign %payload, %lo : l5
```

Three things survived the split. The two extracts use the **same**
read of the source. Their offsets are 5 and 0, not 3 and 0: the high
field begins above the **width of the low field**. Both assignments
are nonblocking. An optimization that got the correct bits but changed
when one assignment became visible could still change the program.

Now look at the declarations. `!moore.l8` describes an eight-bit
four-state logic value. A reference to a variable carrying that value
is not an eight-bit integer; a read produces the value. The spelling
`!moore.i8` denotes a two-state domain. If a design depends on X or Z,
audit conversions between domains before relying on simplified
two-state results. Our numerical example uses only zero and one.

The `--ir-moore` stop is **not** a raw syntax tree. The frontend has
already simplified the concatenated destination by this point. To
study that rewrite in isolation, inspect the linked `moore.concat_ref`
test and run `--moore-simplify-refs` on its MLIR input.

## Core concepts

Moore models SystemVerilog after the language has been resolved. Types are explicit, modules are elaborated, and operations are no longer ambiguous parser artifacts. That is why it can include both high-level language constructs and precise low-level operations.

A `moore.module` is the structural container for a SystemVerilog module. It has ports and a graph-region body ending in `moore.output`. A `moore.instance` instantiates another Moore module. This is the structural side of the language.

Procedural behavior is captured by `moore.procedure`, `moore.coroutine`, and timing/event operations. A SystemVerilog task can suspend at timing controls, so Moore represents it as `moore.coroutine`. Procedures can model `initial`, `final`, `always`, `always_comb`, `always_latch`, and `always_ff`.

References are explicit. Variables, nets, global variables, class properties, aggregate elements, queue elements, struct fields, and union fields can all be represented as values or references. Assignment operations then distinguish continuous assignment, blocking procedural assignment, nonblocking assignment, and delayed forms.

## Operation reference

::: {.op-index dialect="moore"}
:::

### Module, Procedure, and Process Structure

These operations describe module structure, procedure bodies, coroutines, and process completion:

`moore.module`, `moore.output`, `moore.instance`, `moore.procedure`, `moore.return`, `moore.unreachable`, `moore.coroutine`, `moore.call_coroutine`, `moore.complete`, `moore.fork`, `moore.wait_fork`.

### Declarations, References, and Assignments

These operations model SystemVerilog objects, reads, globals, references, and assignment styles:

`moore.variable`, `moore.net`, `moore.assigned_variable`, `moore.read`, `moore.global_variable`, `moore.get_global_variable`, `moore.assign`, `moore.delayed_assign`, `moore.blocking_assign`, `moore.nonblocking_assign`, `moore.delayed_nonblocking_assign`, `moore.concat_ref`, `moore.extract_ref`, `moore.dyn_extract_ref`, `moore.dyn_queue_ref_element`, `moore.struct_extract_ref`, `moore.union_extract_ref`, `moore.class.property_ref`.

### Timing and Event Control

These operations preserve simulation scheduling and sensitivity behavior:

`moore.wait_event`, `moore.detect_event`, `moore.wait_level`, `moore.detect_level`, `moore.wait_delay`.

### Constants and Type Conversions

These operations create constants or convert between Moore domains, builtin integers, real values, time values, packed values, and strings:

`moore.constant`, `moore.constant_time`, `moore.constant_string`, `moore.constant_real`, `moore.null`, `moore.null_chandle`, `moore.null_class`, `moore.open_uarray_from_uarray`, `moore.packed_to_sbv`, `moore.sbv_to_packed`, `moore.logic_to_int`, `moore.int_to_logic`, `moore.to_builtin_int`, `moore.from_builtin_int`, `moore.time_to_logic`, `moore.logic_to_time`, `moore.real_to_int`, `moore.sint_to_real`, `moore.uint_to_real`, `moore.int_to_string`, `moore.string_to_int`, `moore.convert_real`, `moore.trunc`, `moore.zext`, `moore.sext`, `moore.bool_cast`.

### Integer, Logic, Real, and Comparison Operations

These operations model arithmetic, bitwise logic, reductions, shifts, comparisons, real arithmetic, and handle comparisons:

`moore.neg`, `moore.fneg`, `moore.not`, `moore.reduce_and`, `moore.reduce_or`, `moore.reduce_xor`, `moore.add`, `moore.sub`, `moore.mul`, `moore.divu`, `moore.divs`, `moore.modu`, `moore.mods`, `moore.powu`, `moore.pows`, `moore.and`, `moore.or`, `moore.xor`, `moore.shl`, `moore.shr`, `moore.ashr`, `moore.uarray_cmp`, `moore.queue.cmp`, `moore.string_cmp`, `moore.eq`, `moore.ne`, `moore.case_eq`, `moore.case_ne`, `moore.casez_eq`, `moore.casexz_eq`, `moore.wildcard_eq`, `moore.wildcard_ne`, `moore.ult`, `moore.ule`, `moore.ugt`, `moore.uge`, `moore.slt`, `moore.sle`, `moore.sgt`, `moore.sge`, `moore.fadd`, `moore.fsub`, `moore.fdiv`, `moore.fmul`, `moore.fpow`, `moore.feq`, `moore.fne`, `moore.flt`, `moore.fle`, `moore.fgt`, `moore.fge`, `moore.handle_eq`, `moore.handle_ne`, `moore.handle_case_eq`, `moore.handle_case_ne`.

### Packed, Aggregate, Queue, Associative Array, Struct, and Union Operations

These operations build and decompose packed values and dynamic SystemVerilog containers:

`moore.concat`, `moore.replicate`, `moore.extract`, `moore.dyn_extract`, `moore.queue.resize`, `moore.dyn_queue_extract`, `moore.queue.set`, `moore.queue.from_unpacked_array`, `moore.queue.concat`, `moore.queue.insert`, `moore.queue.delete`, `moore.queue.clear`, `moore.push_back`, `moore.push_front`, `moore.pop_back`, `moore.pop_front`, `moore.array_create`, `moore.assoc_array_extract`, `moore.assoc_array_extract_ref`, `moore.assoc_array.delete`, `moore.assoc_array.clear`, `moore.assoc_array.size`, `moore.assoc_array.exists`, `moore.assoc_array.first`, `moore.assoc_array.last`, `moore.assoc_array.next`, `moore.assoc_array.prev`, `moore.open_uarray_create`, `moore.open_uarray_size`, `moore.open_uarray_delete`, `moore.struct_create`, `moore.struct_extract`, `moore.struct_inject`, `moore.union_create`, `moore.union_extract`, `moore.conditional`, `moore.yield`.

In particular, `moore.assoc_array.set` updates an associative-array entry. This is a keyed operation, not a packed bit extraction.

### Assertions and Coverage

These operations model immediate SystemVerilog verification statements inside procedures:

`moore.assert`, `moore.assume`, `moore.cover`.

### Formatting Operations

These operations build formatted strings and formatted fragments for display, diagnostic, and file-output system tasks:

`moore.fmt.literal`, `moore.fstring_to_string`, `moore.fmt.concat`, `moore.fmt.int`, `moore.fmt.real`, `moore.fmt.string`, `moore.fmt.hier_path`, `moore.fmt.char`.

### Builtin System Tasks and Functions

These operations model SystemVerilog builtins and system tasks:

`moore.builtin.realtobits`, `moore.builtin.bitstoreal`, `moore.builtin.shortrealtobits`, `moore.builtin.bitstoshortreal`, `moore.builtin.urandom_range`, `moore.builtin.time`, `moore.builtin.stop`, `moore.builtin.finish`, `moore.builtin.finish_message`, `moore.builtin.display`, `moore.builtin.severity`, `moore.builtin.fopen`, `moore.builtin.fclose`, `moore.builtin.fflush`, `moore.builtin.fdisplay`, `moore.builtin.plusargs_test`, `moore.builtin.plusargs_value`, `moore.builtin.clog2`, `moore.builtin.ln`, `moore.builtin.log10`, `moore.builtin.exp`, `moore.builtin.sqrt`, `moore.builtin.floor`, `moore.builtin.ceil`, `moore.builtin.sin`, `moore.builtin.cos`, `moore.builtin.tan`, `moore.builtin.asin`, `moore.builtin.acos`, `moore.builtin.atan`, `moore.builtin.sinh`, `moore.builtin.cosh`, `moore.builtin.tanh`, `moore.builtin.asinh`, `moore.builtin.acosh`, `moore.builtin.atanh`, `moore.builtin.size`.

The builtins also include `moore.builtin.abs`, `moore.builtin.atan2`, `moore.builtin.hypot`, `moore.builtin.min`, `moore.builtin.max` and `moore.builtin.readmem`. A simulation task that initializes memory from a file does not imply a hardware file reader.

### Scanning input

Follow the cursor. `moore.scan.begin_fscanf` starts from a file and `moore.scan.begin_sscanf` starts from a string. A format such as an integer, a separator, then another integer needs two successful conversions. `moore.scan.literal` checks the separator; it is not a third number. `moore.scan.end` produces the match count. If only the first number matched, using the second destination as though it had been populated is a testbench bug.

The conversion and matching steps include `moore.scan.int`, `moore.scan.real`, `moore.scan.time`, `moore.scan.char`, `moore.scan.str`, `moore.scan.unformatted` and `moore.scan.hier_path_match`. Look at the remaining cursor passed to the next operation as well as the value produced.

### Classes, VTables, and DPI

These operations preserve SystemVerilog class structure, virtual dispatch, and DPI-C imports:

`moore.class.propertydecl`, `moore.class.methoddecl`, `moore.class.classdecl`, `moore.class.new`, `moore.class.upcast`, `moore.vtable.load_method`, `moore.vtable`, `moore.vtable_entry`, `moore.func.dpi`, `moore.func.dpi.call`.

### String Methods

These operations model SystemVerilog string methods:

`moore.string.len`, `moore.string.put`, `moore.string.get`, `moore.string.toupper`, `moore.string.tolower`, `moore.string.compare`, `moore.string.icompare`, `moore.string.substr`, `moore.string.atoi`, `moore.string.atohex`, `moore.string.atooct`, `moore.string.atobin`, `moore.string.atoreal`, `moore.string.itoa`, `moore.string.hextoa`, `moore.string.octtoa`, `moore.string.bintoa`, `moore.string.realtoa`, `moore.string.concat`.

## Transformations and conversions

| Pass | Role |
| --- | --- |
| `moore-simplify-procedures` | Inserts local shadow variables for module-level variables modified by procedures so later mem2reg-style promotion can simplify procedure bodies. |
| `moore-simplify-refs` | Splits aggregate assignment left-hand sides and simplifies hard-to-lower references such as concatenated references and dynamic queue element references. |
| `moore-create-vtables` | Computes `moore.vtable` operations from class declarations before symbol dead-code elimination can remove needed class symbols. |
| `convert-moore-to-core` | Lowers Moore to CIRCT core dialects such as `comb`, `hw`, `llhd`, `cf`, `scf`, `math`, `llvm`, `sim`, and `verif`. |

## How the Lowering Flow Works

A typical Moore flow starts after SystemVerilog import. The design is parsed, type checked, elaborated, and represented with `moore` types and operations. At this point, the IR still remembers source-level concepts such as procedures, classes, timing controls, queues, DPI calls, and four-state logic.

Then Moore-specific simplification passes resolve awkward source-level constructs. `moore-simplify-procedures` helps procedural code become easier to optimize. `moore-simplify-refs` breaks aggregate references into simpler pieces. `moore-create-vtables` materializes virtual dispatch tables so class methods can be lowered without re-solving class hierarchy semantics later.

Finally, `convert-moore-to-core` translates the high-level SystemVerilog model into smaller CIRCT dialects. Arithmetic and hardware structure move toward `comb` and `hw`. Simulation and DPI concepts move toward `sim`. Verification concepts move toward `verif`. Control flow can use `cf` and `scf`, and lower-level math or LLVM IR can appear where appropriate.

## A debugging experiment

Swap the two destinations to `{payload, tag}`, leaving the widths
unchanged. For the same `10110110` byte, split it as `10110 110`.
The payload is 22 and the tag is 6. **Only one observable number
changed** for that input, even though both extractions moved. Try
`8'hA3` as well: the original is `5, 3` in tag/payload order and
the swapped version is `3, 20`. Check the extract offsets in both files.

If those offsets are already wrong in Moore, inspect signedness,
packed ranges and the elaborated assignment. If they are right but
the outputs change too early, open [the LLHD dump](circt-llhd.md) and
trace the event and drive timing. In the final HW dump this example
has two `comb.extract` operations feeding two `seq.firreg` operations.
At that level it is much harder to infer that both destinations came
from a single concatenated lvalue.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Moore/Moore.td)
- [Source procedures and their imported form](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/ImportVerilog/procedures.sv)
- [One concatenated reference split into individual assignments](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Moore/simplify-refs.mlir)
- [Local storage for procedural simplification](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Moore/simplify-procedures.mlir)
- [Input scanning and match counts](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Moore/MooreOps.td#L2917)
- [Moore operations lowered into core dialects](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/MooreToCore/basic.mlir)
