# CIRCT `emit` Dialect

Your generated Verilog is correct, but the simulator reports
“unknown module.” The compile command reads `sources.f`, which still
points at yesterday's output file. The module and the file list
were generated independently, and only one of them knew that the
filename changed.

The `emit` dialect describes **how to package an output** while
module names and symbols are still available. It can put a module
in a named file, arrange for supporting declarations to precede
it, and list that file in a manifest. This solves a different
problem from [EmitC](emitc.md), which represents constructs in a
target programming language.

## Three names for one deliverable

[files.mlir](../examples/circt/files.mlir) contains a one-bit
inverter. The logic is ordinary [Comb](circt-comb.md). Everything
below the module controls the files a consumer receives.

```mlir
hw.module private @Flip(in %x: i1, out y: i1) {
  %one = hw.constant true
  %result = comb.xor %x, %one : i1
  hw.output %result : i1
}

emit.file "invert.sv" sym @rtl {
  emit.verbatim "// One-bit inverter"
  emit.ref @Flip
}
emit.file_list "sources.f", [@rtl] sym @sources
```

Trace the references from the bottom up. `sources.f` lists `@rtl`.
That symbol refers to a file whose current path is `invert.sv`. The
file's body refers to `@Flip`, the symbol for the hardware module.

| Name | Known to | Can change without changing the other two? |
|:--|:--|:--|
| `@Flip` | The IR symbol table and module exporter | Yes, if references follow the rename. |
| `@rtl` | The IR file-list operation | Yes, if its symbolic uses are updated. |
| `invert.sv` | The filesystem and the simulator | Yes; the file list obtains this path from `@rtl`. |

`emit.ref` does **not** instantiate another inverter. It selects
where the existing definition will be printed. An instance belongs
inside the design and is represented with `hw.instance`.

## Generate the files and consume the list

Use a new output directory so a stale file cannot hide a missing
reference. These commands check the generated list with Icarus
Verilog. Its null target elaborates the selected top without
producing a simulator executable.

```bash
firtool examples/circt/files.mlir --format=mlir --strip-debug-info \
  --split-verilog -o pieces/
cat pieces/sources.f
(cd pieces && iverilog -g2012 -s Flip -t null -f sources.f)
```

`sources.f` contains exactly `invert.sv`. The path is relative; the
subshell enters `pieces` to resolve it. The separate default
`filelist.f` may be empty in this example. We requested our own list
and explicitly placed the private module. Inspect the named list,
not the first file ending in `.f`.

In `invert.sv`, the comment appears before the module and the
assignment is equivalent to `assign y = ~x;`. The assignment was
generated from IR. By contrast, `emit.verbatim` inserted the
comment literally. Prefer the structural operation for logic:
the compiler can type-check it, simplify it and follow its uses.
It cannot infer that a comment or an opaque string contains a
reference that should change with the circuit.

## Operation reference

::: {.op-index dialect="emit"}
:::

## Core Model

`emit` has no custom types. Its power comes from symbol-aware operations and regions. `emit.file` and `emit.fragment` are containers. `emit.ref` and `emit.file_list` use symbol references. Other dialects can attach an `emit.fragments` attribute to request that named fragments be emitted before an operation.

This makes `emit` a layout layer over the rest of the IR. A hardware module still belongs to `hw`, a SystemVerilog construct still belongs to `sv`, and logic still belongs to `comb` or another behavior dialect. `emit` answers a different question: where should this text or referenced operation appear in the final output?

## File and File List Ops

`emit.file` represents the contents of one emitted file. It has a file name attribute, an optional symbol name, and a single body region. Operations nested in the body are emitted into that file. The optional symbol lets other operations refer to the file.

A typical use is to create an additional SystemVerilog or collateral file alongside normal module output. The body might contain `emit.verbatim` text or `emit.ref` references to existing targetable operations.

`emit.file_list` represents an emitted file list. It has a file name, an array of flat symbol references to files, and an optional symbol name. The emitted file list enumerates the paths of referenced files. This is useful for build systems and simulators that consume a list of generated sources rather than being handed every source path separately.

Together, `emit.file` and `emit.file_list` model output artifacts: files and lists of files.

## Fragments

`emit.fragment` is a named, module-level container for reusable output. A fragment can be referenced by an `emit.fragments` attribute on another operation. During emission, referenced fragments are inserted before the operation that requested them.

The important behavior is different in single-file and split-file modes. In single-file mode, a fragment is emitted at most once. In split-file emission, a fragment can appear before referencing operations in different files, but still at most once per file. This lets lowering passes create shared helper text without duplicating it unnecessarily.

Several CIRCT lowering paths use fragments for support code. For example, sequence-to-SystemVerilog and simulation-related lowering can attach fragment references to modules when generated output needs helper declarations or shared runtime snippets.

## Verbatim Text and References

`emit.verbatim` emits opaque text inline inside an `emit.file`. It is the simplest way to put exact text into an output file. It also supports symbol reference substitutions using placeholder syntax, so generated text can still refer to IR symbols rather than hard-coding every final name immediately.

`emit.ref` emits a referenced operation inline into the surrounding `emit.file`. It targets an operation by symbol. The set of operations that can be referenced and the exact emission rules are defined by `ExportVerilog`, not by the `emit` dialect itself. This is an important separation: `emit.ref` says "emit that thing here"; the exporter decides how that target is printed.

## Transformations and conversions

`strip-emit` removes top-level Emit dialect operations from a module. It also removes the `emit.fragments` attribute from non-Emit operations. This is useful in flows that need to discard output-packaging metadata before continuing with a pipeline that does not understand or want emission structure.

`export-verilog` and `export-split-verilog` are not Emit dialect passes, but they are the main consumers of Emit IR. `ExportVerilog` emits `emit.file` contents, resolves `emit.ref`, emits `emit.verbatim`, handles `emit.fragment`, and emits file lists from `emit.file_list`. The exporter reports an error if an operation references a fragment that cannot be found.

The reducer support includes the `emit-op-eraser` reduction pattern. This is used by `circt-reduce` to erase Emit dialect operations when doing so does not break inner-symbol references. It is not a normal optimization pass; it is a debugging reduction pattern for shrinking test cases.

## Test a rename and a broken reference

First change just the path `"invert.sv"` to `"negate.sv"`.
Generate into another fresh directory. The file list follows the
rename even though the reference `[@rtl]` has not changed. The
module inside is still named `Flip`, so the simulator still selects
`-s Flip`.

Now change the reference in the list to `[@bad]` without declaring
that symbol. The exporter reports `invalid symbol reference: @bad`.
That early failure is the advantage over handing a build system
an arbitrary hard-coded line of text.

Finally run `circt-opt examples/circt/files.mlir --strip-emit`.
The hardware module remains, but the comment, explicit output path
and named list are gone. Run this only where those collateral files
are no longer part of the required output. Functional equivalence
of two modules does not guarantee their build directories can be
used interchangeably.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Emit/Emit.td)
- [File bodies and named file lists](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/ExportVerilog/emit.mlir)
- [Shared preambles in single and split output](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/ExportVerilog/emit-fragment.mlir)
- [Unresolved fragments](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/ExportVerilog/emit-fragment-errors.mlir)
- [Discarding output structure](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Emit/strip-emit.mlir)
