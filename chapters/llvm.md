# `llvm` Dialect

You wrote a function with three arguments. A colleague tries to
call the compiled function from C, passing a pointer, an index and
an increment. The first load reads the wrong address. The code
compiled and linked. What went wrong?

A [memref](memref.md) is more than a pointer. At some point the
compiler must decide how to pass its layout to another function.
The LLVM dialect is an excellent place to **inspect that decision**.
It still has MLIR operations, attributes, blocks and verifiers, but
now the types and instructions describe a program close to LLVM IR.
A high-level buffer has become a particular representation. Callers
must use the same one.

## Follow a single update to native code

[record.mlir](../examples/record.mlir) adds a deposit to a counter
and returns its **previous** value. Starting with `[3, 10, 2, 6]`,
a deposit of 7 at index 1 should return 10 and leave 17 in memory.
Returning 17 is a plausible bug: checking just the buffer will not
catch it. Assume a valid, writable, contiguous buffer, an in-bounds
index and no conflicting concurrent access.

```mlir
func.func @record(%p: memref<?xi32>, %i: index, %inc: i32) -> i32 {
  %old = memref.load %p[%i] : memref<?xi32>
  %new = arith.addi %old, %inc : i32
  memref.store %new, %p[%i] : memref<?xi32>
  return %old : i32
}
```

```bash
mlir-opt examples/record.mlir --convert-to-llvm -o record-llvm.mlir
mlir-translate --mlir-to-llvmir record-llvm.mlir -o record.ll
```

Stop after the first command. The type `!llvm.ptr` and the
operation `llvm.func` tell you that `record-llvm.mlir` is **still
MLIR**. The second command changes representation, producing a
`define` in LLVM IR. It doesn't decide how to represent the
memref; by then that choice has already been made.

### Where the four extra arguments came from

Here is the default lowering observed for this case with 64-bit
indices. The function in `record.ll` begins like this:

```llvm
define i32 @record(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4, i64 %5, i32 %6) {
```

| Incoming argument | Meaning | In our call |
|---|---|---|
| `%0` | Pointer to the allocation, needed for ownership operations | `a` |
| `%1` | Aligned pointer used as the address base | `a` |
| `%2` | Offset in elements | 0 |
| `%3` | Size of the only dimension | 4 |
| `%4` | Stride in elements | 1 |
| `%5` | The explicit index `%i` | 1 |
| `%6` | The explicit increment `%inc` | 7 |

The first five together implement **one** argument. The lowered
body reconstructs an aggregate with `llvm.insertvalue`. It can
start from poison because it fills the required fields before
reading them. Look for `extractvalue` of field 1, then follow the
pointer through `getelementptr` to the load. The address operation
calculates a pointer; only the load reads the data. With `i32`
elements on this target, index 1 advances four bytes, not one.

Why doesn't the generated function multiply the index by argument
4? The original identity layout already promised unit stride and
zero offset. The calling convention carries fields this particular
body need not consult. Passing 2 as the stride doesn't change the
type's contract. If a slice really skips every other element, give
the memref a compatible strided layout before converting it.

The size field is not an automatic bounds check, either. This
lowering can use `inbounds` because the original access required a
valid index. Supplying 4 for the index of a four-element array is
not a valid way to test out-of-range behavior. Test the check
that guards the access instead; see [SMT](smt.md).

## Core concepts

### LLVM Dialect Mirrors LLVM IR

The dialect documentation states that LLVM dialect operation semantics should
match LLVM IR instruction semantics. If an LLVM dialect operation and its LLVM
IR counterpart disagree, that is treated as a bug.

Examples:

| LLVM dialect op | LLVM IR idea |
| --- | --- |
| `llvm.add` | Integer add |
| `llvm.fadd` | Floating-point add |
| `llvm.br` | Unconditional branch |
| `llvm.cond_br` | Conditional branch |
| `llvm.load` | Load from pointer |
| `llvm.store` | Store to pointer |
| `llvm.call` | Function call |
| `llvm.return` | Return instruction |
| `llvm.mlir.global` | Global variable |
| `llvm.func` | Function |

### MLIR Block Arguments Replace LLVM PHI Nodes

LLVM IR has `phi` instructions. MLIR uses block arguments instead. The `llvm`
dialect therefore has no `llvm.phi` operation.

```mlir
^then:
  llvm.br ^merge(%x : i32)

^else:
  llvm.br ^merge(%y : i32)

^merge(%v : i32):
  llvm.return %v : i32
```

The block argument `%v` plays the role that a PHI node would play in LLVM IR.

### `llvm.mlir.*` Operations are MLIR Modeling Helpers

Constants, `undef`, poison, null pointers and global addresses can
appear directly as operands in LLVM IR. MLIR models them as
ordinary SSA-producing operations. These helper operations are prefixed with
`llvm.mlir.`:

```mlir
%c42 = llvm.mlir.constant(42 : i32) : i32
%p = llvm.mlir.poison : i64
%u = llvm.mlir.undef : !llvm.struct<(i32, f32)>
%z = llvm.mlir.zero : !llvm.ptr
%addr = llvm.mlir.addressof @global : !llvm.ptr
```

They are not normal LLVM IR instruction names; they are MLIR's way to model
LLVM IR values safely.

### Data Layout and Target Triple

LLVM modules can carry target information:

```mlir
module attributes {
  llvm.data_layout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128",
  llvm.target_triple = "x86_64-unknown-linux-gnu"
} {
  // llvm.func, globals, metadata, and other operations
}
```

These attributes affect type conversion, especially `index` width, pointer
layout, memref descriptor layout, and target ABI assumptions.

### LLVM-Compatible Types

The LLVM dialect uses built-in MLIR types when they already match LLVM IR:

| Compatible built-in type | Example |
| --- | --- |
| Signless integers | `i1`, `i32`, `i64` |
| Floating-point types | `f16`, `bf16`, `f32`, `f64`, `f80`, `f128` |
| One-dimensional vectors | `vector<4xi32>`, `vector<[4]xf32>` |
| Tokens | MLIR token type |

Additional LLVM dialect types cover LLVM concepts that built-in MLIR types do
not cover:

| Type | Meaning |
| --- | --- |
| `!llvm.ptr` / `!llvm.ptr<addrspace>` | Opaque pointer, optionally with address space. |
| `!llvm.array<N x T>` | Fixed-size LLVM array. |
| `!llvm.func<result (args...)>` | LLVM function type. |
| `!llvm.struct<(...)>` | Literal struct type. |
| `!llvm.struct<"name", (...)>` | Identified struct type. |
| `!llvm.struct<"name", opaque>` | Opaque identified struct type. |
| `!llvm.target<...>` | LLVM target extension type. |
| `!llvm.x86_amx` | x86 AMX tile type. |
| `!llvm.ppc_fp128` | PowerPC 128-bit floating type. |
| `!llvm.byte` | LLVM byte type used by the dialect. |
| `!llvm.metadata` | Metadata value type for rare metadata-as-value cases. |
| `!llvm.void` | Void result type for LLVM function types. |

## Operations

::: {.op-index dialect="llvm"}
:::

The lookup contains 323 operations. Of these, 83 are base operations
and 240 are named `llvm.intr.*` wrappers. These counts describe
the MLIR operation definitions, not the number of possible calls
or the number of instructions on a target processor.

### Essential Operation Groups

| Group | Operations |
| --- | --- |
| Integer arithmetic | `llvm.add`, `llvm.sub`, `llvm.mul`, `llvm.sdiv`, `llvm.udiv`, `llvm.srem`, `llvm.urem`, `llvm.and`, `llvm.or`, `llvm.xor`, `llvm.shl`, `llvm.ashr`, `llvm.lshr` |
| Floating arithmetic | `llvm.fadd`, `llvm.fsub`, `llvm.fmul`, `llvm.fdiv`, `llvm.frem`, `llvm.fneg` |
| Comparisons and select | `llvm.icmp`, `llvm.fcmp`, `llvm.select` |
| Casts | `llvm.trunc`, `llvm.zext`, `llvm.sext`, `llvm.fptrunc`, `llvm.fpext`, `llvm.fptosi`, `llvm.fptoui`, `llvm.sitofp`, `llvm.uitofp`, `llvm.ptrtoint`, `llvm.ptrtoaddr`, `llvm.inttoptr`, `llvm.bitcast`, `llvm.addrspacecast` |
| Memory | `llvm.alloca`, `llvm.load`, `llvm.store`, `llvm.getelementptr`, `llvm.fence`, `llvm.atomicrmw`, `llvm.cmpxchg` |
| Control flow | `llvm.br`, `llvm.cond_br`, `llvm.switch`, `llvm.indirectbr`, `llvm.return`, `llvm.unreachable` |
| Calls and exceptions | `llvm.call`, `llvm.invoke`, `llvm.resume`, `llvm.landingpad`, `llvm.call_intrinsic`, `llvm.inline_asm`, `llvm.va_arg` |
| Aggregate/vector | `llvm.extractvalue`, `llvm.insertvalue`, `llvm.extractelement`, `llvm.insertelement`, `llvm.shufflevector` |
| Functions/globals/symbols | `llvm.func`, `llvm.mlir.global`, `llvm.mlir.addressof`, `llvm.mlir.alias`, `llvm.mlir.ifunc`, `llvm.blockaddress`, `llvm.blocktag`, `llvm.dso_local_equivalent` |
| Metadata and module entities | `llvm.module_flags`, `llvm.named_metadata`, `llvm.linker_options`, `llvm.mlir.metadata_as_value`, `llvm.comdat`, `llvm.comdat_selector`, `llvm.mlir.global_ctors`, `llvm.mlir.global_dtors` |
| MLIR modeling helpers | `llvm.mlir.constant`, `llvm.mlir.undef`, `llvm.mlir.poison`, `llvm.mlir.zero`, `llvm.mlir.none` |

### One intrinsic, two ways to express it

How many bits are set in 13? Its binary representation ends
in `1101`, so the answer is 3. LLVM calls this operation
*population count*. Here is the general intrinsic call form:

```mlir
llvm.func @population(%x: i32) -> i32 {
  %n = llvm.call_intrinsic "llvm.ctpop"(%x) : (i32) -> i32
  llvm.return %n : i32
}
```

For the named wrapper, replace just the assignment with:

```mlir
%n = llvm.intr.ctpop(%x) : (i32) -> i32
```

Run either complete function through
`mlir-translate --mlir-to-llvmir`. Both produce a call to
`@llvm.ctpop.i32`. The type suffix identifies the overload.
The two ways to spell the operation in MLIR are not two
different algorithms. A transformation matching the concrete
`llvm.intr.ctpop` operation, however, will not automatically
match every `llvm.call_intrinsic` by name. When a pattern
misses its target, check the operation **before** translation.

Do not infer an MLIR operation name by prepending `llvm.intr.`
to an arbitrary LLVM intrinsic. Search the lookup first.
Useful groupings are:

| Search term | Question to ask |
|:--|:--|
| `coro.` | Which part of a coroutine's frame, suspension or destruction is being modeled? |
| `experimental.constrained.` | Which exception behavior and, where applicable, rounding mode have to survive lowering? |
| `vector.reduce.` | Which elements contribute to this scalar and what arithmetic combines them? |
| `vp.reduce.` | How do the mask and explicit vector length limit the contributing lanes? |
| `maximumnum` | Does the operation order signed zeros while preferring a number to a single NaN? Compare [Arith](arith.md). |

A target-specific lowering can introduce another namespace
such as [NVVM](nvvm.md) or [ROCDL](rocdl.md). Both use
LLVM-compatible types, but the target contributes its own
translation rules and hardware restrictions.

## Attributes, Types, and Enums

The LLVM dialect has many attributes because LLVM IR uses metadata and flags
heavily. Beginners should first recognize these categories:

| Category | Examples |
| --- | --- |
| ABI and symbol behavior | `CConvAttr`, `LinkageAttr`, `Visibility`, `UnnamedAddr`, `TailCallKindAttr`, `UWTableKindAttr` |
| Atomics and memory | `AtomicOrdering`, `AtomicBinOp`, `MemoryEffectsAttr`, `DereferenceableAttr`, `AccessGroupAttr` |
| Arithmetic flags | `FastmathFlags`, `IntegerOverflowFlags`, `GEPNoWrapFlags` |
| Comparisons | `ICmpPredicate`, `FCmpPredicate` |
| Loop metadata | `LoopAnnotationAttr`, `LoopVectorizeAttr`, `LoopUnrollAttr`, `LoopInterleaveAttr`, `LoopPipelineAttr`, `LoopLICMAttr` |
| Debug information | `DICompileUnitAttr`, `DISubprogramAttr`, `DILocalVariableAttr`, `DIExpressionAttr`, `DIFileAttr`, and related `DI*` attributes |
| TBAA and aliasing | `TBAARootAttr`, `TBAATypeDescriptorAttr`, `TBAATagAttr`, `AliasScopeAttr`, `AliasScopeDomainAttr` |
| Module metadata | `ModuleFlagAttr`, `ModuleFlagCGProfileEntryAttr`, `ModuleFlagProfileSummaryAttr`, `DependentLibrariesAttr`, `TargetAttr` |
| MLIR helper values | `PoisonAttr`, `UndefAttr`, `ZeroAttr`, `MDNodeAttr`, `MDStringAttr`, `MDConstantAttr` |

Generated attribute definitions in this revision:

```text
CConvAttr
ComdatAttr
FramePointerKindAttr
AccessGroupAttr
AddressSpaceAttr
AliasScopeAttr
AliasScopeDomainAttr
BlockAddressAttr
BlockTagAttr
ConstantRangeAttr
DIAnnotationAttr
DIBasicTypeAttr
DICommonBlockAttr
DICompileUnitAttr
DICompositeTypeAttr
DIDerivedTypeAttr
DIExpressionAttr
DIExpressionElemAttr
DIFileAttr
DIGenericSubrangeAttr
DIGlobalVariableAttr
DIGlobalVariableExpressionAttr
DIImportedEntityAttr
DILabelAttr
DILexicalBlockAttr
DILexicalBlockFileAttr
DILocalVariableAttr
DIModuleAttr
DINamespaceAttr
DINullTypeAttr
DIStringTypeAttr
DISubprogramAttr
DISubrangeAttr
DISubroutineTypeAttr
DSOLocalEquivalentAttr
DenormalFPEnvAttr
DependentLibrariesAttr
DereferenceableAttr
MDConstantAttr
MDFuncAttr
MDNodeAttr
MDStringAttr
MMRATagAttr
MemoryEffectsAttr
PoisonAttr
TBAAMemberAttr
TBAARootAttr
TBAATagAttr
TBAATypeDescriptorAttr
TargetAttr
TargetFeaturesAttr
UndefAttr
VScaleRangeAttr
VecTypeHintAttr
ZeroAttr
LinkageAttr
LoopAnnotationAttr
LoopDistributeAttr
LoopInterleaveAttr
LoopLICMAttr
LoopPeeledAttr
LoopPipelineAttr
LoopUnrollAndJamAttr
LoopUnrollAttr
LoopUnswitchAttr
LoopVectorizeAttr
ModuleFlagAttr
ModuleFlagCGProfileEntryAttr
ModuleFlagProfileSummaryAttr
ModuleFlagProfileSummaryDetailedAttr
TailCallKindAttr
UWTableKindAttr
WorkgroupAttributionAttr
```

Generated enum families include:

```text
AsmDialect
AtomicBinOp
AtomicOrdering
CConv
Comdat
DIFlags
DISubprogramFlags
DenormalModeKind
FCmpPredicate
FPExceptionBehavior
FastmathFlags
FramePointerKind
GEPNoWrapFlags
ICmpPredicate
IntegerOverflowFlags
DIEmissionKind
DINameTableKind
ProfileSummaryFormatKind
Linkage
ModFlagBehavior
ModRefInfo
RoundingMode
TailCallKind
UWTableKind
UnnamedAddr
Visibility
```

## Transformations

There are two kinds of transformations to know: transformations that produce
the LLVM dialect and transformations that clean up or prepare LLVM dialect IR
for export.

### Producing LLVM Dialect IR

| Pass | Purpose |
| --- | --- |
| `convert-to-llvm` | Generic conversion pass that asks dialects for their `ConvertToLLVMPatternInterface` patterns. |
| `convert-func-to-llvm` | Converts `func.func`, calls, and returns to `llvm.func`, `llvm.call`, and `llvm.return`. |
| `convert-cf-to-llvm` | Converts ControlFlow dialect branch operations to LLVM branch operations. |
| `convert-arith-to-llvm` | Converts supported `arith` operations to LLVM dialect operations. |
| `convert-index-to-llvm` | Lowers `index` dialect operations to LLVM operations. |
| `finalize-memref-to-llvm` | Converts MemRef operations and descriptors to LLVM dialect operations. |
| `convert-vector-to-llvm` | Lowers vector operations to LLVM dialect operations or LLVM intrinsics. |
| `convert-math-to-llvm` | Converts supported `math` operations to LLVM dialect operations or intrinsics. |
| `convert-complex-to-llvm` | Converts complex-number operations to LLVM-compatible forms. |
| `convert-ub-to-llvm` | Converts `ub.poison` and `ub.unreachable` to LLVM dialect operations. |
| `gpu-to-llvm` and `lower-host-to-llvm` | Lower host-side GPU runtime calls and launch code. |
| `convert-spirv-to-llvm` | Converts SPIR-V dialect to LLVM dialect. |
| `convert-openmp-to-llvm` | Converts OpenMP operations to OpenMP operations using LLVM dialect values. |

### Preparing LLVM Dialect IR

| Pass | Purpose |
| --- | --- |
| `set-llvm-module-datalayout` | Attaches an LLVM data layout string to a module. |
| `reconcile-unrealized-casts` | Removes no-op `unrealized_conversion_cast` operations left by staged conversions. |
| `llvm-legalize-for-export` | Rewrites LLVM dialect IR into a form that can be translated to LLVM IR. |
| `llvm-add-comdats` | Adds COMDATs to linkonce/linkonce_odr functions. |
| `llvm-request-c-wrappers` | Marks builtin functions so conversion emits C wrappers. |
| `llvm-use-default-visibility` | Updates default symbol visibility to hidden or protected. |
| `ensure-debug-info-scope-on-llvm-func` | Adds debug-info subprogram attributes for line-table emission. |
| `mem2reg` | Promotes eligible LLVM `alloca` memory slots to SSA values through memory slot interfaces. |
| `sroa` | Breaks aggregate LLVM memory slots into smaller slots when safe. |

## Conversions and lowering

A common CPU lowering path looks like this:

```text
func + arith + memref + scf + cf + vector + math
  -> lower-affine / convert-scf-to-cf / expand-strided-metadata as needed
  -> convert-arith-to-llvm
  -> convert-index-to-llvm
  -> convert-cf-to-llvm
  -> convert-func-to-llvm
  -> finalize-memref-to-llvm
  -> convert-vector-to-llvm
  -> convert-math-to-llvm
  -> reconcile-unrealized-casts
  -> llvm-legalize-for-export
  -> mlir-translate --mlir-to-llvmir
  -> LLVM optimization and code generation
```

The exact order depends on the source dialects and target. The key idea is that
conversion is progressive: one pass can convert some operations while leaving
others in place, using temporary `unrealized_conversion_cast` operations between
old and new type systems.

Important type conversions:

| Source type | LLVM dialect form |
| --- | --- |
| `index` | Integer whose width comes from data layout or pass option. |
| `complex<T>` | `!llvm.struct<(T, T)>` after element conversion. |
| `memref<...>` | Descriptor struct containing allocated pointer, aligned pointer, offset, sizes, and strides. |
| `memref<*xT>` | Unranked descriptor with rank and pointer to ranked descriptor. |
| Multiple function results | Packed into an LLVM struct result. |
| No function result | `!llvm.void` in the LLVM function type. |

Important outgoing conversion:

```shell
mlir-translate --mlir-to-llvmir input.mlir
```

The translation registers the LLVM dialect to LLVM IR translation interface,
then builds an LLVM `Module`.

## More examples

The target triple names a particular platform. This function adds one
without making a no-wrap promise:

```mlir
module attributes {
  llvm.data_layout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128",
  llvm.target_triple = "x86_64-unknown-linux-gnu"
} {
  llvm.func @add_one(%arg0: i32) -> i32 {
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %sum = llvm.add %arg0, %c1 : i32
    llvm.return %sum : i32
  }
}
```

The symbol names storage. Taking its address and loading through
that pointer are separate steps:

```mlir
llvm.mlir.global internal @counter(0 : i32) : i32

llvm.func @load_counter() -> i32 {
  %addr = llvm.mlir.addressof @counter : !llvm.ptr
  %value = llvm.load %addr : !llvm.ptr -> i32
  llvm.return %value : i32
}
```

Follow each branch to `^merge`. The value received there depends on
which predecessor ran:

```mlir
llvm.func @select_branch(%cond: i1, %a: i32, %b: i32) -> i32 {
  llvm.cond_br %cond, ^then(%a : i32), ^else(%b : i32)

^then(%x: i32):
  llvm.br ^merge(%x : i32)

^else(%y: i32):
  llvm.br ^merge(%y : i32)

^merge(%v: i32):
  llvm.return %v : i32
}
```

## Link the result and check both answers

The small [C++ caller](../examples/check-update.cpp) declares
`record` with the seven arguments above and C linkage. It also
calls a source-level implementation from [EmitC](emitc.md). Use
the two intermediate files from the start of this chapter, a
host-targeting `llc`, and a C++ compiler on a compatible 64-bit
host. Run from a working copy of the examples:

```bash
llc -filetype=obj record.ll -o record.o
mlir-translate --mlir-to-cpp examples/deposit.mlir -o deposit.cpp
c++ -std=c++17 examples/check-update.cpp deposit.cpp record.o -o check-update
./check-update
```

Expected output:

```text
record: 10 -> 17; deposit: 10 -> 17
```

The caller checks the return values and all four elements of both
arrays. The two interfaces are intentionally different, and the
experiment uses small positive values so both implementations
agree. It is a demonstration of one ABI, not a portable declaration
for every function lowered from a memref.

If a change in target, index width, wrapper generation or calling
convention changes the emitted signature, reconsider the caller
before running it. For a public API, a C wrapper or an explicit
stable interface is usually preferable to asking callers to know
this internal layout. See the
[conversion conventions](https://mlir.llvm.org/docs/TargetLLVMIR/#calling-conventions)
and compare the [data layout](dlti.md) in your own build.

## Common mistakes

- There is no `llvm.phi`. Use block arguments on destination blocks.
- `llvm.mlir.constant`, `llvm.mlir.undef`, `llvm.mlir.poison`, and
  `llvm.mlir.zero` are MLIR modeling operations, not ordinary LLVM IR
  instructions.
- `!llvm.ptr` is opaque; pointee type information belongs on operations such as
  `llvm.load`, `llvm.store`, and `llvm.getelementptr`.
- Type conversion must be consistent. Mixing different index bitwidth choices
  in one lowering pipeline is a common source of broken IR.
- `memref` lowering creates descriptors. Do not hand-write descriptors unless
  you are deliberately working at ABI level.
- Staged conversions may leave `unrealized_conversion_cast` operations. Run
  `reconcile-unrealized-casts` once enough of the IR has been converted.
- `llvm-legalize-for-export` is often needed before translating to LLVM IR.
- LLVM dialect supports metadata as structured MLIR attributes. Incorrect debug
  info, TBAA, alias scopes, or module flags can make export fail.
- Target-specific intrinsics usually do not belong in the base `llvm` dialect.
  Look for `rocdl`, `nvvm`, `x86`, `arm_neon`, `arm_sve`, or `arm_sme`.

## Source references

Use these files in the LLVM repo when you need exact behavior:

| Topic | Files |
| --- | --- |
| Dialect definition | [`mlir/include/mlir/Dialect/LLVMIR/LLVMDialect.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/LLVMDialect.td) |
| Base operations | [`mlir/include/mlir/Dialect/LLVMIR/LLVMOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/LLVMOps.td) |
| Intrinsic operations | [`mlir/include/mlir/Dialect/LLVMIR/LLVMIntrinsicOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/LLVMIntrinsicOps.td) |
| Operation base classes | [`mlir/include/mlir/Dialect/LLVMIR/LLVMOpBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/LLVMOpBase.td) |
| Types | [`mlir/include/mlir/Dialect/LLVMIR/LLVMTypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/LLVMTypes.td), [`mlir/lib/Dialect/LLVMIR/IR/LLVMTypes.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/LLVMIR/IR/LLVMTypes.cpp), [`mlir/lib/Dialect/LLVMIR/IR/LLVMTypeSyntax.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/LLVMIR/IR/LLVMTypeSyntax.cpp) |
| Attributes and enums | [`mlir/include/mlir/Dialect/LLVMIR/LLVMAttrDefs.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/LLVMAttrDefs.td), [`mlir/include/mlir/Dialect/LLVMIR/LLVMEnums.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/LLVMEnums.td), [`mlir/lib/Dialect/LLVMIR/IR/LLVMAttrs.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/LLVMIR/IR/LLVMAttrs.cpp) |
| Dialect implementation | [`mlir/lib/Dialect/LLVMIR/IR/LLVMDialect.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/LLVMIR/IR/LLVMDialect.cpp) |
| Memory slot support | [`mlir/lib/Dialect/LLVMIR/IR/LLVMMemoryOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/LLVMIR/IR/LLVMMemoryOps.cpp) |
| LLVM dialect transforms | [`mlir/include/mlir/Dialect/LLVMIR/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/Transforms/Passes.td), [`mlir/lib/Dialect/LLVMIR/Transforms`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/LLVMIR/Transforms) |
| Conversion pass declarations | [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td) |
| LLVM IR export | [`mlir/include/mlir/Target/LLVMIR/Export.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Target/LLVMIR/Export.h), [`mlir/lib/Target/LLVMIR/ModuleTranslation.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVMIR/ModuleTranslation.cpp) |
| LLVM dialect translation | [`mlir/include/mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h), [`mlir/lib/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.cpp) |
| LLVM IR import | [`mlir/include/mlir/Target/LLVMIR/Import.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Target/LLVMIR/Import.h), [`mlir/lib/Target/LLVMIR/ModuleImport.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVMIR/ModuleImport.cpp) |
| Main docs | [`mlir/docs/Dialects/LLVM.md`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/Dialects/LLVM.md), [`mlir/docs/TargetLLVMIR.md`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/TargetLLVMIR.md) |
| Dialect tests | [`mlir/test/Dialect/LLVMIR`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/LLVMIR) |
| Conversion tests | `mlir/test/Conversion/*ToLLVM`, [`mlir/test/Conversion/LLVMCommon`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/LLVMCommon) |
