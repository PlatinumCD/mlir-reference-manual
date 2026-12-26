# `dlti` Dialect

The input module says that an index occupies 32 bits. You run
LLVM conversion, open the result, and the function returns 64.
The layout attribute is still right there at the top of the file.
Which piece of information did the compiler actually use?

**Data Layout and Target Information** (`dlti`) gives an IR scope a
place to record facts about a target. A pass must also **query**
those facts and make its decisions from them. The distinction is
important in a compiler that runs on one machine, generates code
for another, and may process host and device modules in the same
compilation.

## Ask a question whose answer you can see

In [layout.mlir](../examples/layout.mlir), `index.sizeof` returns
the width of the index type in **bits**. The result is itself an
index. We can inspect both the numeric answer and the type chosen
to carry that answer.

```mlir
module attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i32>} {
  func.func @width() -> index {
    %w = index.sizeof
    return %w : index
  }
}
```

Run these two invocations separately.

```bash
mlir-opt examples/layout.mlir --convert-to-llvm
mlir-opt examples/layout.mlir --convert-to-llvm=dynamic
```

Here is what the build used for this manual prints, with the module
wrapper omitted.

| Conversion mode | Function result | Value returned |
|---|---|---|
| Default | `i64` | `llvm.mlir.constant(64 : i64)` |
| Dynamic | `i32` | `llvm.mlir.constant(32 : i32)` |

Both results are internally consistent. Only the second follows the
layout entry for this module. To understand why, read the
[LLVM conversion driver](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ConvertToLLVM/ConvertToLLVMPass.cpp).
The default path constructs a reusable type converter from the
context. The dynamic path obtains `DataLayoutAnalysis`, asks for the
layout at or above the operation, and builds its conversion options
using that layout.

The word *dynamic* describes how the compiler prepares the conversion.
It does not mean the compiled function queries the hardware at
runtime. In both outputs the function returns a constant.

## Check agreement across passes

Try a third command on the input.

```bash
mlir-opt examples/layout.mlir --convert-func-to-llvm
```

The return type becomes `i32` in this build, but `index.sizeof`
remains. There is a temporary cast to connect the two. Converting
the signature and converting the operation that produces the answer
are distinct responsibilities. If another pass later uses a default
width of 64, it can create the [mismatched cast chain](terminology/type-conversion.md)
that a cleanup cannot fix.

For a reproducible target test, check a value, a signature and a
caller. A test that only greps for `dlti.dl_spec` would have passed
on both original outputs. A test that only checks ordinary `i32`
arithmetic would never have asked an index-width question at all.

## Which facts belong together?

A layout fact changes the interpretation or representation of a
type: how large the type is, how it must be aligned, or how a
memory representation is arranged. A target preference helps a pass
choose among legal implementations. For example, a scheduling pass
might choose a tile size based on a cache capacity. An incorrect
alignment assumption can break an access. A poor tile size can
leave a valid program slow. Name the consumer and the consequences
before adding a key.

A device vector width of 128 bits corresponds to four 32-bit
elements or eight 16-bit elements. If a project stores a field
called `max_vector_op_width`, the writer and reader must agree
whether it counts bits, bytes or elements. The key spelling alone
cannot establish that agreement. For project-specific parameters,
document the units, the fallback when absent and which targets
supply the field.

## Respect scope when moving code

Outlining code into a [GPU module](gpu.md) changes its owner. Do
not bring a cached layout for the enclosing CPU module along with
the operations. Query the relevant scope again and check that any
nested specifications are compatible as required. If the chosen
representation changes at a host-device boundary, the code packing
the arguments and the code unpacking them must still agree.

These checks are the reason to study a dialect with no ordinary
computation operations. A few lines of attributes can influence
the size of every index in a function, but the evidence of that
influence is in the **lowered uses**.

## Core concepts

### Data Layout Scope

A data layout is scoped. An operation such as a module can carry a
`dlti.dl_spec` attribute. Queries inside that scope use the nearest relevant
layout and combine it with enclosing layouts when needed.

This matters for nested modules and device code. An outer module may describe
host facts while an inner module or GPU module describes device facts.

### Data Layout Specification

A data layout specification is a set of entries:

```mlir
#dlti.dl_spec<
  index = 32 : i32,
  "dlti.endianness" = "little"
>
```

Each entry has a key and a value. The key can be a type, such as `index` or
`i32`, or a string identifier, such as `"dlti.endianness"`.

### DLTI Map

`#dlti.map` is a generic nested key-value map. It is useful for arbitrary
target information that still needs query semantics.

```mlir
module <{
  dlti = #dlti.map<
    "CPU" = #dlti.map<"L1_cache_size_in_bytes" = 4096 : i32>,
    "GPU" = #dlti.map<"max_vector_op_width" = 128 : i32>
  >
}> {
}
```

### Target System and Target Device Specs

`#dlti.target_system_spec` describes a system containing one or more named
devices. Each device maps to a `#dlti.target_device_spec`.

```mlir
module attributes {
  dlti.target_system_spec = #dlti.target_system_spec<
    "CPU" = #dlti.target_device_spec<
      "L1_cache_size_in_bytes" = 4096 : ui32>,
    "GPU" = #dlti.target_device_spec<
      "max_vector_op_width" = 128 : i64>
  >
} {
}
```

This is useful when one IR module carries information for multiple execution
targets.

### DataLayout Analysis

`DataLayoutAnalysis` builds `DataLayout` objects for scopes and lets passes
query layout facts. Conversions to LLVM use this when they need to decide type
sizes, alignments, and `index` bitwidth.

## Operations

The `dlti` dialect does not define ordinary payload operations in this revision.
Its primary IR surface is attributes.

There is one closely related transform operation:

| Operation | Dialect | Purpose |
|---|---|---|
| `transform.dlti.query` | `transform` | Query DLTI information attached to payload IR and return the associated attribute as a transform parameter. |

Because the operation name is `transform.dlti.query`, it belongs to the
Transform dialect extension, not to the payload `dlti` dialect itself.

### `transform.dlti.query`

This op takes a handle to payload IR and a list of keys. It walks from the
target operation to the closest DLTI-queryable attribute or ancestor and
returns the matched attribute as a transform parameter.

Example:

```mlir
module <{dlti = #dlti.map<"test.id" = 42 : i32>}> {
  func.func private @f()
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%arg: !transform.any_op) {
    %funcs = transform.structured.match ops{["func.func"]} in %arg
      : (!transform.any_op) -> !transform.any_op
    %module = transform.get_parent_op %funcs
      : (!transform.any_op) -> !transform.any_op
    %param = transform.dlti.query ["test.id"] at %module
      : (!transform.any_op) -> !transform.any_param
    transform.debug.emit_param_as_remark %param, "id =" at %module
      : !transform.any_param, !transform.any_op
    transform.yield
  }
}
```

Run this pair of modules with `mlir-opt --transform-interpreter`.
The remark is `id = 42 : i32`. In this revision the query
uses the inherent `dlti` property. Attaching a map under an
arbitrary attribute name is not equivalent. Compare the
[Open MPI handle selection](mpi.md) for a case where a missing
key changes which runtime can use the generated code.

The query can also use type keys:

```mlir
%param = transform.dlti.query [i32, "width_in_bits"] at %module
  : (!transform.any_op) -> !transform.any_param
```

## Attributes

### `#dlti.dl_entry`

A single key-value pair used inside DLTI specifications and maps.

```mlir
#dlti.dl_entry<"dlti.endianness", "little">
#dlti.dl_entry<index, 32 : i32>
```

Keys are either string identifiers or types. Values are attributes.

### `#dlti.dl_spec`

A data layout specification. This is the main attribute used for layout
queries.

```mlir
module attributes {
  dlti.dl_spec = #dlti.dl_spec<
    index = 32 : i32,
    "dlti.endianness" = "little",
    "dlti.stack_alignment" = 128 : i64
  >
} {
}
```

Common string keys include:

- `"dlti.endianness"`;
- `"dlti.mangling_mode"`;
- `"dlti.default_memory_space"`;
- `"dlti.alloca_memory_space"`;
- `"dlti.program_memory_space"`;
- `"dlti.global_memory_space"`;
- `"dlti.stack_alignment"`;
- `"dlti.function_pointer_alignment"`;
- `"dlti.legal_int_widths"`.

### `#dlti.map`

A general DLTI key-value map. It supports nested maps and recursive query.

```mlir
#dlti.map<
  "CPU" = #dlti.map<"cache" = #dlti.map<"L1" = 32768 : i32>>
>
```

### `#dlti.target_device_spec`

A map of properties for one target device.

```mlir
#dlti.target_device_spec<
  "max_vector_op_width" = 128 : i64
>
```

### `#dlti.target_system_spec`

A map from device IDs to target device specs.

```mlir
#dlti.target_system_spec<
  "CPU" = #dlti.target_device_spec<"max_vector_op_width" = 64 : i64>,
  "GPU" = #dlti.target_device_spec<"max_vector_op_width" = 128 : i64>
>
```

### `#dlti.function_pointer_alignment`

An attribute for function pointer alignment information.

```mlir
#dlti.function_pointer_alignment<64, function_dependent = false>
```

It can be used as the value for the `"dlti.function_pointer_alignment"` data
layout entry.

## Transformations

DLTI does not usually transform program computation by itself. It influences
other transformations and conversions by providing target facts.

Important related transformations and analyses:

- `DataLayoutAnalysis` builds layout objects for operations and lets passes
  query the closest applicable layout.
- `transform.dlti.query` lets transform dialect scripts query DLTI attributes
  from payload IR.
- `llvm-target-to-data-layout` derives a DLTI data-layout spec from an LLVM
  target attribute and attaches it as `dlti.dl_spec`.
- `gpu-kernel-outlining` can attach a `dlti.dl_spec` to outlined GPU modules
  through its `data-layout-str` option.
- LLVM lowering passes use data layout to decide target-dependent details such
  as index bitwidth, pointer lowering, and ABI layout.

## Conversions and lowering

DLTI is normally not "lowered away" like `linalg` or `scf`. Instead, it is
metadata consumed by conversions.

Common paths:

- LLVM IR import can translate LLVM data-layout strings into DLTI attributes.
- LLVM IR export can translate `dlti.dl_spec` back into LLVM data-layout
  information when possible.
- `convert-to-llvm` can use `DataLayoutAnalysis` in dynamic conversion mode.
- `convert-func-to-llvm`, `memref` to LLVM lowering, `cf` to LLVM lowering,
  `arith` to LLVM lowering, `index` to LLVM lowering, and related conversions
  use data-layout information when choosing concrete target representations.
- GPU-to-NVVM and GPU-to-ROCDL lowering use data layout for device module and
  LLVM lowering details.

The practical rule is:

Check where each conversion obtains its `DataLayout` and whether an
explicit option overrides it. Do not assume a shared default.

## More examples

### Data Layout for `index`

```mlir
module attributes {
  dlti.dl_spec = #dlti.dl_spec<index = 32 : i32>
} {
  func.func @use_index(%i: index) -> index {
    %c1 = arith.constant 1 : index
    %0 = arith.addi %i, %c1 : index
    return %0 : index
  }
}
```

The specification records 32 bits for `index` in this scope. A consumer
must use the scoped layout for that choice to reach the function, as the
opening comparison demonstrates.

### Target Information for Transform Decisions

```mlir
module attributes {
  dlti.target_system_spec = #dlti.target_system_spec<
    "CPU" = #dlti.target_device_spec<
      "max_vector_op_width" = 64 : i64>,
    "GPU" = #dlti.target_device_spec<
      "max_vector_op_width" = 128 : i64>
  >
} {
  func.func @kernel(%arg0: tensor<?xf32>) {
    return
  }
}
```

A [transform script](transform.md) can query `["CPU", "max_vector_op_width"]` or
`["GPU", "max_vector_op_width"]` and choose different transformations.

## A counterexample for a layout test

Change the index entry to 64 and repeat the comparison. With the
reference defaults, both modes now agree. That is a weak test of
whether the consumer reads the specification. A useful test includes
at least one supported nondefault value.

The same principle applies to alignment. Testing only naturally
aligned inputs can hide a mismatch in the caller's required
alignment. Check the convention at the interface, not just one
fortunate allocation.

## Common mistakes

- DLTI is mostly attributes, not payload operations.
- `transform.dlti.query` is a Transform dialect op, even though it queries DLTI
  data.
- Keys must be valid: empty string keys are rejected, duplicate keys are
  rejected, and some known keys require specific value forms.
- Nested data-layout specs must be compatible with enclosing specs.
- Not every type supports custom data layout entries. Unsupported type entries
  are verifier errors.
- `dlti.map` can hold arbitrary-looking metadata, but using it for unrelated
  frontend metadata makes later compiler behavior harder to reason about.
- A pass that caches `DataLayout` must rebuild it after changing layout-affecting
  ancestor operations.
- If no entry is provided for `index`, MLIR's default model treats it as
  64-bit.

## Source references

Primary DLTI files:

- [`mlir/include/mlir/Dialect/DLTI/DLTIBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/DLTI/DLTIBase.td)
- [`mlir/include/mlir/Dialect/DLTI/DLTIAttrs.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/DLTI/DLTIAttrs.td)
- [`mlir/include/mlir/Dialect/DLTI/DLTI.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/DLTI/DLTI.h)
- [`mlir/lib/Dialect/DLTI/DLTI.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/DLTI/DLTI.cpp)
- [`mlir/include/mlir/Dialect/DLTI/Traits.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/DLTI/Traits.h)
- [`mlir/lib/Dialect/DLTI/Traits.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/DLTI/Traits.cpp)

Transform extension:

- [`mlir/include/mlir/Dialect/DLTI/TransformOps/DLTITransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/DLTI/TransformOps/DLTITransformOps.td)
- [`mlir/lib/Dialect/DLTI/TransformOps/DLTITransformOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/DLTI/TransformOps/DLTITransformOps.cpp)

Data layout infrastructure:

- [`mlir/docs/DataLayout.md`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/DataLayout.md)
- [`mlir/include/mlir/Interfaces/DataLayoutInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Interfaces/DataLayoutInterfaces.td)
- [`mlir/lib/Interfaces/DataLayoutInterfaces.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Interfaces/DataLayoutInterfaces.cpp)
- [`mlir/lib/Analysis/DataLayoutAnalysis.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Analysis/DataLayoutAnalysis.cpp)

Tests:

- [`mlir/test/Dialect/DLTI/valid.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/DLTI/valid.mlir)
- [`mlir/test/Dialect/DLTI/invalid.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/DLTI/invalid.mlir)
- [`mlir/test/Dialect/DLTI/query.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/DLTI/query.mlir)
- [`mlir/test/Dialect/DLTI/roundtrip.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/DLTI/roundtrip.mlir)
- [`mlir/test/Interfaces/DataLayoutInterfaces/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Interfaces/DataLayoutInterfaces)

Important users:

- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td)
- [`mlir/lib/Conversion/ConvertToLLVM/ConvertToLLVMPass.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ConvertToLLVM/ConvertToLLVMPass.cpp)
- [`mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp)
- [`mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp)
- [`mlir/lib/Target/LLVMIR/DataLayoutImporter.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVMIR/DataLayoutImporter.cpp)
- [`mlir/lib/Target/LLVMIR/ModuleTranslation.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVMIR/ModuleTranslation.cpp)
- [`mlir/lib/Target/LLVMIR/Transforms/TargetToDataLayout.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVMIR/Transforms/TargetToDataLayout.cpp)
- [`mlir/include/mlir/Dialect/GPU/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/GPU/Transforms/Passes.td)
