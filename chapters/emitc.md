# `emitc` Dialect

A firmware team already has a C++ compiler, a build system, and a
library that only exposes headers. They want to inspect the generated
source and compile it with the same flags as the rest of the product.
Sending them an LLVM object file might solve the computation but
miss the integration requirement.

EmitC makes **source code** the compiler's output. Its operations
represent things the next compiler will recognize: not just sums
and loops, but writable locations, expressions, declarations, files,
calls and includes. The point of keeping those things in MLIR until
the end is that a pass can still reason about their structure.
Inside a string of C++ text, a reference is just a sequence of
characters.

## A place to write and a value to keep

A caller wants to increase a counter and receive its *old* value.
Suppose the array is `[3, 10, 2, 6]`, the slot is 1, and the
deposit is 7. The answer is 10. The new array contains 17 in that
slot. A generator that prints `return counts[slot];` **after** the
assignment would return 17 instead. We have to represent both a
location and a snapshot of its previous contents.

[deposit.mlir](../examples/deposit.mlir) expresses the difference:

```mlir
emitc.include <"stddef.h">
emitc.include <"stdint.h">

emitc.func @deposit(%counts: !emitc.array<4xui32>, %slot: !emitc.size_t,
                    %delta: ui32) -> ui32 {
  %cell = emitc.subscript %counts[%slot] :
      (!emitc.array<4xui32>, !emitc.size_t) -> !emitc.lvalue<ui32>
  %before = emitc.load %cell : !emitc.lvalue<ui32>
  %after = emitc.add %before, %delta : (ui32, ui32) -> ui32
  emitc.assign %after : ui32 to %cell : !emitc.lvalue<ui32>
  emitc.return %before : ui32
}
```

| Name | Kind | What remains true after the assignment? |
|---|---|---|
| `%cell` | `!emitc.lvalue<ui32>` | Still identifies the same writable slot |
| `%before` | `ui32` | Still the number 10 |
| `%after` | `ui32` | Still the number 17 |

An SSA value naming a location is defined once. The **contents**
of that location can change more than once. `emitc.load` is the
moment this program commits to the old contents. `emitc.assign`
takes the new value and the destination; it doesn't redefine
`%cell`. Compare the distinction between a [memref](memref.md)
and the scalar returned by `memref.load`.

### What the next compiler sees

```bash
mlir-translate --mlir-to-cpp examples/deposit.mlir
```

The two headers make `size_t` and `uint32_t` visible. The body in
this build prints as:

```cpp
uint32_t deposit(uint32_t v1[4], size_t v2, uint32_t v3) {
  uint32_t v4 = v1[v2];
  uint32_t v5 = v4 + v3;
  v1[v2] = v5;
  return v4;
}
```

Find the one subscript read and the one subscript write. The
variable names are unimportant. The read has to occur before the
write, and the return has to use the saved value. In a function
parameter the array spelling does not enforce a runtime check of
the caller's buffer size. The caller still owes the function
accessible storage and a valid index.

Choosing `ui32` here deliberately asks for an unsigned C++ type.
When lowering signless integer arithmetic, make sure the generated
source implements the original overflow behavior. Signed overflow
in ordinary C++ addition is not a general implementation of
fixed-width wrapping addition. Also examine integer promotions
for types narrower than `int`.

## Core concepts

### Source-Oriented IR

EmitC is closer to C/C++ source than to machine IR. Operations such as `emitc.add`, `emitc.mul`, `emitc.cmp`, and `emitc.call_opaque` are intended to print as source expressions. Statement-like operations such as `emitc.assign`, `emitc.if`, `emitc.for`, `emitc.switch`, and `emitc.return` print as C/C++ statements.

### Lvalues

C and C++ distinguish values from locations that can be assigned to. EmitC models assignable locations with `!emitc.lvalue<T>`.

Common producers of lvalues include:

- `emitc.variable`
- `emitc.get_global`
- `emitc.subscript`
- `emitc.member`
- `emitc.member_of_ptr`
- `emitc.dereference`

Use `emitc.load` to read an lvalue as an SSA value, and `emitc.assign` to write an SSA value to an lvalue.

### EmitC Types

Important EmitC-specific types include:

- `!emitc.array<...>`: source-level C/C++ array type.
- `!emitc.ptr<T>`: pointer to `T`.
- `!emitc.lvalue<T>`: assignable location containing `T`.
- `!emitc.opaque<"...">`: a C/C++ type printed exactly as text.
- `!emitc.size_t`: unsigned `size_t`.
- `!emitc.ssize_t`: signed size type corresponding to `ssize_t`.
- `!emitc.ptrdiff_t`: pointer difference type.

The dialect also accepts many builtin integer, index, and floating-point types when they have a clear C/C++ spelling.

### Opaque Escape Hatches

EmitC deliberately has escape hatches:

- `#emitc.opaque<"...">` represents an opaque attribute printed as text.
- `!emitc.opaque<"...">` represents an opaque type printed as text.
- `emitc.call_opaque` calls a named external function or intrinsic-like spelling.
- `emitc.literal` creates an expression from literal text.
- `emitc.verbatim` emits raw C/C++ text, optionally substituting operands.

These are useful, but they shift correctness to the producer. The verifier cannot fully understand arbitrary C++ text.

### Expressions

The `emitc.expression` op groups expression operations so the C++ emitter can inline them with correct precedence and avoid unnecessary temporary variables. The `form-expressions` pass can wrap C-operator operations into expression regions and fold single-use expressions into users.

### C++ Emitter

The final printer is registered as `mlir-to-cpp`. It expects the translated operation, and almost all operations in that region, to be EmitC-compatible. It has useful options:

- `-declare-variables-at-top`: declare variables at the beginning of functions.
- `-file-id=<id>`: emit only matching `emitc.file` regions.

## Operations

::: {.op-index dialect="emitc"}
:::

EmitC operations are best understood by source-code role.

### Modules, Files, Includes, and Raw Text

- `emitc.file` groups code for a named output file id. The C++ translation can filter by `-file-id`.
- `emitc.include` emits an include directive, either quoted or angled.
- `emitc.verbatim` emits raw source text and can substitute operands into placeholders.

### Functions and Calls

- `emitc.func` defines an EmitC function with an SSACFG region.
- `emitc.return` returns from an `emitc.func`.
- `emitc.declare_func` emits a function declaration for a referenced function symbol.
- `emitc.call` calls an `emitc.func` symbol.
- `emitc.call_opaque` emits a call to a named C/C++ function or expression that is not modeled as an MLIR symbol.
- `emitc.member_call_opaque` emits an opaque member call, such as a C++ method call on a receiver.

### Values, Variables, Loads, and Assignments

- `emitc.constant` creates a typed constant from a typed attribute or an opaque attribute.
- `emitc.literal` creates a source expression from literal text.
- `emitc.variable` declares a mutable local variable and returns an lvalue or array value.
- `emitc.load` reads an `!emitc.lvalue<T>` into a value of type `T`.
- `emitc.assign` writes a value into an lvalue.
- `emitc.yield` terminates regions in EmitC control-flow and expression operations.

The compound assignments `emitc.add_assign`, `emitc.sub_assign`,
`emitc.mul_assign`, `emitc.div_assign` and `emitc.rem_assign`
update a location. The distinction between the value before and
after an update is particularly visible in `emitc.post_increment`
and `emitc.pre_increment`. For an initial 10, both leave 11 in
storage. The expression `x++` produces 10; `++x` produces 11.
The corresponding decrement operations are `emitc.post_decrement`
and `emitc.pre_decrement`. Do not replace an increment expression
with a load of the updated location without checking which result
the consumer needs.

### Arithmetic, Logical, and Comparison Operators

- `emitc.add` emits `+`.
- `emitc.sub` emits `-`.
- `emitc.mul` emits `*`.
- `emitc.div` emits `/`.
- `emitc.rem` emits `%`.
- `emitc.unary_plus` emits unary `+`.
- `emitc.unary_minus` emits unary `-`.
- `emitc.bitwise_and` emits bitwise `&`.
- `emitc.bitwise_or` emits bitwise `|`.
- `emitc.bitwise_xor` emits bitwise `^`.
- `emitc.bitwise_not` emits bitwise `~`.
- `emitc.bitwise_left_shift` emits `<<`.
- `emitc.bitwise_right_shift` emits `>>`.
- `emitc.logical_and` emits logical `&&`.
- `emitc.logical_or` emits logical `||`.
- `emitc.logical_not` emits logical `!`.
- `emitc.cmp` emits comparison operators such as `==`, `!=`, `<`, `<=`, `>`, `>=`, and C++ three-way comparison.
- `emitc.conditional` emits a ternary conditional expression.
- `emitc.cast` emits a cast between EmitC-supported types.

### Pointers, Arrays, Members, and Globals

- `emitc.address_of` emits address-of on an lvalue.
- `emitc.dereference` emits pointer dereference and returns an lvalue.
- `emitc.subscript` emits array, pointer, or opaque subscription and returns an lvalue.
- `emitc.member` emits member access with `.`.
- `emitc.member_of_ptr` emits member access with `->`.
- `emitc.global` defines a global variable.
- `emitc.get_global` obtains access to a global variable.

### Structured Control Flow

- `emitc.if` emits an if or if-else statement.
- `emitc.for` emits a structured for loop.
- `emitc.do` emits a do-while loop.
- `emitc.switch` emits a switch statement with case regions and an optional default.

### Classes and Fields

- `emitc.class` defines a C++ class, struct, or union-like aggregate.
- `emitc.field` defines a field inside an `emitc.class`.
- `emitc.get_field` obtains access to a field inside a class instance or class wrapper context.

### Expression Grouping

- `emitc.expression` groups expression-producing EmitC operations into one C/C++ expression. It can be marked `noinline` when a producer needs a separate temporary instead of inline expression emission.

## Transformations

EmitC-specific transformations include:

- `form-expressions`: wraps EmitC C-operator operations in `emitc.expression` and folds single-use expressions into users where possible.
- `wrap-emitc-func-in-class`: transforms `emitc.func` operations into `emitc.class` operations. Function arguments become fields, and the function body becomes a member method. The `func-name` option controls the generated member function name, defaulting to `operator()`.

The broader conversion passes that produce EmitC are:

- `convert-to-emitc`: generic conversion to EmitC through dialect interfaces. Options include `filter-dialects` and `lower-to-cpp`.
- `convert-arith-to-emitc`: converts supported `arith` operations to EmitC operators and constants.
- `convert-func-to-emitc`: converts `func.func`, calls, and returns to EmitC functions and calls. It has a `lower-to-cpp` option.
- `convert-math-to-emitc`: converts supported `math` operations to `emitc.call_opaque` calls targeting libc/libm-style functions. The `language-target` option can select `c99` or `cpp11`.
- `convert-memref-to-emitc`: converts supported `memref` operations to EmitC arrays, pointers, subscripts, loads, stores, allocations, and copies. It has a `lower-to-cpp` option.
- `convert-scf-to-emitc`: converts structured `scf` control flow to EmitC structured statements while preserving structured control flow.

## Conversions and lowering

A common EmitC pipeline is:

1. Lower high-level tensor, linalg, vector, or domain-specific IR to scalar, structured, and memory-like IR.
2. Convert structured control flow with `convert-scf-to-emitc`.
3. Convert scalar arithmetic with `convert-arith-to-emitc`.
4. Convert math calls with `convert-math-to-emitc` if needed.
5. Convert memory operations with `convert-memref-to-emitc`.
6. Convert functions with `convert-func-to-emitc`.
7. Optionally run `form-expressions` to make the output more source-like.
8. Optionally run `wrap-emitc-func-in-class` for C++ class wrappers.
9. Print with `mlir-translate -mlir-to-cpp`.

The generic `convert-to-emitc` pass can use dialect conversion interfaces to delegate conversion pattern population to dialects that know how to lower themselves to EmitC.

EmitC does not usually lower onward to LLVM. It is itself a target-facing representation. The "lowering" after EmitC is source translation to C/C++ text.

## More examples

This scalar kernel computes `a * x + y`. A separate multiplication
and addition do not by themselves require a fused instruction.

```mlir
emitc.include <"math.h">

emitc.func @saxpy(%x: f32, %y: f32, %a: f32) -> f32 {
  %prod = emitc.mul %a, %x : (f32, f32) -> f32
  %sum = emitc.add %prod, %y : (f32, f32) -> f32
  emitc.return %sum : f32
}
```

For a write-only operation there is no reason to load the old value:

```mlir
emitc.func @store(%buffer: !emitc.array<4xf32>, %i: !emitc.size_t, %value: f32) {
  %slot = emitc.subscript %buffer[%i] : (!emitc.array<4xf32>, !emitc.size_t) -> !emitc.lvalue<f32>
  emitc.assign %value : f32 to %slot : !emitc.lvalue<f32>
  emitc.return
}
```

A field belongs to an instance. Inside the method, `get_field` refers
to that field rather than a global array:

```mlir
emitc.class final @Model {
  emitc.field @weights : !emitc.array<4xf32>
  emitc.func @execute() {
    %w = emitc.get_field @weights : !emitc.array<4xf32>
    emitc.return
  }
}
```

Declarations and definitions have distinct positions in a translation
unit. Here they share a named file group:

```mlir
emitc.file "header" {
  emitc.include <"stdint.h">
  emitc.declare_func @run
  emitc.func @run() {
    emitc.return
  }
}
```

## Which temporary can disappear?

Try the expression-formation pass before printing:

```bash
mlir-opt examples/deposit.mlir --form-expressions | mlir-translate --mlir-to-cpp
```

The version used for this chapter prints these three statements:

```cpp
uint32_t v4 = v1[v2];
v1[v2] = v4 + v3;
return v4;
```

It moved the addition into the assignment. That sum was used
only once and its inputs are already available there. The saved
load is still present. Substituting the subscript directly into
the return would perform another read at a different point.
Expression formation has to respect effects, evaluation order
and use counts, not just produce shorter text.

To test the compiled program, run the
[paired LLVM and EmitC experiment](llvm.md#link-the-result-and-check-both-answers)
with [check-update.cpp](../examples/check-update.cpp). The
generated C++ expects a pointer, an index and a delta; its LLVM
counterpart in the experiment takes a flattened descriptor as
well as the two scalars. Similar computation doesn't imply the
same calling convention.

If a vendor API has no dedicated operation, consider
`emitc.call_opaque` and a matching include. Prefer that to a
verbatim statement when the arguments and results can remain
ordinary SSA values. You get visible dependencies, but still
have to check the external declaration, overload and semantics
with the real downstream compiler.

## Common mistakes

- EmitC is a target dialect. Running high-level optimizations after converting to EmitC is usually too late.
- Opaque types, opaque attributes, `emitc.literal`, and `emitc.verbatim` are powerful but weakly checked. Use them for target integration, not as a way to avoid modeling important semantics.
- `emitc.call_opaque` is not a symbol call. It prints a named call-like expression and assumes the generated source environment provides it.
- `emitc.declare_func` must reference a valid `emitc.func` symbol.
- `!emitc.array` models source arrays, which have different behavior than memrefs or LLVM pointers.
- `!emitc.lvalue<T>` is not an SSA value of type `T`; use `emitc.load` to read it.
- `emitc.assign` writes to an lvalue and returns no SSA result.
- `emitc.expression` affects printing. It is not a general-purpose region container.
- The `mlir-to-cpp` translation expects almost all relevant IR to be EmitC-compatible. Leftover high-level dialect operations usually cause translation failures.
- `emitc.verbatim` can easily generate invalid C/C++ if the format string and operands do not match the intended output.

## Source references

- [`mlir/include/mlir/Dialect/EmitC/IR/EmitCBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/EmitC/IR/EmitCBase.td)
- [`mlir/include/mlir/Dialect/EmitC/IR/EmitC.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/EmitC/IR/EmitC.td)
- [`mlir/include/mlir/Dialect/EmitC/IR/EmitCTypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/EmitC/IR/EmitCTypes.td)
- [`mlir/include/mlir/Dialect/EmitC/IR/EmitCAttributes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/EmitC/IR/EmitCAttributes.td)
- [`mlir/include/mlir/Dialect/EmitC/IR/EmitCInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/EmitC/IR/EmitCInterfaces.td)
- [`mlir/include/mlir/Dialect/EmitC/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/EmitC/Transforms/Passes.td)
- [`mlir/lib/Dialect/EmitC/IR/EmitC.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/EmitC/IR/EmitC.cpp)
- [`mlir/lib/Dialect/EmitC/Transforms/FormExpressions.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/EmitC/Transforms/FormExpressions.cpp)
- [`mlir/lib/Dialect/EmitC/Transforms/WrapFuncInClass.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/EmitC/Transforms/WrapFuncInClass.cpp)
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td)
- [`mlir/lib/Conversion/ConvertToEmitC/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ConvertToEmitC)
- [`mlir/lib/Conversion/ArithToEmitC/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ArithToEmitC)
- [`mlir/lib/Conversion/FuncToEmitC/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/FuncToEmitC)
- [`mlir/lib/Conversion/MathToEmitC/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MathToEmitC)
- [`mlir/lib/Conversion/MemRefToEmitC/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MemRefToEmitC)
- [`mlir/lib/Conversion/SCFToEmitC/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/SCFToEmitC)
- [`mlir/include/mlir/Target/Cpp/CppEmitter.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Target/Cpp/CppEmitter.h)
- [`mlir/lib/Target/Cpp/TranslateToCpp.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/Cpp/TranslateToCpp.cpp)
- [`mlir/lib/Target/Cpp/TranslateRegistration.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/Cpp/TranslateRegistration.cpp)

Useful tests:

- [`mlir/test/Dialect/EmitC/ops.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/EmitC/ops.mlir)
- [`mlir/test/Dialect/EmitC/types.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/EmitC/types.mlir)
- [`mlir/test/Dialect/EmitC/attrs.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/EmitC/attrs.mlir)
- [`mlir/test/Dialect/EmitC/form-expressions.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/EmitC/form-expressions.mlir)
- [`mlir/test/Dialect/EmitC/wrap-func-in-class.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/EmitC/wrap-func-in-class.mlir)
- [`mlir/test/Conversion/MemRefToEmitC/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/MemRefToEmitC)
- [`mlir/test/Conversion/ConvertToEmitC/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/ConvertToEmitC)
- [`mlir/test/Target/Cpp/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Target/Cpp)
