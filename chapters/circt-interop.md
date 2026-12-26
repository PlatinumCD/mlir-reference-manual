# CIRCT `interop` Dialect

Imagine a stereo audio processor that runs the same filter on the
left and right channels. You already have a simulator for the filter.
Can both channels call the same C++ code? Yes. Can they share the
same C++ **object**? Not if it remembers the last sample.

This is the problem `interop` solves during conversion. An external
instance knows how to construct a model, drive its inputs, evaluate it
and read its outputs. The host knows where it can keep persistent
objects and when its processes run. The two parts need to agree on a
lifetime before the compiler can generate correct glue code.

## A bug with perfectly good types

For a concrete thought experiment, take the simplest possible
stateful filter: return the previous sample, then remember the
current one. The initial sample is zero. Suppose the host always
evaluates left before right.

| Step | Inputs (L, R) | Two independent histories | One shared history |
|--:|:--|:--|:--|
| 1 | (10, 90) | (0, 0) | (0, 10) |
| 2 | (20, 80) | (10, 90) | (90, 20) |
| 3 | (30, 70) | (20, 80) | (80, 30) |

With one object, the right channel reads the sample the left channel
just stored. Constructing a fresh object on every call is wrong too:
both outputs would stay zero. The right lifetime is **one object per
instance, shared across evaluations of that instance**.

## Inspect the generated ownership

[stereo.mlir](../examples/circt/stereo.mlir) declares a foreign
module and uses it twice. The filter implementation is external:
the table above describes an example behavior, not something the
compiler can infer from these ports.

```mlir
hw.module.extern @Filter(in %sample: i32, out result: i32)

hw.module @Stereo(in %left: i32, in %right: i32, out l: i32, out r: i32) {
  %l = systemc.interop.verilated "leftFilter" @Filter
      (sample: %left: i32) -> (result: i32)
  %r = systemc.interop.verilated "rightFilter" @Filter
      (sample: %right: i32) -> (result: i32)
  hw.output %l, %r : i32, i32
}
```

```bash
circt-opt examples/circt/stereo.mlir --systemc-lower-instance-interop \
  -o stereo-life.mlir
```

Find the two `interop.procedural.alloc` results. Both have type
`!emitc.ptr<!emitc.opaque<"VFilter">>`, but they are **different
values**. Follow the first through `init`, `update` and `dealloc`.
The update signature, with names shortened, looks like this:

```mlir
%l = interop.procedural.update cpp [%state] (%left)
    : [!emitc.ptr<!emitc.opaque<"VFilter">>] (i32) -> i32 {
^bb0(%obj: !emitc.ptr<!emitc.opaque<"VFilter">>, %x: i32):
  // Write obj->sample, call obj->eval(), read obj->result.
  // Return the result with interop.return.
}
```

In this excerpt the square brackets identify persistent state and
the parentheses identify this evaluation's inputs. Both become
block arguments, in that order. The return value is a sample, not a
replacement object. The next evaluation can observe changes to the
object through the pointer. Reassigning a local copy of the pointer
would not replace the host's persistent handle.

Inside the region, locate the assignment, the indirect call and the
output read. A read before the call could report the previous
evaluation. That extra delay is independent of whether the filter
itself is meant to delay the audio.

## Operation reference

::: {.op-index dialect="interop"}
:::

## The Procedural Lifecycle

The four procedural operations form a lifecycle.

`interop.procedural.alloc` requests persistent state. It returns a variadic list of SSA values representing state that must live across multiple executions of `interop.procedural.update`. For example, a Verilated module instance may need a C++ pointer that remains alive across simulation cycles.

`interop.procedural.init` computes the initial values for state returned by `alloc`. It takes state values as operands and has a body ending in `interop.return`. The returned values are assigned to the state by the container-side lowering. This split is intentional: `alloc` creates SSA handles for persistent state, while `init` explains how those handles are initialized.

`interop.procedural.update` is the repeated execution body. It takes state operands and ordinary input operands, exposes them as block arguments, and returns ordinary output values through `interop.return`. If state must be mutated, the state type should be a pointer or handle type; the operation uses pass-by-value semantics for state block arguments.

`interop.procedural.dealloc` runs cleanup logic before state is released. Structurally it resembles update, but it has no ordinary inputs or outputs. It receives state values and has a body for cleanup actions such as deleting a C++ object or freeing memory.

`interop.return` terminates `interop.procedural.init` and `interop.procedural.update`. In `init`, its operands are the initial state values. In `update`, its operands are the computed outputs. `dealloc` has no terminator requirement in the TableGen definition.

## Interop Mechanisms

Every lifecycle operation carries an interop mechanism attribute. This says which world the operation body and state types currently belong to.

With `cpp`, the body may use textual C++-oriented dialects such as SystemC and EmitC. State might be an `!emitc.ptr<!emitc.opaque<"...">>`, and the body might allocate with a C++ `new`, assign C++ members, call an `eval` member function, or delete the object.

With `cffi`, the intended boundary is a C foreign function interface. State is expected to be represented in C-compatible terms, often as an opaque pointer. The rationale describes bridging from `cpp` to `cffi` by moving a C++ body behind an `extern "C"` function and replacing state types with opaque pointers where necessary.

The mechanism attribute is important because it prevents the IR from pretending that all tools accept the same types and operations. A C++ pointer to a Verilated class is meaningful in a C++ emission path. A C ABI may only be able to see it as an opaque pointer.

## Where this pass stops

The result contains the **instance side** of the conversion. It still
needs a host. A C++ container could put the pointer in a member,
construct the model in its constructor, update it from a method and
release it in its destructor. Keeping those four operations separate
allows them to move to different places in the final program.

This revision does not provide a general `interop` pass that turns
every such container into a complete executable. In particular,
appending `--convert-hw-to-systemc` to this example rejects
`hw.module.extern`. The declaration is not a definition of a
[SystemC](circt-systemc.md) module. A complete simulation would also
need the external model, its generated header and an evaluation
schedule. Neither the word `update` nor a call to `eval` means
“advance the clock one cycle.”

To review a proposed lowering, trace **each** object from creation to
cleanup. Check that unrelated instances cannot alias, that no update
runs before initialization or after cleanup, and that the inputs
match the block arguments. The verifier can reject a mismatched
argument type. It cannot tell you that two correctly typed handles
accidentally send both channels through the left filter.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Interop/Interop.td)
- [The instance-side transformation](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/SystemC/Transforms/interop.mlir)
- [How member accesses and calls are built](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Dialect/SystemC/Transforms/SystemCLowerInstanceInterop.cpp)
- [Region and state mismatches](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Interop/errors.mlir)
- [The proposed separation of host, instance and calling convention](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/docs/Dialects/Interop/RationaleInterop.md)
