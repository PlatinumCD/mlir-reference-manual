# Legality

Our sample compiler rejects a signed maximum on `i16` inputs. A
reader might reasonably ask, "Is `arith.maxsi` broken for `i16`?"
Try these two commands on the [same file](../../examples/maximum/narrow.mlir).

```bash
mlir-opt examples/maximum/narrow.mlir
build/maximum/manual-opt examples/maximum/narrow.mlir --require-no-signed-max
```

Upstream `mlir-opt` accepts it. The [second driver](pass.md) rejects
it. Both answers are correct. A **verifier** asks whether an operation
is well formed under its own rules. A conversion **target** asks
whether that particular representation may remain after a specific
stage. A third question, whether replacing it would make the program
faster, belongs to an optimization policy. You can get three different
answers about the same operation.

## Change the device, not the input

Imagine a new version of the device. It has a native 16-bit signed
maximum, a 32-bit comparison and select, and no vector support. We
want to preserve the useful narrow instruction, expand the wide one,
and diagnose the vector case. For this exercise we will focus only
on the policy for `arith.maxsi`.

In [the conversion pass](../../examples/maximum/manual-opt.cpp),
replace the line `target.addIllegalOp<arith::MaxSIOp>();` with the
following rule. Keep the general permission for the arithmetic
dialect.

```cpp
target.addDynamicallyLegalOp<arith::MaxSIOp>(
    [](arith::MaxSIOp op) {
      return op.getType().isSignlessInteger(16);
    });
```

**Dynamic** here means the compiler decides by examining an operation
instance. There is no new test executed by the device. Run through
the combinations by hand before trying the change.

| Operation | Target decision | Can `ExpandMax` help? | Full conversion |
|---|---|---|---|
| `arith.maxsi` on `i16` | Legal | Unneeded | Keeps the native maximum |
| `arith.maxsi` on `i32` | Illegal | Yes | Produces a compare and select |
| `arith.maxsi` on `vector<4xi32>` | Illegal | No | Fails |
| `arith.maxui` on `i32` | Legal by the dialect rule | Different root | Keeps the unsigned maximum |

Notice a subtle bug if you reverse the predicate. Returning true for
`i32` would let precisely the unsupported wide instruction pass
through unchanged. The predicate answers **may this remain?** A
pattern guard answers **can I replace this?** Their truth values need
not agree.

The fourth row exposes another limitation. A general permission for
`arith` accepts a vector addition too. The sample target expresses
one narrow restriction. If the device truly rejects all vectors,
add coverage for other operations, block arguments and signatures,
or define the supported set explicitly. A successful conversion is
only as strong as the target you wrote.

## What if nobody stated a rule?

A target can say always legal, always illegal, or decide by callback.
An operation can also be **unknown to the target**. For example,
`cf.br` may be registered, parse correctly and pass verification in
another driver with `cf` enabled. A target that only mentions
functions and arithmetic has still said nothing about that branch.

A full conversion needs a way to legalize it. A partial conversion can
leave such a pre-existing operation alone. A callback that explicitly
returns false is a rejection, not silence. The more general callback
interface can also return `std::nullopt` to decline a decision. This
distinction matters when composing policies from multiple dialects.

Use `markUnknownOpDynamicallyLegal` with care. A fallback that always
says yes gives future operations a free pass. That might be the right
choice for an open intermediate IR. It is risky at a final translator
that implements a fixed instruction set.

## A legal container can hold illegal code

`target.addLegalOp<ModuleOp>()` allows the module itself. Conversion
still checks its contents. Otherwise, merely admitting a module would
hide every unsupported instruction inside every function.

Recursive legality is an explicit exception. A compiler packaging
a device executable inside a host module may want to treat the
already processed device body as opaque. It can mark the appropriate
legal container recursively legal, optionally after checking an
instance-specific condition. This exempts the nested operations even
if their names would otherwise be illegal. Name the separate stage
responsible for validating that inner program. Without one, the
compiler has only moved the unchecked region out of sight.

## Put types into the policy

After choosing a [type conversion](type-conversion.md), a function
declaration can still mention an obsolete type while having no SSA
operands or results to inspect. A representative check for a
`func.func` that remains in the same dialect is:

```cpp
target.addDynamicallyLegalOp<func::FuncOp>(
    [&](func::FuncOp fn) {
      return converter.isSignatureLegal(fn.getFunctionType()) &&
             converter.isLegal(&fn.getBody());
    });
```

Here `converter` is a `TypeConverter` that lives through the conversion.
The signature check covers the declared inputs and outputs. The
region check covers block arguments. Neither replaces rules for the
operations inside those blocks. Ask separately what types a call
site carries and what its callee promises to return.

## Diagnose a failed handoff

Start with the first operation the driver could not legalize. Print
its types and attributes, then evaluate the most specific target rule
yourself. If the rule is right, find the rejecting pattern guard. If
a pattern ran, inspect what it created: the new operations must also
reach legality. If the expected operation disappeared and later came
back, inspect the [pipeline order](pass-pipeline.md).

For the narrow example there are three honest outcomes. Implement
the missing lowering, keep the operation because the consumer
supports it, or reject the input. Weakening the target to get a green
test is safe only in the second case.

The [target implementation](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Transforms/Utils/DialectConversion.cpp)
shows why an unknown operation and an explicitly rejected one behave
differently under partial conversion.
