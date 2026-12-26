# Dialect Conversion

A device accepts integer comparisons and selects but rejects signed
maximum. A pass expanded every maximum it recognized. Can the compiler
send the result to the device?

There is a gap between "I applied my rules" and "the next stage can
read this." **Dialect conversion** gives a pass a way to describe the
second condition and ask MLIR to reach it. You specify what may
remain, how to replace what may not, and how much of the input must
meet the condition. A type converter is useful when representations
also change. Let's start without one.

## Compare two promises on the same input

The [example compiler](pass.md) includes two passes. Feed them the
same [narrow.mlir](../../examples/maximum/narrow.mlir).

```mlir
func.func @narrow(%x: i16, %y: i16) -> i16 {
  %m = arith.maxsi %x, %y : i16
  return %m : i16
}
```

```bash
build/maximum/manual-opt examples/maximum/narrow.mlir \
  --pass-pipeline='builtin.module(func.func(expand-signed-max))'
build/maximum/manual-opt examples/maximum/narrow.mlir --require-no-signed-max
```

The first command succeeds and prints the maximum unchanged. The
second exits with an error at `arith.maxsi`. It tells us that it
`failed to legalize operation 'arith.maxsi'` and prints the current
operation, including both `i16` input types. A message about a
legalization failure means the original operation may be perfectly
valid MLIR. The problem is the requested *destination*.

Both passes use the same [pattern](rewrite-pattern.md). Only scalar
`i32` matches. The difference is what each driver does with an
unmatched operation.

## Read a conversion pass in four decisions

Here is the execution method of `RequirePass` from
[manual-opt.cpp](../../examples/maximum/manual-opt.cpp).

```cpp
void runOnOperation() override {
  ConversionTarget target(getContext());
  target.addLegalOp<ModuleOp>();
  target.addLegalDialect<func::FuncDialect, arith::ArithDialect>();
  target.addIllegalOp<arith::MaxSIOp>();

  RewritePatternSet patterns(&getContext());
  patterns.add<ExpandMax>(&getContext());
  if (failed(applyFullConversion(getOperation(), target, std::move(patterns))))
    signalPassFailure();
}
```

1. **Choose a scope.** This pass runs on a module. Include the
   container in the target. Forgetting `ModuleOp` could make a full
   conversion fail at the outermost operation before the first
   arithmetic operation is even examined.
2. **Describe the output.** Functions and arithmetic are supported,
   with one specific exception. The operation rule overrides the
   general dialect permission. This conversion actually begins and
   ends in the same dialects. What changes is the vocabulary available
   inside them.
3. **Supply a path.** `ExpandMax` can replace an `i32` maximum with
   `arith.cmpi` and `arith.select`. Both are legal. The new select has
   the same result type as the old maximum, so an ordinary
   `OpRewritePattern` works.
4. **Require completion.** `applyFullConversion` checks the operations
   against the target. The pass reports failure to the pass manager if
   conversion fails. A later stage must not assume the restriction was
   met when the call failed.

Run the second command on [maximum.mlir](../../examples/maximum/maximum.mlir).
The signed function now contains the comparison and selection. The
unsigned function still uses `arith.maxui`. The absence of signed
maxima is the specific fact the next stage can rely on at this point.

## Choose a conversion mode

Suppose a module mixes operations owned by your project with
operations belonging to another compiler component. You want to get
rid of your old arithmetic while leaving the other component in charge
of its own input.

| Mode | Question | What to do with the result |
|---|---|---|
| `applyPartialConversion` | Can the required operations be legalized while tolerating pre-existing operations the target leaves open? | Continue processing mixed IR. Declare everything that **must** disappear illegal. |
| `applyFullConversion` | Can the whole requested scope meet the target's rules? | Pass the result to a consumer that requires those rules. |
| `applyAnalysisConversion` | Which operations could the conversion legalize? | Inspect the legalizable set. The input is not rewritten into the output program. |

Switching our example to partial conversion would **still reject**
the `i16` input. We explicitly ruled out `arith.maxsi`. Partial
conversion is useful at an intermediate stage because it can tolerate
an unrelated pre-existing operation with no target rule. It is not a
way to suppress the failure of a required rewrite.

## When a replacement itself needs work

A rule can replace A with B even if the target wants C. The driver
must then find a way to legalize B. A locally successful pattern can
therefore be part of a failed path. For example, if our target also
forbade `arith.select`, creating one would leave another obligation.
We would need a rule that converts the select or a different expansion
of maximum.

The driver can try alternative paths with **rollback** enabled.
Some edits, including value replacement and operation erasure, can be
delayed. While debugging, a dump midway through a conversion may show
both an old producer and a replacement. The driver has information
about the mapping which that dump does not display. No-rollback mode
applies changes more directly and trades away the ability to back out
of a failed path. The configuration is `ConversionConfig::allowPatternRollback`.
In either mode write patterns that check their own preconditions
before editing.

## Remove the last picture operation

The [picture driver](dialect.md#build-the-picture-dialect) has a
different target from the [maximum driver](pass.md#build-the-example-driver).
Its output may contain `arith.maxsi`, but it must not contain
`picture.clip`. In [LowerClip](../../examples/picture/picture-opt.cpp)
a dynamic pixel `x` becomes two signed arithmetic operations:

```text
lower_bound = maxsi(x, 0)
result      = minsi(lower_bound, limit)
```

No types have changed. Both the source and the destination
return `i32`. The pattern can use the existing input directly,
and it materializes the two fixed bounds as integer constants.
This is an operation conversion without a type conversion.

Build both example drivers, then run the following pipeline.
First inspect the output at each of the first two pipes.

```bash
build/picture/picture-opt examples/picture/clip.mlir --lower-picture |
  build/maximum/manual-opt --require-no-signed-max |
  mlir-opt --convert-to-llvm |
  mlir-runner --entry-point-result=i32
```

The first pipe carries functions with signed minima and maxima.
The second carries comparisons and selects in place of the maxima;
the minima are still legal. The LLVM conversion now sees only
upstream operations. The program prints `100`, the difference
between the full and preview brightnesses for a pixel of 200.

As a control, replace `--lower-picture` with `--canonicalize`.
The constant swatches simplify, but the dynamic clips survive.
The maximum driver reports that it cannot read the `picture`
dialect. This failure occurs during **parsing**, before that
driver's conversion target has had any say. It pinpoints the
first stage where the producer and consumer disagree.

## Follow a value into the next stage

Now imagine that the maximum operates on an abstract index and the
destination represents indices as integers of a chosen width. The
old operands may no longer be what the target operation should
consume. An `OpConversionPattern` receives an adaptor containing
remapped operands and a `ConversionPatternRewriter`. Read the old
operation to understand its original meaning. Use the adaptor to
obtain the values for the new representation.

[Type Conversion](type-conversion.md) follows one such value across a
function boundary. [Legality](legality.md) explores a different fix
for the narrow example: a device that actually supports some maxima
natively should say precisely which ones. The
[conversion guide](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/DialectConversion.md) describes
the modes, operand remapping and delayed edits in detail.
