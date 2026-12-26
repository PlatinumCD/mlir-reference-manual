# Interface

You are writing a pass to draw a control-flow graph. For every edge,
you want the destination and the values passed to it. It works on
`cf.br`. Then someone feeds it `cf.cond_br` and the first value on
the first edge looks suspiciously like a boolean.

Here is the failing test.

```mlir
func.func @route(%ok: i1, %value: i32, %error: i32) -> i32 {
  cf.cond_br %ok, ^good(%value : i32), ^bad(%error : i32)
^good(%result: i32):
  return %result : i32
^bad(%code: i32):
  return %code : i32
}
```

The operation has three operands and two successors. Operand zero
chooses an edge. It never becomes a block argument. Operand one goes
to the first successor and operand two to the second. A pass that simply
zips operands with destinations gets both edges wrong.

An **interface** gives the pass a question it can ask without decoding
the operand layout of every possible branch. For this example the
question is "Which arguments does successor number k receive?"

## Ask the operation for an edge

Given an `mlir::Operation *op`, a reporting utility can make a checked
cast to `BranchOpInterface`. This fragment belongs inside a function
where returning early means skipping operations the utility cannot
describe.

```cpp
auto branch = llvm::dyn_cast<mlir::BranchOpInterface>(op);
if (!branch)
  return;

for (unsigned i = 0; i < op->getNumSuccessors(); ++i) {
  auto edge = branch.getSuccessorOperands(i);
  llvm::errs() << "edge " << i
               << " produces " << edge.getProducedOperandCount()
               << " and forwards " << edge.getForwardedOperands().size()
               << " values\n";
}
```

For `@route` each edge produces zero new values and forwards one
existing value. Follow `getForwardedOperands()` to see which value.
The [`cf.cond_br` implementation](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/ControlFlow/IR/ControlFlowOps.cpp#L573)
selects the true or false operand range for you. The condition never
enters either range.

Why report a produced count as well? Some branch-like operations can
supply new values on an edge, for example the result of a call that
completed normally. In the general [successor model](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Interfaces/ControlFlowInterfaces.h)
those values occupy the leading argument positions. The forwarded
operands follow them. A pass that rewrites every argument by looking up
a source SSA operand would have nothing to look up for the produced
positions.

Now change both branches to target the same destination, as in
[Block](block.md). The reporting utility still visits two edges and
can distinguish their values. The interface is indexed by successor
position for precisely this reason.

## Where the implementation comes from

A definition in TableGen describes the methods, their arguments, their
results and any default implementations. A concrete operation can use
a default, declare methods it implements in C++, or receive a model
from another library. A generated interface wrapper dispatches to the
implementation for the underlying operation. The caller only needs the
interface's header and the meaning of its methods.

Compare [ControlFlowOps.td](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ControlFlow/IR/ControlFlowOps.td#L116)
with the C++ method above. The operation also has the `Terminator`
trait. That shared fact tells a pass where it belongs in a block.
The interface tells the pass **how this particular instance distributes
its operands**. Both pieces of information are useful. Neither alone
answers every control-flow question.

A structured conditional such as `scf.if` carries a choice between
regions instead of two ordinary block successors on the parent.
`RegionBranchOpInterface` describes transfers among a parent operation
and its regions. If your picture of a program misses the conditional,
check which kind of control flow the pass actually follows.

## Ask a different question about identical operation names

Consider two unsigned divisions. The first divides by four. The second
divides by a caller-supplied number after a guard. Is it safe to move
both divisions before the conditional?

```mlir
func.func @scale_or_zero(%x: i32, %d: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %four = arith.constant 4 : i32
  %ok = arith.cmpi ne, %d, %zero : i32
  %r = scf.if %ok -> (i32) {
    %a = arith.divui %x, %four : i32
    %b = arith.divui %a, %d : i32
    scf.yield %b : i32
  } else {
    scf.yield %zero : i32
  }
  return %r : i32
}
```

For `x = 40` and `d = 2` the result is 5. For `d = 0` the original
returns zero without dividing. Executing the first division eagerly
would still be defined. Executing the second eagerly could introduce
division by zero. Both have the same operation name and both have no
memory effects.

The `ConditionallySpeculatable` interface lets a dialect answer
according to the operands of each instance. In this revision,
[the unsigned division hook](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Arith/IR/ArithOps.cpp#L947)
looks for a range excluding zero. A generic pass can call
`mlir::isSpeculatable(op)`. Even a positive answer leaves other checks
to the pass, including operand availability, effects and profitability.
Permission to move the first division does not imply that doing so saves
work.

Compare `divui ConditionallySpeculatable` and
`addi ConditionallySpeculatable` in the
[arithmetic lookup](../arith.md#operation-index). Both answer
the same query. Only the addition in this pair also carries
`AlwaysSpeculatable` through `Pure`. Finding an interface in a
record tells you **which question you can ask**. Looking at
`%four` versus `%d` shows why you may have to ask it separately
at each use of an operation kind.

## Which object should answer?

Operation interfaces cover questions such as how to branch, call,
infer a result or bufferize a particular operand. Type interfaces can
describe representation or layout behavior for a kind of data.
Attribute interfaces let different encoding attributes implement the
same queries. A dialect interface can provide a policy spanning a
whole family of operations, as in the inliner's dialect-specific
legality checks.

The right choice follows the owner of the information. A loop knows
what its induction variable is. A layout attribute knows how it maps
dimensions. A dialect's inlining rules may need to compare both a call
and the destination region. Keep a query close to the object that can
answer it reliably.

## When the query has no model

External models let a library teach an existing operation how to
participate in a particular pass without adding the pass as a dependency
of the original dialect. A common example is a bufferization model for
tensor operations. A tool can therefore parse a tensor program while
lacking a model that another tool loads.

When a query fails, first check whether the operation is expected to
support it. If it is, check whether the tool registers the extension
in its `DialectRegistry`. Some dialects explicitly promise an interface.
A missing promised implementation can trigger a diagnostic in a
checking build. In other cases a checked cast simply yields no interface.
An optimization needing a proof should then skip the rewrite. A required
conversion may need to report the unsupported operation.

The [interface implementation guide](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/Interfaces.md)
explains generated, fallback and external models. Continue to
[Verification](verification.md) for interface-provided checks or
[Side Effects](side-effects.md) for the consequences of an inaccurate
answer.
