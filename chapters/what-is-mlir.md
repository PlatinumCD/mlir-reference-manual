# What Is MLIR?

In the [counter example](introduction.md) we could ask two different
questions about a conditional. Which expression does each arm compute?
Which block does the processor visit next? The first question is easy
when we have `scf.if`. The second becomes easier once we introduce
branches. We changed representations to make a particular job easier.

MLIR stands for *Multi-Level Intermediate Representation*. An intermediate
representation, or IR, is a form of a program that a compiler can inspect
and change. MLIR provides the data structures, rules and tools to build
many such representations. A program can contain a high-level operation
such as a matrix product alongside explicit address calculations. A pass
can work on one of those concerns while leaving the other intact.

To see why a compiler author would want that flexibility, let's take a
second program apart and put it back together.

## A loop with two kinds of numbers

Imagine a game that records points for each round. We need the total
for whatever number of rounds the caller supplies. In ordinary pseudocode
the calculation is short.

```text
total = 0
for i from 0 up to but excluding length(data)
    total = total + data[i]
return total
```

The source language hides several decisions. What happens if the list
is empty? How wide is a score? What type can hold an addressable position?
Can another part of the program modify the data? A compiler must settle
some of these immediately. Others can wait until it knows the target
machine.

Here is a complete MLIR function, [`score.mlir`](../examples/score.mlir). It accepts a one-dimensional
view of memory. The question mark means that different calls can supply
different lengths. We use ordinary 32-bit addition with wraparound and
assume the input can be read for the duration of the call.

```mlir
func.func @score(%data: memref<?xi32>) -> i32 {
  %lo = arith.constant 0 : index
  %step = arith.constant 1 : index
  %init = arith.constant 0 : i32
  %n = memref.dim %data, %lo : memref<?xi32>
  %total = scf.for %i = %lo to %n step %step
      iter_args(%acc = %init) -> (i32) {
    %item = memref.load %data[%i] : memref<?xi32>
    %next = arith.addi %acc, %item : i32
    scf.yield %next : i32
  }
  return %total : i32
}
```

Read the function in three passes. First identify the sizes and types.
Then trace one execution. Finally, look at what the compiler can change
without altering that execution.

### What can the compiler know before a call?

The type `memref<?xi32>` fixes the rank at one and the element type at
`i32`. The length remains open. `memref.dim` asks for the size of axis
zero. On an input of three scores it produces 3. The same function works
when the length is zero.

There are two constants with the number zero. Try swapping them. The loop
expects lower bound, upper bound, step and induction variable to agree
in type. We chose `index`, the type used here for positions and sizes.
An element loaded from the list has type `i32`, so the accumulator starts
with a separate `i32` zero. On a 64-bit target a later conversion may
choose 64 bits for positions while keeping exactly 32 bits for points.
Combining the zeros just because their printed digits agree would lose
that distinction.

### Where does assignment go?

In the pseudocode, `total` appears on both sides of an assignment. MLIR
uses *static single assignment* (SSA). Each value has one definition.
To express a running total, the loop accepts a value and produces a new
one on each trip. The body calls its incoming value `%acc`, computes
`%next` and hands that value back with `scf.yield`.

For the input `[4, -1, 6]`, record the value at each step.

| Position `%i` | Incoming `%acc` | Loaded `%item` | Yielded `%next` |
|---|---|---|---|
| 0 | 0 | 4 | 4 |
| 1 | 4 | -1 | 3 |
| 2 | 3 | 6 | 9 |

There is only one definition of `%acc` in the text. Each time control
enters the body, that block argument receives a new dynamic value. At loop
exit `%total` receives the last one, 9. With an empty input the body never
runs. The initial value passes straight through to `%total`, so the answer
is 0. Testing zero trips is an excellent way to catch a faulty loop rewrite.

### Who owns the code between the braces?

The loop is an **operation**. It owns a **region** for its body. In this
case the region contains one **block** with two arguments, `%i` and
`%acc`. The block contains three more operations. The function is another
operation, with its own body region. This pattern of nesting continues up
to the module that `mlir-opt` supplies around the function.

Now trace a different relationship. The load uses `%data` from the
function entry, defines `%item` and supplies it to the addition. The
addition supplies the yield. These are *use-def relationships*. The load
belongs to the loop body, yet the data it uses can come from outside
that body. That explains why outlining a loop into a helper function
requires extra parameters even when the loop header stays the same.

You can draw the two relationships separately.

```text
Containment                         Data dependencies within one trip

func.func                           %data, %i
  scf.for                               |
    memref.load                        load
    arith.addi                          |       %acc
    scf.yield                         %item       |
                                        +---add---+
                                             |
                                           %next
                                             |
                                           yield
```

A walk over containment finds every load in the function. Following the
uses of `%item` finds just the consumers of this particular load. Which
one to traverse is often the first design decision in a pass.

## How four dialects cooperate

A dialect defines a vocabulary and the rules for using it. Read the prefix
of each operation in `@score` and ask which part of the original problem
it addresses.

| Dialect | Decision visible in this example | A rule it contributes |
|---|---|---|
| [`func`](func.md) | How the caller supplies data and gets a result | The return types agree with the signature. |
| [`memref`](memref.md) | How to ask for the length and read an element | A load uses one index per dimension. |
| [`scf`](scf.md) | How often to run the body and carry a total | The step is positive and the upper bound exclusive. |
| [`arith`](arith.md) | How to represent the zeros and add scores | This integer add has matching operand and result types. |

The common [`builtin`](builtin.md) dialect also supplies types and
attributes, including the types of the numbers and the memory view. Even
something that looks like a literal involves two ideas. The zero in
`arith.constant 0 : i32` is a fixed **attribute**. The operation makes
that information available as an SSA **value** so the loop can take it
as an input. The loop can also accept a starting score supplied by a
caller. Nothing about the loop needs to change except where that initial
value comes from.

A dialect can define custom types, attributes or operations in any useful
combination. It can expose behavior through an **interface**, a common API
used by generic code. A **trait** can supply shared checks or behavior to
a class of operations. For instance, identifying the yield as a terminator
lets the framework check its placement. Understanding *which* value flows
back across the loop also requires the surrounding operation's rules.

## Watch control flow become explicit

Try the following command with the original function.

```bash
mlir-opt score.mlir --convert-scf-to-cf
```

Focus on the part after `memref.dim`. The following excerpt renames the
blocks and values to emphasize the connection to the source.

```mlir
  cf.br ^test(%lo, %init : index, i32)
^test(%i: index, %acc: i32):
  %more = arith.cmpi slt, %i, %n : index
  cf.cond_br %more, ^body, ^done
^body:
  %item = memref.load %data[%i] : memref<?xi32>
  %next = arith.addi %acc, %item : i32
  %j = arith.addi %i, %step : index
  cf.br ^test(%j, %next : index, i32)
^done:
  return %acc : i32
```

Before the first test, the incoming pair is `(0, 0)`. At the end of the
first trip it is `(1, 4)`. At the end of the last it is `(3, 9)`. The test
fails and the return uses 9. For an empty input the first test already
fails, before any load. The placement of that test is part of the program's
meaning. Moving the load earlier could read outside the buffer.

The loop has become a control-flow graph, or CFG. Its nodes are blocks,
and its edges describe where execution can continue. Notice which parts
are unchanged. The load still understands the shape of `%data`. The
arithmetic still distinguishes scores from positions. Lowering just
the control flow did useful work while leaving the representation of
memory open for another pass.

## Which part of the compiler does what?

A compiler developer who wants to change this program has several jobs.
They often appear together, so it helps to name them separately.

**Verification** checks whether the pieces agree. A yield carrying an
`index` where the loop promises an `i32` violates a checkable rule. A
well-typed load can still use an invalid position at runtime. A verifier
cannot generally predict each caller's arguments.

**Analysis** derives facts that a transformation needs. To reuse a value
loaded earlier, a pass needs to show that execution reached the earlier
load and that no intervening write could have changed the observed
element. A write through another name can matter if both names refer to
the same storage.

**Transformation** covers changes to the IR. A local simplification such
as removing an add of zero is one kind. Changing how a loop is represented
is another. The *pass* is the unit the compiler schedules. One pass might
apply hundreds of individual rewrite patterns or simply report analysis
results without changing the program.

**Dialect conversion** gives a pass a way to state which operations
may remain and supply patterns that turn unsupported ones into supported
ones. A program can pass verification and still contain a valid `scf.for`
that the next consumer cannot handle. *Lowering* describes the direction
toward a more concrete implementation. Dialect conversion is one way to
implement it.

A **pipeline** arranges these jobs in an order. A pass that splits a loop
into tiles can use the bounds and step on `scf.for` directly. After CFG
conversion it would have to recognize a loop from its branches and
recover that information. Conversely, a translator prepared for explicit
branches benefits from the change. Choose the point of conversion by
asking which consumer still needs the structure.

## How far does this extend?

The same framework can express computation before anyone has chosen a
buffer for the scores. A frontend might start with a reduction over a
tensor. A pass may choose a loop or a library call. A later pass may
introduce memory references, and another may compute explicit addresses.
The [`linalg`](linalg.md), [bufferization](terminology/bufferization.md)
and [`llvm`](llvm.md) chapters explore decisions along that path.

A compiler need not end at machine instructions. CIRCT uses operations
and regions to represent hardware. In a graph of combinational logic,
textual order alone does not tell you when a signal changes. The owning
operation defines what executing or evaluating a region means. This is
one reason to learn the rules of [regions](terminology/region.md) before
applying a familiar loop optimization to unfamiliar IR.

For the next step, the [terminology guide](terminology/index.md) connects
the text you just read to the APIs a pass uses. The
[external ecosystem guide](external-ecosystem.md) shows how projects
define new dialects and which tools can read them. The
[MLIR language reference](https://mlir.llvm.org/docs/LangRef/) specifies
the common rules for operations, value scope and region kinds.
