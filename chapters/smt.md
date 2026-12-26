# `smt` Dialect

A loop loads element `i` of an array of length `n`. The loop
already checks `0 <= i <= n`. Can an optimizer delete a second
test, `i < n`, before the load?

Try an array with a single element. Index 0 works. Index 1 passes
the first test and falls off the end. Deleting the second test
would let an invalid load through. This tiny example illustrates a
general technique: instead of trying to convince a solver that
something is always safe, ask it to **find a case where the proposed
optimization goes wrong**.

SMT stands for satisfiability modulo theories. “Satisfiable” means
there is an assignment of values that makes all the assertions true
together. A theory supplies the rules for those values, such as
mathematical integers, finite-width bit vectors or arrays. MLIR's
`smt` dialect lets a compiler build and transform these questions
as IR before exporting them to a solver. Ordinary arithmetic in
your application will usually stay in [Arith](arith.md); the
query is about the arithmetic.

## Turn a proposed simplification into a question

Write three pieces on paper first:

1. **Assumptions:** the length is positive and the index is
   nonnegative.
2. **Path condition:** the execution reaches the load under the
   proposed guard, `i <= n`.
3. **Violation:** the check we want to delete would have failed,
   so `not (i < n)`.

The last line is easy to get backwards. Asserting `i < n` instead
would ask only whether *some* load is valid. Both the good and the
bad guard have many such loads.

Here is [bounds.mlir](../examples/bounds.mlir). `declare_fun` with
a plain result sort introduces an unknown constant, not a new
random value each time it is used. All occurrences of `%n` refer
to the same length.

```mlir
smt.solver () : () -> () {
  smt.set_logic "QF_LIA"
  %n = smt.declare_fun "n" : !smt.int
  %i = smt.declare_fun "i" : !smt.int
  %zero = smt.int.constant 0
  %pos = smt.int.cmp gt %n, %zero
  %low = smt.int.cmp ge %i, %zero
  %guard = smt.int.cmp le %i, %n
  %inside = smt.int.cmp lt %i, %n
  %outside = smt.not %inside
  smt.assert %pos
  smt.assert %low
  smt.assert %guard
  smt.assert %outside
  smt.check sat {} unknown {} unsat {}
}
```

`QF_LIA` chooses quantifier-free linear integer arithmetic. We
don't need the array contents, an array sort, multiplication of
unknowns, or even an actual loop. The bad event is determined by
two integers and the conditions at this program point. Modeling
less is useful when you can explain **why** the omitted facts
cannot invalidate the conclusion.

## Separate three different tools

```bash
mlir-opt examples/bounds.mlir
mlir-translate --export-smtlib examples/bounds.mlir
mlir-translate --export-smtlib examples/bounds.mlir | z3 -in
```

The first command checks MLIR structure, including operand sorts.
The second prints a solver script. Only the third, with Z3
installed, actually asks for an answer. It prints `sat`. The pair
`(n, i) = (1, 1)` is a witness you can verify yourself. A plain
`check-sat` need not print a witness.

Change only the `le` on the `%guard` line to `lt` and run the
pipeline again. Now it prints `unsat`: `i < n` and its negation
cannot both be true. The repeated test is redundant on this path.
An `unknown` answer would give no such permission. In an optimizer,
keep the check unless a separate argument justifies removing it.

## Core concepts

### SMT Values are Logical Values

SMT values are not ordinary MLIR runtime values.

For example:

```mlir
%x = smt.declare_fun "x" : !smt.int
```

This does not compute an integer at runtime. It declares a symbolic integer
named with the prefix `x`. A solver may assign any integer value to it as long
as all asserted constraints are satisfied.

### Solver Scope

`smt.solver` creates a solver instance and a lifetime for SMT values.

```mlir
smt.solver () : () -> () {
  %x = smt.declare_fun "x" : !smt.int
  %zero = smt.int.constant 0
  %positive = smt.int.cmp gt %x, %zero
  smt.assert %positive
  smt.check sat {} unknown {} unsat {}
}
```

This query has many solutions. For example `x = 1` satisfies `x > 0`.
The assertion restricts the possible assignments. It does not assign 1
to `%x` or turn that SSA value into a machine integer. Run
`mlir-translate --export-smtlib` to see a declaration, an assertion,
`check-sat` and a reset. A second solver region needs its own terms;
it cannot reuse the first region's `%x`.

`smt.solver` can syntactically take non-SMT inputs and return non-SMT results,
which allows MLIR control-flow-style integration. However, the current
SMT-LIB exporter only supports solver scopes with no inputs and no results.

### Assertions and Checks

An assertion adds a boolean formula to the solver state:

```mlir
smt.assert %condition
```

`smt.check` asks whether the current assertions are satisfiable:

```mlir
smt.check sat {} unknown {} unsat {}
```

The operation has three regions because a solver can answer:

- `sat`: the constraints are satisfiable.
- `unsat`: the constraints are contradictory.
- `unknown`: the solver cannot decide.

For SMT-LIB export, the check operation must not produce values and the three
regions must be empty.

### Sorts and Types

SMT calls its types "sorts." MLIR represents them as dialect types:

- `!smt.bool`: boolean sort.
- `!smt.int`: infinite-precision integer sort.
- `!smt.bv<8>`: fixed-size bit-vector sort with width 8.
- `!smt.array<[!smt.int -> !smt.bool]>`: array from integer indices to boolean
  values.
- `!smt.func<(!smt.int, !smt.bool) !smt.bool>`: first-order SMT function.
- `!smt.sort<"name">`: uninterpreted sort.
- `!smt.sort<"name"[!smt.int]>`: parameterized uninterpreted sort use.

SMT function types can have any number of domain sorts but exactly one range
sort. Function types cannot be nested because SMT is first-order here.

### Declare versus Compute

`smt.declare_fun` creates a fresh symbolic value each time.

This is true even when two declarations have the same name prefix:

```mlir
%a = smt.declare_fun "x" : !smt.int
%b = smt.declare_fun "x" : !smt.int
```

`%a` and `%b` are different symbolic values. The string is a naming prefix for
readable export, not an identity key.

This is why `smt.declare_fun` is not marked `Pure`. Generic CSE must not merge
two declarations just because they look textually similar.

### SMT Arrays are Functional

SMT arrays are immutable logical values.

`smt.array.store` does not mutate an array in place. It returns a new array
that is equal to the old array except at one index.

```mlir
%updated = smt.array.store %array[%index], %value
  : !smt.array<[!smt.int -> !smt.bool]>
```

`smt.array.select` reads the value associated with an index:

```mlir
%value = smt.array.select %updated[%index]
  : !smt.array<[!smt.int -> !smt.bool]>
```

This is a logical memory model, not a mutable buffer model.

### Bit-Vectors versus Integers

`!smt.int` is an infinite-precision mathematical integer.

`!smt.bv<N>` is a fixed-width bit-vector.

Use `!smt.int` for mathematical constraints such as:

```text
0 <= x && x < 10
```

Use `!smt.bv<N>` when width and wraparound matter, such as modeling machine
integer arithmetic.

The dialect has conversion operations `smt.int2bv` and `smt.bv2int`, but the
current SMT-LIB exporter in this revision reports these operations as
unsupported for emission.

### Export is the Main Lowering Path

The SMT dialect does not lower to LLVM or executable code in the usual way.

Its main target path is:

```text
smt dialect
  -> mlir-translate --export-smtlib
  -> SMT-LIB text
  -> external solver
```

The exporter also has:

```text
--smtlibexport-inline-single-use-values
```

which prints single-use expressions inline instead of introducing SMT-LIB
`let` bindings.

## Operations

::: {.op-index dialect="smt"}
:::

### Solver and Script Operations

`smt.solver`
: Creates a solver scope and lifetime for SMT values. It contains a region
  that acts like a structured SMT script.

`smt.set_logic`
: Sets the SMT logic string, such as `"QF_LIA"`, `"QF_BV"`, `"AUFLIA"`, or
  `"HORN"`.

`smt.declare_fun`
: Declares a fresh symbolic value or function. If the result type is a
  function sort, export uses SMT-LIB `declare-fun`; otherwise it uses
  `declare-const`.

`smt.apply_func`
: Applies an SMT function value to arguments. The operand and result types
  must match the `!smt.func` domain and range.

`smt.assert`
: Adds a boolean formula to the current solver assertions.

`smt.check`
: Checks satisfiability and branches to `sat`, `unknown`, or `unsat` regions.
  Export supports only the simple no-result form with empty regions.

`smt.push`
: Pushes levels on the assertion stack.

`smt.pop`
: Pops levels from the assertion stack.

`smt.reset`
: Resets the solver.

`smt.yield`
: Terminates SMT regions, including `smt.solver`, `smt.check`,
  `smt.forall`, and `smt.exists`.

### Core Boolean and Formula Operations

`smt.constant`
: Produces `true` or `false`.

`smt.not`
: Boolean negation.

`smt.and`
: Variadic boolean conjunction. Requires at least two operands.

`smt.or`
: Variadic boolean disjunction. Requires at least two operands.

`smt.xor`
: Variadic boolean exclusive OR. Requires at least two operands.

`smt.implies`
: Boolean implication.

`smt.eq`
: Equality over any non-function SMT type. It is variadic and requires at
  least two operands.

`smt.distinct`
: Pairwise distinctness over any non-function SMT type. It is variadic and
  requires at least two operands.

`smt.ite`
: SMT if-then-else expression. The then value, else value, and result have the
  same SMT type.

`smt.forall`
: Universal quantifier. The body must yield exactly one `!smt.bool`.

`smt.exists`
: Existential quantifier. The body must yield exactly one `!smt.bool`.

Quantifiers can carry bound variable name prefixes, a weight, optional pattern
regions, or `no_pattern`. The exporter supports quantifiers and patterns, but
currently rejects `no_pattern`.

### Integer Theory Operations

`smt.int.constant`
: Produces an infinite-precision integer constant.

`smt.int.add`
: Variadic integer addition.

`smt.int.mul`
: Variadic integer multiplication.

`smt.int.sub`
: Binary integer subtraction.

`smt.int.div`
: Binary integer division.

`smt.int.mod`
: Binary integer modulo.

`smt.int.abs`
: Integer absolute value.

`smt.int.cmp`
: Integer comparison. Predicates are:

- `lt`: less than.
- `le`: less than or equal.
- `gt`: greater than.
- `ge`: greater than or equal.

`smt.int2bv`
: Converts an SMT integer to an inferred-width bit-vector result. This is
  modeled for solver APIs such as Z3, but the current SMT-LIB exporter does not
  support emitting it.

### Bit-Vector Operations

`smt.bv.constant`
: Produces a fixed-width bit-vector constant using `#smt.bv<...>`.

`smt.bv.neg`
: Two's-complement unary minus.

`smt.bv.not`
: Bitwise negation.

`smt.bv.add`
: Bit-vector addition.

`smt.bv.mul`
: Bit-vector multiplication.

`smt.bv.udiv`
: Unsigned bit-vector division.

`smt.bv.sdiv`
: Signed bit-vector division.

`smt.bv.urem`
: Unsigned bit-vector remainder.

`smt.bv.srem`
: Signed remainder where the sign follows the dividend.

`smt.bv.smod`
: Signed modulo where the sign follows the divisor.

`smt.bv.and`
: Bitwise AND.

`smt.bv.or`
: Bitwise OR.

`smt.bv.xor`
: Bitwise exclusive OR.

`smt.bv.shl`
: Shift left.

`smt.bv.lshr`
: Logical shift right.

`smt.bv.ashr`
: Arithmetic shift right.

`smt.bv.cmp`
: Signed or unsigned bit-vector comparison. Predicates are:

- `slt`, `sle`, `sgt`, `sge`
- `ult`, `ule`, `ugt`, `uge`

`smt.bv.concat`
: Concatenates two bit-vectors.

`smt.bv.extract`
: Extracts a slice of bits starting at a low bit. The result width determines
  the high bit.

`smt.bv.repeat`
: Repeats one bit-vector value multiple times by repeated concatenation.

`smt.bv2int`
: Converts a bit-vector to an SMT integer. It can treat the bit-vector as
  unsigned or as signed two's-complement when the `signed` marker is present.
  The current SMT-LIB exporter does not support emitting it.

### Array Operations

`smt.array.broadcast`
: Constructs a constant array where every index maps to the same value.

`smt.array.select`
: Reads the value associated with an index.

`smt.array.store`
: Returns a new array with one index updated to a new value.

These correspond to the SMT array theory, not MLIR memory mutation.

## Transformations

### Generic MLIR Transformations

The SMT dialect does not define a large set of ordinary optimization passes.

Most expression operations are pure, so generic MLIR infrastructure such as
verification, round-trip parsing, and CSE can still be useful.

The important exception is `smt.declare_fun`. It is not pure because each
operation creates a fresh symbolic value. A CSE pass must not merge two
declarations, even if they use the same name prefix and type.

Constants such as `smt.constant`, `smt.int.constant`, and `smt.bv.constant`
have constant-like behavior and folders.

### Transform Dialect SMT Extension

A scheduling script might require a positive tile width. The
[Transform dialect](transform.md) represents the width as a parameter.
An SMT formula needs a logical value instead. The region below gives
the same width two names in those two representations.

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %root: !transform.any_op {transform.readonly}) {
    %tile = transform.param.constant 8 -> !transform.param<i64>
    transform.smt.constrain_params(%tile) : (!transform.param<i64>) -> () {
    ^bb0(%width: !smt.int):
      %zero = smt.int.constant 0
      %positive = smt.int.cmp gt %width, %zero
      smt.assert %positive
    }
    transform.yield
  }
}
```

Save the module as `tile-check.mlir`. Compare these two commands:

```bash
mlir-opt tile-check.mlir
mlir-opt tile-check.mlir --transform-interpreter
```

The first verifies the correspondence between the integer parameter
`%tile` and the logical integer `%width`. There is no returned parameter,
hence the empty result list. The second command tries to execute
the operation and reports `op does not have interpreted semantics yet`
on this revision. This is an **expected diagnostic**, not evidence
that 8 fails the inequality. Changing 8 to zero still passes the
structural check and reaches the same interpreter limitation.

[The verifier and interpreter](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Transform/SMTExtension/SMTExtensionOps.cpp#L30)
are separate methods. The latter returns a silenceable failure
without running a solver. For a logical answer, put the question in
a standalone `smt.solver` region and use the export path below.
Do not treat a verified schedule as a proof of its preconditions.

## Conversions and export

### SMT-LIB Export

The main conversion path is SMT-LIB export:

```bash
mlir-translate --export-smtlib input.mlir
```

The exporter maps SMT dialect constructs to SMT-LIB text:

- `smt.solver` becomes a solver script section.
- `!smt.bool` becomes `Bool`.
- `!smt.int` becomes `Int`.
- `!smt.bv<N>` becomes `(_ BitVec N)`.
- `!smt.array<[A -> B]>` becomes `(Array A B)`.
- `!smt.sort<"name">` becomes an uninterpreted sort declaration.
- `smt.declare_fun` becomes `declare-const` or `declare-fun`.
- `smt.assert` becomes `assert`.
- `smt.check` becomes `check-sat`.
- Boolean, integer, bit-vector, array, quantifier, and function-application
  expressions are printed as SMT-LIB terms.

The option:

```bash
mlir-translate --export-smtlib --smtlibexport-inline-single-use-values input.mlir
```

prints single-use expressions inline instead of introducing `let` bindings.

### Export Limitations

The current exporter is intentionally stricter than the dialect.

For export:

- `smt.solver` must have no inputs and no results.
- An exported solver body must contain only SMT dialect operations.
- `smt.check` must have no results.
- The `sat`, `unknown`, and `unsat` regions of exported `smt.check` must be
  empty.
- `smt.int2bv` and `smt.bv2int` are currently rejected by the exporter.
- Quantifier `no_pattern` is currently rejected by the exporter.

These limitations do not mean the operations are invalid MLIR. They mean that
this particular SMT-LIB emission path does not yet support them.

### No Executable Lowering

The SMT dialect is not normally lowered to LLVM, SPIR-V, or machine code.

It represents solver queries. The external solver is the consumer.

If a compiler needs runtime solver calls, that is a separate runtime API
problem. The `smt` dialect itself is the logical formula representation.

## More examples

### Integer Range Query

This example asks whether there exists an integer `x` such that:

```text
0 <= x && x < 10
```

```mlir
smt.solver () : () -> () {
  smt.set_logic "QF_LIA"
  %x = smt.declare_fun "x" : !smt.int
  %zero = smt.int.constant 0
  %ten = smt.int.constant 10
  %ge_zero = smt.int.cmp ge %x, %zero
  %lt_ten = smt.int.cmp lt %x, %ten
  %in_range = smt.and %ge_zero, %lt_ten
  smt.assert %in_range
  smt.check sat {} unknown {} unsat {}
}
```

This should be satisfiable because many integers, such as `0`, satisfy the
constraints.

### Bit-Vector Query

This example uses fixed-width arithmetic.

```mlir
smt.solver () : () -> () {
  smt.set_logic "QF_BV"
  %x = smt.declare_fun "x" : !smt.bv<8>
  %one = smt.bv.constant #smt.bv<1> : !smt.bv<8>
  %sum = smt.bv.add %x, %one : !smt.bv<8>
  %same = smt.eq %sum, %x : !smt.bv<8>
  %changed = smt.not %same
  smt.assert %changed
  smt.check sat {} unknown {} unsat {}
}
```

An assignment such as `x = 255` makes `sum = 0`, so `changed`
is true. To ask if adding one *always* changes this bit vector, assert
`%same` instead. That version looks for an exception, just as in
the bounds example.

### Array Query

This example constructs a constant array, stores `true` at index `0`, selects
that index, and asserts the selected value.

```mlir
smt.solver () : () -> () {
  smt.set_logic "QF_AUFLIA"
  %zero = smt.int.constant 0
  %false = smt.constant false
  %true = smt.constant true
  %base = smt.array.broadcast %false : !smt.array<[!smt.int -> !smt.bool]>
  %updated = smt.array.store %base[%zero], %true
    : !smt.array<[!smt.int -> !smt.bool]>
  %selected = smt.array.select %updated[%zero]
    : !smt.array<[!smt.int -> !smt.bool]>
  smt.assert %selected
  smt.check sat {} unknown {} unsat {}
}
```

The array value is immutable. `%updated` is a new array value.

### Quantified Formula

This example asserts a trivial universally quantified formula.

```mlir
smt.solver () : () -> () {
  smt.set_logic "AUFLIA"
  %formula = smt.forall ["i"] {
  ^bb0(%i: !smt.int):
    %zero = smt.int.constant 0
    %non_negative = smt.int.cmp ge %i, %zero
    %trivial = smt.implies %non_negative, %non_negative
    smt.yield %trivial : !smt.bool
  }
  smt.assert %formula
  smt.check sat {} unknown {} unsat {}
}
```

The quantifier body binds `%i` as a symbolic integer. The body must yield one
boolean value.

## What did the proof leave out?

A correct solver can answer the wrong question. Before relying on
the result, compare the model with the program.

- **Representation.** Mathematical integers never wrap. In unsigned
  eight-bit arithmetic, `255 + 1` is zero. A proof that an increment
  always increases the value needs a no-wrap precondition or a
  finite-width model. Signed and unsigned comparisons also disagree
  about whether the bit pattern `0xff` is less than zero.
- **Reachability.** Ask for a satisfying assignment of the assumptions
  and path condition *without* the violation. If that is already
  unsatisfiable, the proof might only say that your model never
  reaches the load. Check whether that matches the program.
- **Identity.** The argument used the same length at both tests.
  If another operation can resize a container in between, two reads
  of “the length” need not denote the same value. Reusing one symbol
  can accidentally assert the fact you needed to prove.
- **Scope.** The query says nothing about whether storage is still
  alive, whether the index refers to the right dimension, or whether
  computing a byte offset overflows. A valid index is one condition
  for a valid memory access, not the entire proof.

For a second experiment, remove the positive-length assertion in
the original query. The empty case `n = i = 0` becomes another
witness. The corrected strict guard still rules out a bad access.
This tells you which assumption was incidental to this proof.

## Common mistakes

- `smt.declare_fun` creates a fresh symbolic value every time. The name string
  is only a prefix for readability.
- `!smt.int` is infinite precision. It is not the same as `i32` or `i64`.
- `!smt.bv<N>` is fixed-width. Use it when bit width and wraparound matter.
- SMT arrays are immutable logical arrays, not mutable memrefs.
- `smt.array.store` returns a new array value.
- `smt.check` has three possible outcomes: `sat`, `unsat`, and `unknown`.
- The dialect can represent solver-control regions with results, but the
  SMT-LIB exporter only supports simple no-result checks.
- The SMT-LIB exporter only supports solver scopes with no inputs and no
  results.
- The exporter rejects non-SMT operations inside exported solver scopes.
- `smt.int2bv`, `smt.bv2int`, and quantifier `no_pattern` are present in the
  dialect but currently unsupported by the SMT-LIB exporter.
- Transform dialect SMT constraints are present as IR, but the current
  interpreter semantics are still a TODO.

## Source references

Primary definitions:

- [`mlir/include/mlir/Dialect/SMT/IR/SMT.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SMT/IR/SMT.td)
- [`mlir/include/mlir/Dialect/SMT/IR/SMTDialect.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SMT/IR/SMTDialect.td)
- [`mlir/include/mlir/Dialect/SMT/IR/SMTTypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SMT/IR/SMTTypes.td)
- [`mlir/include/mlir/Dialect/SMT/IR/SMTAttributes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SMT/IR/SMTAttributes.td)
- [`mlir/include/mlir/Dialect/SMT/IR/SMTOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SMT/IR/SMTOps.td)
- [`mlir/include/mlir/Dialect/SMT/IR/SMTIntOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SMT/IR/SMTIntOps.td)
- [`mlir/include/mlir/Dialect/SMT/IR/SMTBitVectorOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SMT/IR/SMTBitVectorOps.td)
- [`mlir/include/mlir/Dialect/SMT/IR/SMTArrayOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SMT/IR/SMTArrayOps.td)
- [`mlir/lib/Dialect/SMT/IR/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/SMT/IR)
- [`mlir/include/mlir/Dialect/Transform/SMTExtension/SMTExtensionOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Transform/SMTExtension/SMTExtensionOps.td)
- [`mlir/lib/Dialect/Transform/SMTExtension/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Transform/SMTExtension)
- [`mlir/include/mlir/Target/SMTLIB/ExportSMTLIB.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Target/SMTLIB/ExportSMTLIB.h)
- [`mlir/lib/Target/SMTLIB/ExportSMTLIB.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/SMTLIB/ExportSMTLIB.cpp)
- [`mlir/test/Dialect/SMT/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/SMT)
- [`mlir/test/Target/SMTLIB/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Target/SMTLIB)
- [`mlir/test/Target/ExportSMTLIB/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Target/ExportSMTLIB)

All SMT dialect operations covered in this chapter:

- `smt.and`
- `smt.apply_func`
- `smt.array.broadcast`
- `smt.array.select`
- `smt.array.store`
- `smt.assert`
- `smt.bv.add`
- `smt.bv.and`
- `smt.bv.ashr`
- `smt.bv.cmp`
- `smt.bv.concat`
- `smt.bv.constant`
- `smt.bv.extract`
- `smt.bv.lshr`
- `smt.bv.mul`
- `smt.bv.neg`
- `smt.bv.not`
- `smt.bv.or`
- `smt.bv.repeat`
- `smt.bv.sdiv`
- `smt.bv.shl`
- `smt.bv.smod`
- `smt.bv.srem`
- `smt.bv.udiv`
- `smt.bv.urem`
- `smt.bv.xor`
- `smt.bv2int`
- `smt.check`
- `smt.constant`
- `smt.declare_fun`
- `smt.distinct`
- `smt.eq`
- `smt.exists`
- `smt.forall`
- `smt.implies`
- `smt.int.abs`
- `smt.int.add`
- `smt.int.cmp`
- `smt.int.constant`
- `smt.int.div`
- `smt.int.mod`
- `smt.int.mul`
- `smt.int.sub`
- `smt.int2bv`
- `smt.ite`
- `smt.not`
- `smt.or`
- `smt.pop`
- `smt.push`
- `smt.reset`
- `smt.set_logic`
- `smt.solver`
- `smt.xor`
- `smt.yield`

SMT-related transform/export operations and commands covered:

- `transform.smt.constrain_params`
- `mlir-translate --export-smtlib`
- `mlir-translate --export-smtlib --smtlibexport-inline-single-use-values`
