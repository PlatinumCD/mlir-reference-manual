# CIRCT `ssp` Dialect

You need two products and their sum. Each multiplier has a latency of
three cycles and the adder takes one. How long does the computation
take? Four cycles sounds plausible: multiply in parallel and then
add. Seven sounds plausible too: multiply twice, then add. Our first
schedule takes **five**.

What we left out is the rate at which a new multiply can **start**.
The problem below has one multiplier issue slot per cycle. A product
takes three cycles to appear, but another multiply can start on the
very next cycle. The distinction between latency and throughput is
much easier to see when both are written into a scheduling problem.

CIRCT's `ssp` dialect serializes scheduling problems. It is useful
when you want to test a scheduler, explain a resource conflict or
isolate a performance question from the hardware that raised it.
The graph contains dependencies and costs, not executable arithmetic.

## Read the model before solving it

[schedule.mlir](../examples/circt/schedule.mlir) declares a
`SharedOperatorsProblem`. Its library describes how long each kind
of operation takes. Its resource section limits how many uses can
start together. The graph says which result depends on which input.

```mlir
ssp.instance @Pair of "SharedOperatorsProblem" {
  library {
    operator_type @mul [latency<3>]
    operator_type @add [latency<1>]
    operator_type @out [latency<0>]
  }
  resource { resource_type @unit [limit<1>] }
  graph {
    %a = operation<@mul>() uses[@unit]
    %b = operation<@mul>() uses[@unit]
    %sum = operation<@add>(%a, %b)
    operation<@out> @sink(%sum)
  }
}
```

`%a` and `%b` are dependency handles. There are no operand bit widths
or actual multiplicands. Neither multiply depends on the other;
the only reason to separate their start times is their shared use
of `@unit`. The zero-latency `@sink` makes the moment the sum is
available explicit.

```bash
circt-opt examples/circt/schedule.mlir \
  --ssp-schedule='scheduler=simplex options=last-op-name=sink' \
  --ssp-roundtrip='check=true verify=true' -o solved.mlir
```

The `t` properties in `solved.mlir` are **start times**. Add the
latency from the library to find the earliest use of each result.

| Node | Start | Latency | Available | Reason |
|:--|--:|--:|--:|:--|
| First multiply | 0 | 3 | 3 | No dependency |
| Second multiply | 1 | 3 | 4 | Issue slot occupied at 0 |
| Add | 4 | 1 | 5 | Waits for both products |
| Sink | 5 | 0 | 5 | Waits for the sum |

Interchanging the products would be equally good. Do not make a
regression test depend on one tie-breaking choice if the only
requirement is the completion time. The lower bound here is easy
to derive: at least one multiply starts no earlier than 1, so its
product arrives no earlier than 4. The final addition needs one
more cycle. The displayed schedule meets that bound.

## Change one constraint

Increase `limit<1>` to `limit<2>` in the **unscheduled** problem
and run the command again. Both products start at 0. The add starts
at 3 and the sink at 4. A second issue slot improves completion by
one cycle, not three. Conversely, if a real multiplier needs three
cycles before accepting another input, the original resource model
overstates its capabilities. A latency of three by itself did not
reserve three consecutive start slots.

## Core Model

An SSP instance has three main parts.

`ssp.library` contains `ssp.operator_type` declarations. An operator type
describes a kind of operation in the target problem model, such as memory,
addition, multiplication, or an implicit node. Operator types can carry
properties such as latency, incoming delay, or outgoing delay.

`ssp.resource` contains `ssp.resource_type` declarations. A resource type
describes a constrained resource, such as a read port, write port, functional
unit, or shared operator pool. Resource types can carry properties such as a
usage limit.

`ssp.graph` contains `ssp.operation` nodes. Operations form the dependence graph
that the scheduler must schedule. Def-use dependences are represented with MLIR
SSA operands and results. Auxiliary dependences are represented with symbol
references to named operations. This split is important: the CIRCT scheduling
infrastructure already treats SSA def-use edges as dependences, so auxiliary
edges must be stored separately to avoid double counting.

Properties are dialect attributes stored on instances, operations, operator
types, resource types, or dependences. They connect the textual IR to concrete
C++ problem classes such as `Problem`, `CyclicProblem`,
`SharedOperatorsProblem`, `ModuloProblem`, `ChainingProblem`, and
`ChainingCyclicProblem`.

## Operation reference

::: {.op-index dialect="ssp"}
:::

`ssp.instance` is the top-level scheduling problem container. It has a problem
name string, optional symbol name, optional problem properties, and a single
body. In the normal structured form, that body contains a library, a resource
library, and a graph.

`ssp.library` is a symbol table container for operator types. It can appear
inside an instance or stand alone so multiple instances can refer to the same
operator library.

`ssp.operator_type` declares an operator type symbol and its properties.
Examples include `latency<1>`, `incDelay<...>`, and `outDelay<...>`, depending
on the scheduling problem class.

`ssp.resource` is a symbol table container for resource types. It can also be
stand-alone, which is useful when resource descriptions are shared.

`ssp.resource_type` declares a resource type symbol and its properties. The most
visible built-in resource property is `limit<...>`.

`ssp.graph` contains the operations that make up the dependence graph for an
instance.

`ssp.operation` is a scheduling node. It can have zero or more `none`-typed SSA
operands, zero or more `none`-typed SSA results, an optional symbol name,
optional auxiliary dependences, and optional properties. Its custom syntax puts
the linked operator type near the operation keyword and resource uses in a
`uses[...]` clause.

## Attributes and Properties

The dialect defines `#ssp.dependence`, an internal dependence-edge attribute.
It records an operand index, an optional source symbol reference for auxiliary
dependences, and optional dependence properties. The custom syntax of
`ssp.operation` normally hides this attribute from beginners.

`opr` links an operation to an operator type. `rsrcs` links an operation to one
or more resource types. `t` records an operation start time. `latency` records
operator latency. `dist` records a cyclic dependence distance. `II` records a
cyclic initiation interval on an instance. `z` records a start time within a
cycle for chaining problems. `incDelay` and `outDelay` describe operator delay
properties for chaining. `limit` records the capacity of a resource type.

These properties are not arbitrary comments. Their TableGen base classes
generate methods for loading values into, and saving values from, the matching
`circt::scheduling` C++ problem classes.

## Transformations and conversions

`ssp-print` loads each `ssp.instance` into the matching scheduling problem class
and dumps the problem as a DOT graph. It supports the built-in problem classes
handled by the scheduling infrastructure.

`ssp-roundtrip` loads an instance into a C++ scheduling problem and writes it
back as SSP IR. It has options to check input constraints and verify solution
constraints. This is useful for testing that the SSP import/export path
preserves the problem structure and properties.

`ssp-schedule` runs a scheduler and replaces the original instances with the
scheduled results. Its `scheduler` option dispatches to `simplex` by default,
or to `asap`. When CIRCT is built with OR-Tools support, `lp` and `cpsat`
schedulers are also available. The `options` string can designate the objective
operation with `last-op-name=...` and can provide a `cycle-time=...` value for
chaining problems.

The most important conversion utilities live in
[`include/circt/Dialect/SSP/Utilities.h`](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/SSP/Utilities.h). They convert between `ssp::InstanceOp` and
`circt::scheduling::Problem` subclasses through `loadProblem` and `saveProblem`
helpers. This is not a normal MLIR dialect conversion from hardware IR to SSP.
Instead, it is a bridge between textual problem instances and CIRCT's scheduling
data structures.

## Make a plausible schedule fail

Return to the solution with `limit<1>`. In a scratch copy change
the second multiply's `t<1>` to `t<0>`. Leave all other times
unchanged. Both results still arrive before the addition. Check
the edited file **without scheduling it again**:

```bash
circt-opt conflict.mlir --ssp-roundtrip='check=true verify=true'
```

The verifier reports that resource `unit` is oversubscribed at time
step 0: two operations, limit one. A dependency-only check would
have accepted it. Rerunning the scheduler first could silently fix
the very mistake you wanted to diagnose.

A feasible solution is not a hardware implementation. It does not
instantiate a multiplier, add registers to hold the early product
or route the inputs. See [LoopSchedule](circt-loopschedule.md) for
how a loop can retain its computation while recording a schedule,
and [Pipeline](circt-pipeline.md) for an explicit stage boundary.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/SSP/SSP.td)
- [Pipelined resources with limited issue slots](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Scheduling/shared-operators-problems.mlir)
- [Resource-capacity diagnostics](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Scheduling/shared-operators-problem-errors.mlir)
- [Cyclic and chaining examples](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/SSP/Transforms/schedule.mlir)
- [Problem and solution properties](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/SSP/roundtrip.mlir)
