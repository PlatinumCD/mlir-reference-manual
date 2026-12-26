# `async` Dialect

The price of two items is computed by one task. A second task
adds a fee. The caller can submit both before it knows the
subtotal. What prevents the second task from adding the fee to
a value that has not arrived yet?

The `async` dialect represents a result that **will become
available** separately from the data inside it. That lets the
compiler describe a dependency without forcing the caller to
wait immediately. A scheduler can run ready work while another
task waits. It cannot change which values a dependent task must
receive.

## Separate submission from availability

The [quote example](../examples/quote.mlir) uses tiny operations so
the dependencies are easy to see. Actually creating two tasks for
two integer operations would usually cost more than the work.

```mlir
func.func @quote(%price: i32, %fee: i32) -> i32 {
  %done, %subtotal = async.execute -> !async.value<i32> {
    %two = arith.constant 2 : i32
    %cost = arith.muli %price, %two : i32
    async.yield %cost : i32
  }
  %finished, %total = async.execute (%subtotal as %base: !async.value<i32>)
      -> !async.value<i32> {
    %sum = arith.addi %base, %fee : i32
    async.yield %sum : i32
  }
  %answer = async.await %total : !async.value<i32>
  return %answer : i32
}
```

Use a unit price of 18 and a fee of 6. Trace the names in the order
they become useful, which may differ from the order in which the
surrounding function submits work.

| Name | Type | Meaning |
|---|---|---|
| `%done` | `!async.token` | Completion of the first task. |
| `%subtotal` | `!async.value<i32>` | A handle for the promised price of two items. |
| `%base` | `i32` | The actual subtotal, 36, available inside the dependent task. |
| `%total` | `!async.value<i32>` | A handle for the final price. |
| `%answer` | `i32` | The value 42 after a successful wait. |

The second `async.execute` takes `%subtotal` as an explicit async
operand. The syntax `as %base` names the unwrapped payload in the
body. The fee is already an ordinary argument and can be captured.
Adding `%subtotal` directly to `%fee` would confuse a handle for an
integer.

Why don't we await `%done` first? The second task needs the data,
and the value dependency already expresses that. A token is useful
when the first task has an effect such as writing a buffer and the
second task must wait for that effect even if no scalar flows
between them. An explicit dependency list in square brackets
expresses that order.

## Read the lower-level scheduling code

```bash
mlir-opt examples/quote.mlir --async-to-async-runtime
```

The result is much longer. Start in `@quote` and find two calls to
outlined functions. Follow the first call's value result into the
second call. The task body that used to add the fee now has a
suspension point and an `async.runtime.await_and_resume`. It can
resume when the subtotal is available. The successful path loads
the payload, adds the fee, stores the result and marks it available.
There is also a path for an input in an error state.

In the caller, `async.await` becomes a runtime wait, an error check
and a payload load. These extra steps explain the cost of exposing
tiny tasks. They also explain why an ordinary memory load is not a
substitute for waiting on a result.

## Run the task graph

The input includes a zero-argument `@main`. On a Linux LLVM build
that provides the MLIR async runtime, set `LLVM_BUILD` to the build
directory containing `lib/libmlir_async_runtime.so`.

```bash
mlir-opt examples/quote.mlir --async-to-async-runtime \
  --async-runtime-ref-counting --async-runtime-ref-counting-opt \
  --convert-async-to-llvm --convert-to-llvm --reconcile-unrealized-casts |
  mlir-runner -e main -entry-point-result=i32 -O0 \
    -shared-libs="$LLVM_BUILD/lib/libmlir_async_runtime.so"
```

The reference run returns 42. The reference-counting passes manage
the runtime objects that can outlive the point of submission.
They do not automatically extend the lifetime of every user buffer
captured by a task. When passing a memref, the owner must keep its
storage valid until the last relevant use completes.

## Predict the available parallelism

These tasks form a chain. The addition cannot start until the
multiplication finishes, even on a machine with many workers.
A real price service might fetch delivery cost independently of
the subtotal. Those two requests could start together, with a
third task consuming both. Waiting on the first request before
submitting the second would serialize work that could overlap.

Draw an arrow for each data dependency and each required effect
ordering. Look for independent branches before estimating a speedup.
An async annotation gives a scheduler permission to overlap ready
work. It cannot manufacture independence or guarantee a particular
thread count.

## Core concepts

### Tokens

`!async.token` represents completion.

It does not carry a payload value. It says only: the asynchronous operation that
created this token is complete. Other async work can depend on the token, and
`async.await` can wait for it.

This task publishes a value through memory. The caller needs to
know when it can reuse or free that buffer.

```mlir
func.func @publish(%dst: memref<1xi32>, %v: i32) {
  %token = async.execute {
    %i = arith.constant 0 : index
    memref.store %v, %dst[%i] : memref<1xi32>
    async.yield
  }
  async.await %token : !async.token
  return
}
```

The store has no SSA result. Waiting for `%token` orders the
return after the store. Without the wait, the caller could read
the previous value or end the buffer's lifetime too early. This
example assumes that no other task is writing the same location.

### Async Values

`!async.value<T>` represents a value that will become available later.

Awaiting an async value unwraps the payload:

```mlir
func.func @twice(%in: f32) -> f32 {
  %token, %future = async.execute -> !async.value<f32> {
    %y = arith.addf %in, %in : f32
    async.yield %y : f32
  }
  %x = async.await %future : !async.value<f32>
  return %x : f32
}
```

For input `1.5` the yielded value is `3.0`. The caller gets a
handle named `%future` before it necessarily has that number.
`async.await` returns `%x` of type `f32`. Waiting for the token
alone would tell you the addition finished, but would not produce
the value needed by `return`. Here the payload wait suffices.

### Execute Regions

`async.execute` is the main high-level operation.

It has three pieces:

- Dependency tokens in square brackets.
- Async body operands that are unwrapped before entering the region.
- A region that ends with `async.yield`.

The operation returns a completion token plus one `!async.value<T>` for each
value yielded by the body.

The body can execute concurrently with later IR, but concurrency is not
guaranteed. The only portable way to express ordering is through tokens and
async values.

### Body Operands

An `async.execute` body may receive `!async.value<T>` operands. Inside the body,
those operands become plain `T` values.

This means the body cannot start until those async values are ready.

```mlir
%token, %result = async.execute(%input as %x: !async.value<f32>)
    -> !async.value<f32> {
  %two = arith.constant 2.000000e+00 : f32
  %y = arith.mulf %x, %two : f32
  async.yield %y : f32
}
```

Here `%input` is a future outside the body, but `%x` is a normal `f32` inside
the body.

### Awaiting

`async.await` has two forms:

- Await a token: it blocks until completion and returns no value.
- Await an async value: it blocks until the value is ready and returns the
  payload.

Awaiting is a synchronization point. It tells the compiler that the following
IR may depend on the completed work.

### Groups

`!async.group` represents a fixed-size group of async tokens or async values.

The flow is:

1. Create a group with `async.create_group`.
2. Add tokens or values with `async.add_to_group`.
3. Wait for the whole group with `async.await_all`.

The group size is chosen at creation time. `async.await_all` waits until the
group has received that many elements and those elements are ready.

### Async Functions

`async.func` is an async callable operation. It is paired with:

- `async.call` for direct calls to async functions.
- `async.return` for returning from async functions.

An async function cannot return `void`. It must return an async token, one or
more async values, or both. The token represents completion of side effects, and
the async values represent delayed payload results.

In custom assembly, `async.return` is printed as `return` inside an
`async.func`, because `async.func` uses `async` as its default dialect.

### Runtime and Coroutine Forms

The dialect also contains lower-level operations:

- `async.runtime.*` operations model the Async Runtime API.
- `async.coro.*` operations model LLVM coroutine concepts in a typed MLIR form.

Beginners should read these as compiler-generated lowering IR. You usually
author `async.execute`, `async.await`, groups, and async functions. Passes then
introduce runtime and coroutine operations before final lowering to LLVM.

## Types

| Type | Meaning |
| --- | --- |
| `!async.token` | Completion token for asynchronous work. |
| `!async.value<T>` | Future-like value that will eventually contain a `T`. |
| `!async.group` | Fixed-size group of async tokens or values. |
| `!async.coro.id` | Typed representation of a switched-resume coroutine id. |
| `!async.coro.handle` | Handle to a coroutine frame. |
| `!async.coro.state` | Saved coroutine state passed to suspension. |

The first three types are the ones users normally see in high-level async IR.
The coroutine types appear during lowering.

## Operations

::: {.op-index dialect="async"}
:::

The dialect has 29 operations.

### High-Level Async Operations

| Operation | Purpose |
| --- | --- |
| `async.execute` | Defines an asynchronous task region. |
| `async.yield` | Terminates an `async.execute` body and yields payload results. |
| `async.await` | Waits for a token or unwraps an async value. |
| `async.create_group` | Creates a fixed-size async group. |
| `async.add_to_group` | Adds a token or value to a group and returns its rank. |
| `async.await_all` | Waits for all elements in a group. |
| `async.func` | Defines an async function. |
| `async.call` | Calls an async function by symbol. |
| `async.return` | Terminates an async function. |

### Coroutine Lowering Operations

| Operation | Purpose |
| --- | --- |
| `async.coro.id` | Creates a switched-resume coroutine identifier. |
| `async.coro.begin` | Allocates a coroutine frame and returns a handle. |
| `async.coro.save` | Saves coroutine state before suspension. |
| `async.coro.suspend` | Suspends a coroutine with suspend, resume, and cleanup successors. |
| `async.coro.end` | Marks the end of a coroutine in the suspend block. |
| `async.coro.free` | Frees a coroutine frame. |

### Runtime Operations

| Operation | Purpose |
| --- | --- |
| `async.runtime.create` | Creates a runtime token or async value in the non-ready state. |
| `async.runtime.create_group` | Creates a runtime group. |
| `async.runtime.set_available` | Marks a token or value as available. |
| `async.runtime.set_error` | Marks a token or value as failed. |
| `async.runtime.is_error` | Tests whether a token, value, or group is in the error state. |
| `async.runtime.await` | Blocks the caller thread until a token, value, or group is ready or failed. |
| `async.runtime.await_and_resume` | Waits for an async object and resumes a coroutine on the runtime. |
| `async.runtime.resume` | Resumes a coroutine on a runtime-managed thread. |
| `async.runtime.store` | Stores a payload value into an async runtime value. |
| `async.runtime.load` | Loads a payload value from an async runtime value. |
| `async.runtime.add_to_group` | Adds a runtime token or value to a runtime group. |
| `async.runtime.add_ref` | Increments the runtime reference count of a token, value, or group. |
| `async.runtime.drop_ref` | Decrements the runtime reference count of a token, value, or group. |
| `async.runtime.num_worker_threads` | Reads the runtime worker-thread count. |

### `async.execute`

`async.execute` is the operation most beginners should learn first.

Example:

```mlir
func.func @run(%input: !async.value<f32>, %dep: !async.token) -> f32 {
  %token, %result = async.execute [%dep](%input as %x: !async.value<f32>)
      -> !async.value<f32> {
    %two = arith.constant 2.000000e+00 : f32
    %y = arith.mulf %x, %two : f32
    async.yield %y : f32
  }
  async.await %token : !async.token
  %value = async.await %result : !async.value<f32>
  return %value : f32
}
```

Read this as:

- `%dep` must be ready before the task starts.
- `%input` must be ready before the body receives `%x`.
- `%token` becomes available when the body finishes.
- `%result` becomes available when the yielded `f32` is ready.

### `async.await`

`async.await` is a synchronization operation.

For tokens:

```mlir
async.await %token : !async.token
```

For async values:

```mlir
%x = async.await %value : !async.value<i32>
```

The second form unwraps the `i32`.

### Group Operations

Groups are useful when the number of async items is known and the program wants
one wait operation for all of them.

```mlir
func.func @wait_for_many(%a: !async.token, %b: !async.value<i32>) {
  %c2 = arith.constant 2 : index
  %group = async.create_group %c2 : !async.group
  %rank0 = async.add_to_group %a, %group : !async.token
  %rank1 = async.add_to_group %b, %group : !async.value<i32>
  async.await_all %group
  return
}
```

The ranks are stable positions in the group. They are often ignored if the
program only needs to wait for completion.

### Async Function Operations

`async.func` gives the dialect a function-like async abstraction.

```mlir
async.func @produce() -> !async.value<i32> {
  %c42 = arith.constant 42 : i32
  async.return %c42 : i32
}

func.func @caller() -> i32 {
  %v = async.call @produce() : () -> !async.value<i32>
  %x = async.await %v : !async.value<i32>
  return %x : i32
}
```

This chapter writes `async.return` explicitly to make the dialect clear. MLIR's
printer may display it as `return` inside the body of `async.func`.

## Transformations

The Async dialect has a small transformation surface, but the passes are
central to how the dialect becomes executable.

| Pass | What it does |
| --- | --- |
| `async-parallel-for` | Converts `scf.parallel` operations to multiple async compute tasks over non-overlapping iteration ranges. |
| `async-to-async-runtime` | Lowers high-level async operations such as `async.execute` to explicit `async.runtime.*` and `async.coro.*` operations. |
| `async-func-to-async-runtime` | Lowers `async.func` operations to explicit runtime and coroutine operations. |
| `async-runtime-ref-counting` | Inserts automatic reference counting for async runtime values after high-level lowering. |
| `async-runtime-ref-counting-opt` | Removes redundant async runtime reference-counting operations. |
| `async-runtime-policy-based-ref-counting` | Inserts lower-overhead reference counting using a stricter usage policy. |

### `async-parallel-for`

`async-parallel-for` is a bridge from structured CPU parallelism to task-style
async IR.

It splits an `scf.parallel` operation into independent iteration ranges and
uses async compute tasks to execute those ranges. Its important options are:

| Option | Meaning |
| --- | --- |
| `async-dispatch` | If true, dispatches work using recursive async work splitting. If false, launches tasks using a simple loop in the caller thread. |
| `num-workers` | Number of workers to assume. `-1` queries the runtime. |
| `min-task-size` | Minimum task size for sharding the parallel operation. |

This pass is useful when a pipeline has already expressed parallel loop work in
`scf.parallel` and wants to lower it toward a CPU task runtime.

### Runtime Lowering

`async-to-async-runtime` lowers high-level operations to a form that looks more
like a runtime implementation.

For example, an `async.execute` task is lowered toward:

- Creating runtime async tokens or values.
- Creating coroutine state.
- Storing yielded values into async runtime storage.
- Marking tokens or values available.
- Suspending and resuming through runtime calls.

This is the stage where the convenient source-level task form becomes explicit
machinery.

### Reference Counting

Async runtime values are reference counted.

The dialect has explicit `async.runtime.add_ref` and
`async.runtime.drop_ref` operations because tokens, values, and groups can
outlive the operation that created them. The automatic reference counting pass
uses liveness information to insert these operations.

The policy-based reference counting pass is cheaper but assumes:

- An async token is awaited or added to a group only once.
- An async value or group is awaited only once.

If those assumptions are violated, policy-based reference counting can produce
incorrect lifetime behavior. Use the automatic pass unless the pipeline can
prove the policy holds.

## Conversions and lowering

The main conversion is:

| Pass | Target |
| --- | --- |
| `convert-async-to-llvm` | Converts Async dialect operations to LLVM dialect operations and Async Runtime API calls. |

The lowering path is best understood in layers:

```text
High-level async IR
  async.execute
  async.await
  async.func / async.call / async.return
  async.group operations

Runtime/coroutine async IR
  async.runtime.create
  async.runtime.await
  async.runtime.store
  async.runtime.load
  async.coro.begin
  async.coro.suspend

LLVM dialect and runtime calls
  LLVM coroutine intrinsics
  calls to the MLIR Async Runtime API
```

The Async-to-LLVM conversion uses the Async Runtime API declared by the MLIR
execution engine. Runtime-level tokens, values, and groups lower to opaque
runtime objects. Coroutine operations lower to LLVM coroutine intrinsics.

This matters because the final executable behavior depends on the runtime
linked with the program. The `async` dialect itself describes the dependency
structure and the lowering interface; the runtime decides how worker threads,
queues, and resumption actually run.

## More examples

### One Async Task

```mlir
func.func @run(%input: !async.value<f32>, %dep: !async.token) -> f32 {
  %token, %result = async.execute [%dep](%input as %x: !async.value<f32>)
      -> !async.value<f32> {
    %two = arith.constant 2.000000e+00 : f32
    %y = arith.mulf %x, %two : f32
    async.yield %y : f32
  }
  async.await %token : !async.token
  %value = async.await %result : !async.value<f32>
  return %value : f32
}
```

### Waiting for a Group

```mlir
func.func @wait_for_many(%a: !async.token, %b: !async.value<i32>) {
  %c2 = arith.constant 2 : index
  %group = async.create_group %c2 : !async.group
  %rank0 = async.add_to_group %a, %group : !async.token
  %rank1 = async.add_to_group %b, %group : !async.value<i32>
  async.await_all %group
  return
}
```

### Async Function and Call

```mlir
async.func @produce() -> !async.value<i32> {
  %c42 = arith.constant 42 : i32
  async.return %c42 : i32
}

func.func @caller() -> i32 {
  %v = async.call @produce() : () -> !async.value<i32>
  %x = async.await %v : !async.value<i32>
  return %x : i32
}
```

## A lifetime test for a task group

Suppose four tasks write four nonoverlapping rows of a shared
output. A caller that waits only on the fourth task has no evidence
that the first three have finished. Submission order is not
completion order. Add all four completion tokens to a group with
the matching expected size and wait for the group before consuming
or freeing the whole output.

The group establishes completion, not nonoverlap. If two tasks
write the same row, waiting for both after the writes does not
resolve the race. Review the [memory effects](terminology/memory-effects.md)
as well as the dependency graph.

## Common mistakes

### Async Does Not Imply Parallel Execution

The `async.execute` operation can be lowered sequentially. If correctness
requires one task to observe another task's effects, use explicit tokens or
async values.

### Shared State Still Needs Explicit Ordering

Do not rely on shared mutable state to create hidden dependencies between async
regions. If a later operation depends on an earlier async region, carry a token
or value and await it.

### `async.await` Can Block

High-level `async.await` is convenient, but lowering must decide whether it
blocks a thread or suspends a coroutine. The dialect has an
`async.allowed_to_block` function attribute for functions where blocking
runtime awaits are allowed. Without that permission, asyncification may convert
a function to a coroutine.

### Separate runtime IR from task construction

`async.runtime.*` and `async.coro.*` operations are important for lowering, but
they are not the usual authoring surface. Start with `async.execute`, `async.await` and groups when the
dependency graph is the important part of the program.

### Groups Have Fixed Size

The size passed to `async.create_group` matters. `async.await_all` first waits
for the expected number of elements to be added, then waits for those elements
to become ready.

### Lifetime is Explicit After Runtime Lowering

At the runtime level, async tokens, values, and groups are reference counted.
Dropping or retaining references incorrectly can cause leaks or invalid runtime
behavior. That is why the reference counting passes are part of the normal
lowering story.

## Source references

Use these source files when you want to inspect or update the dialect:

| Area | File |
| --- | --- |
| Dialect definition | [`mlir/include/mlir/Dialect/Async/IR/AsyncDialect.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Async/IR/AsyncDialect.td) |
| Types | [`mlir/include/mlir/Dialect/Async/IR/AsyncTypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Async/IR/AsyncTypes.td) |
| Operations | [`mlir/include/mlir/Dialect/Async/IR/AsyncOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Async/IR/AsyncOps.td) |
| Async passes | [`mlir/include/mlir/Dialect/Async/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Async/Passes.td) |
| Async transformations | [`mlir/lib/Dialect/Async/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Async/Transforms) |
| Async-to-LLVM conversion | [`mlir/lib/Conversion/AsyncToLLVM/AsyncToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/AsyncToLLVM/AsyncToLLVM.cpp) |
| Dialect tests | [`mlir/test/Dialect/Async/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Async) |
| Conversion tests | [`mlir/test/Conversion/AsyncToLLVM/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/AsyncToLLVM) |
