# IREE `iree_hexagon` Dialect

Two independent dispatches are ready to run on a digital signal processor
(DSP). Neither reads anything the other writes. Is it safe to run both
at once? Data dependencies answer only part of that question. Both might
need the same matrix unit, or together they might require more local memory
than is available.

The experimental Hexagon backend carries this second kind of information
on each exported entry point. This is a small dialect: **one attribute,
no operations**. The computation lives in the executable body. The
attribute describes what a call to that body will require. It lets the
runtime reason about resources without having to analyze the code again
after compilation.

## Read a resource declaration

Here is a fragment of the attribute dictionary on a
[`hal.executable.export`](iree-hal.md), not a standalone operation.

```mlir
iree_hexagon.dispatch_resources =
  #iree_hexagon.dispatch_resources<hvx = true, hmx = false,
                                    threads = 2, vtcm_bytes = 65536>
```

The left-hand side is the key the serializer looks up. The right-hand
side is a typed MLIR attribute with four fields in a fixed order.

| Field | What the example says | What it does not say |
|:---|:---|:---|
| `hvx` | This dispatch uses Hexagon vector units. | How many vector instructions execute. |
| `hmx` | It does not require the matrix unit. | Whether the source program had a matrix multiplication. |
| `threads` | At most two tasks are in flight together in the relevant asynchronous pool. | The number of iterations, workgroups, or vector elements. |
| `vtcm_bytes` | Peak use of vector tightly coupled memory (VTCM) is bounded by 64 KiB. | The sum of all bytes read over the life of the program. |

To see why **peak** matters, imagine two 32 KiB scratch allocations. If
both are live at once, their combined footprint is 64 KiB. If the first
is released before the second is needed, the two can reuse 32 KiB.
Counting allocation sites alone cannot distinguish these programs.

An example resource calculation: suppose a machine has 96 KiB available
for these dispatches. Two simultaneous 64 KiB requirements exceed that
budget by 32 KiB. One 64 KiB and one 32 KiB requirement fit the memory
budget exactly. That only removes one obstacle. It does not establish
that the pool has enough threads, that the hardware units are available
or that the dispatches are independent.

## Unknown is different from zero

The verifier rejects `threads = 0` and negative `vtcm_bytes`. A dispatch
that submits no parallel work uses a thread count of **one**. A dispatch
known to use no VTCM can record **zero** bytes. If a bound cannot be
established, the attribute definition reserves the largest signed 64-bit
integer for an unbounded requirement. In particular, unknown VTCM usage
must not be budgeted as zero.

There is a second case: an export can have **no resource attribute at
all**. In that case the validity bit is clear. The DSP must assume the
dispatch may need HVX, HMX and all VTCM. The remaining numeric fields
can contain zero without constituting a promise that the resource is
unused. A pass that drops the attribute may therefore cost concurrency.
Inventing smaller bounds to recover performance would break the contract.

## Follow the conversion into the executable

The attribute is meant to describe the code near the end of lowering,
when the implementation of each dispatch has been chosen. It is not an
instruction to turn on vectorization. During serialization the Hexagon
backend reads the export and builds a per-dispatch record. There is no
separate `iree_hexagon` arithmetic lowering pass.

The record order is **flags, VTCM bytes, threads, read-only bindings**.
The low three flag bits mean valid resources (1), uses HVX (2) and uses
HMX (4). Our example sets the first two, giving `1 + 2 = 3`. If bindings
0 and 2 are read-only and binding 1 is writable, the last field is
`1 + 4 = 5`. The record would read `[3, 65536, 2, 5]`. The two bit masks
have different sources: resource information comes from the attribute;
the read-only mask comes from the pipeline layout. Only the first 64
bindings are represented in that mask, with later bindings treated
conservatively as written.

## Inspect the resource record

These experiments run on the host, without a DSP or the Qualcomm SDK.
The IREE distribution used in the earlier chapters did not include the
experimental backend. For this chapter I used a separate build with
`-DIREE_TARGET_BACKEND_HEXAGON=ON` and put that build's `iree-compile`,
`iree-opt` and `iree-lld` on `PATH`. Use the
[matching IREE source tree](terminology/source-map.md#revisions-used-in-this-manual)
as your working directory.

```bash
iree-compile --iree-hal-list-target-backends
iree-opt --help | grep -- '--iree-hexagon-v='
```

Look for `hexagon` among the backends and a target version option in
the optimizer. If only one is present, check that the two tools come
from the same build. The registration test for a future configuration
pipeline is [excluded at this revision](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/experimental/compiler/plugins/target/Hexagon/test/lit.cfg.py#L19).

Start with a fixture containing **two** exports. Save the intermediate
LLVM IR before the compiler packages the executable. Setting the linker
explicitly also works on a machine with no `hexagon-clang`.

```bash
export IREE_HEXAGON_LINKER_PATH=iree-lld
out=$(mktemp -d)
testdir=experimental/compiler/plugins/target/Hexagon/test/target
iree-opt --iree-hal-serialize-all-executables="dump-intermediates-path=$out" \
  "$testdir/dispatch_attrs_binding_masks.mlir" -o /dev/null
grep '_attrs =' "$out"/*.opt.ll
```

Strip off the LLVM type names and the records read `[1, 0, 1, 5]` and
`[0, 0, 1, 1]`. The first has an explicit declaration with neither
special unit and no VTCM. The second lacks a declaration, even though
its byte count also reads zero. Its read-only binding 64 cannot set a
bit in a 64-bit mask, so only binding 0 contributes.

Now change the first declaration to the one at the start of this chapter.
Leave the layout and the second export alone. Use the same shell so that
`testdir` and the linker setting are still available.

```bash
out=$(mktemp -d)
sed 's/hvx = false/hvx = true/; s/threads = 1/threads = 2/; s/vtcm_bytes = 0/vtcm_bytes = 65536/' \
  "$testdir/dispatch_attrs_binding_masks.mlir" |
  iree-opt --iree-hal-serialize-all-executables="dump-intermediates-path=$out" -o /dev/null
grep '_attrs =' "$out"/*.opt.ll
```

The first record now reads `[3, 65536, 2, 5]`. Its final 5 survives
because no binding changed. The second record is still `[0, 0, 1, 1]`.
This isolates the effect of the attribute from the effect of the layout.
For a negative test, substitute `threads = 0` instead of `threads = 2`.
The verifier reports `threads must be at least 1, got 0` before there
is a record to inspect.

## Does the backend compile a tensor program?

An object file from the last experiment is not enough evidence.
The input already contained LLVM dialect functions. Start further
up the pipeline with [an addition of two length-128 tensors](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/experimental/compiler/plugins/target/Hexagon/test/target/target_selection.mlir#L18).

```bash
iree-compile --iree-opt-const-eval=false --iree-hal-target-device=hexagon \
  --compile-to=executable-sources "$testdir/target_selection.mlir"
```

Find the `hal.executable.variant` with format `embedded-elf-hexagon`
and the export for the addition. This proves **target selection**:
the compiler has decided where to run the dispatch. Remove
`--compile-to=executable-sources` and add `-o /dev/null`. On this
revision the compiler reports `Hexagon executable lowering is not
implemented`. Choosing a target and generating its instructions are
separate steps.

Go to the other side of that gap. In [the serialization input](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/experimental/compiler/plugins/target/Hexagon/test/target/serialization.mlir)
a handwritten `llvm.func @write_42` already reads the binding table
and stores 42 through the first pointer. Start at `executable-targets`
to give the compiler that implementation directly.

```bash
out=$(mktemp -d)
iree-compile --compile-from=executable-targets "$testdir/serialization.mlir" \
  --iree-hal-dump-executable-binaries-to="$out" -o "$out/write42.vmfb"
readelf -h "$out/handwritten_kernels_hexagon.so"
readelf --dyn-syms --wide "$out/handwritten_kernels_hexagon.so"
```

On the host, GNU `readelf` reported an ELF32 shared object for
`QUALCOMM DSP6 Processor` with flags `0x79`. Its dynamic symbol table
included both `write_42` and `hexagon_executable_library_query`.
That is evidence of code generation, linking and an exported query
function. It does not show that a physical DSP ran the dispatch or
that the runtime returned 42. The distinction matters when reporting
which parts of a new backend work.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonDialect.td)
- [Fields, attachment key and unbounded values](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonAttrs.td)
- [Verifier for resource declarations](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonAttrs.cpp)
- [Building the resource flags and binding mask](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/experimental/compiler/plugins/target/Hexagon/Target/HexagonExecutableSerialization.cpp#L252)
- [The corresponding DSP runtime record](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/experimental/runtime/src/iree/hal/drivers/hexagon/dsp/rt/executable_library.h#L178)
- [Two exports with different metadata](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/experimental/compiler/plugins/target/Hexagon/test/target/dispatch_attrs_binding_masks.mlir)
- [Building the backend and choosing a linker](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/experimental/compiler/plugins/target/Hexagon/README.md)
