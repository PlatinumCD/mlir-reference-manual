# CIRCT `rtg` Dialect

A processor test fails once in several hundred runs. The failing
input came from a generator that made a different choice on every
run. Repeating “generate another random test” is not much help to
the engineer who needs to single-step the failing instructions.

Random Test Generation (`rtg`) represents **the program that builds
the test**. The choices, target resources and reusable sequences
are visible in IR. Elaboration makes those choices concrete. The
remaining instructions describe a second program, the one intended
to run on the processor. Keep the two execution times separate.

## One template, three possible results

[choices.mlir](../examples/circt/choices.mlir) uses a target that
supplies a starting value of 40. Its test chooses an increment
from the set {1, 2, 4}. The instruction vocabulary comes from
[RTGTest](circt-rtgtest.md), CIRCT's example target.

```mlir
rtg.target @tiny : !rtg.dict<base: index> {
  %v = index.constant 40
  rtg.yield %v : index
}

rtg.test @add(base = %base: index) {
  %one = index.constant 1
  %two = index.constant 2
  %four = index.constant 4
  %choices = rtg.set_create %one, %two, %four : index
  %pick = rtg.set_select_random %choices : !rtg.set<index>
  %init = rtg.isa.int_to_immediate %base : i12
  %delta = rtg.isa.int_to_immediate %pick : i12
  %zero = rtg.constant #rtgtest.zero
  %out = rtg.constant #rtgtest.a0
  rtgtest.addi %out, %zero, %init
  rtgtest.addi %out, %out, %delta
}
```

The dictionary key `base` and its type `index` connect `@tiny` to the
test template. The template does not need to know where the target
got the number. The set contains generator values, not three data
words that will be loaded from processor memory. Only the chosen
value and the base are converted into 12-bit immediates.

```bash
circt-opt examples/circt/choices.mlir --rtg-elaborate=seed=1
```

Look for `@add_tiny`. The set and selection have disappeared from
the test. You can now read two concrete `rtgtest.addi` instructions:
write 40 into register `a0` using the zero register, then add 2 to
`a0`. It is tempting to say “the pass computed 42.” It didn't.
It computed **which program to run**. The processor or emulator
does the addition.

## Separate reproducibility from coverage

Repeat with several seeds. These are the observations for this
source revision and template:

| Seed | Chosen immediate | Expected final `a0` |
|--:|--:|--:|
| 0 | 1 | 41 |
| 1 | 2 | 42 |
| 2 | 1 | 41 |
| 3 | 4 | 44 |

Four seeds did not produce four different tests. Nor would three
seeds guarantee all three choices. If all three cases are mandatory,
run three **directed** tests or measure which values have actually
been covered. For a debugging report, retain the seed, input,
compiler revision and generated assembly. Even the same seed can
lead to different choices after changes to a template or generator.

```bash
circt-opt examples/circt/choices.mlir --rtg-randomization-pipeline='seed=1' \
  --rtg-emission-pipeline='split-output=false path=./trial.s' -o /dev/null
```

Read `trial.s`. The assembly file is a side effect of the emission
pipeline, separate from the final MLIR output. It should contain
`addi a0, zero, 40` and `addi a0, a0, 2`. No runtime random-number
generator is required. The next chapter runs this file and shows
how to observe the result.

## Type Inventory

The generator uses several different kinds of values:

- `!rtg.sequence<...>` is a handle to a sequence or sequence family. If it has remaining element types, those are arguments that still need substitution.
- `!rtg.randomized_sequence` is a handle to a sequence whose random constructs have already been resolved.
- `!rtg.set<T>` is an unordered set of values of type `T`.
- `!rtg.bag<T>` is a multiset of values of type `T`; duplicates bias random selection.
- `!rtg.dict<name: type, ...>` is a statically shaped dictionary used for target capabilities and test arguments.
- `!rtg.array<T>` is a dynamically sized array.
- `!rtg.map<K -> V>` is a map from keys to values.
- `!rtg.tuple<...>` is a tuple that may have zero or more fields.
- `!rtg.string` is a string value.
- `!rtg.isa.label` is an assembly label reference.
- A fixed-width immediate uses a signless integer such as `i12`.
- `!rtg.struct` and `!rtg.variant` describe named records and tagged alternatives. `!rtg.env` hides the concrete type of a closure environment.
- `!rtg.mut` represents a mutable generator cell; `!rtg.continuation` represents the suspended computation in an effect handler.
- `!rtg.isa.memory<N>` is a handle to an allocated memory region with address width `N`.
- `!rtg.isa.memory_block<N>` is a handle to a memory block from which memories can be allocated.

The dialect also uses type interfaces for target-specific context resources, registers, validation values, and ISA assembly printing.

## Attribute Inventory

The main RTG attributes are:

- `#rtg.default` refers to the default context resource of a type.
- `#rtg.any_context` refers to any single context of the requested type.
- `#rtg.set<...>` stores an unordered constant set.
- `#rtg.map<...>` stores a constant map.
- `#rtg.tuple<...>` stores a tuple constant.
- `#rtg.env`, `#rtg.struct` and `#rtg.variant` encode constant environments, records and variants.
- `#rtg.virtual_register_config[...]` stores the allowed concrete registers for a virtual register.
- `#rtg.isa.label<...>` stores a label name.

The dialect also defines enum attributes used in operation syntax, including label visibility values `local`, `global`, and `external`, and segment kinds `data` and `text`.

## Operation reference

::: {.op-index dialect="rtg"}
:::

### Test and Target Structure

`rtg.test` is the root of a randomized or directed test. It has a symbol name, a template name, a target dictionary type, and an optional target symbol.

`rtg.target` defines a test target and yields target capabilities as a dictionary. Capabilities can include resources such as memory blocks, contexts, or implementation-specific values.

`rtg.yield` terminates RTG regions such as `rtg.target` and `rtg.random_scope`.

`rtg.test.success` exits a test and reports success.

`rtg.test.failure` exits a test and reports failure with an error message.

`rtg.validate` validates the value in a payload resource. It can be resolved by a multi-run flow in which one run emits validation labels and another embeds externally collected values.

### Sequence Operations

`rtg.sequence` defines a reusable sequence or sequence family.

`rtg.get_sequence` creates an SSA sequence value from a sequence symbol.

`rtg.substitute_sequence` substitutes leading arguments of a sequence family and returns either a fully substituted sequence or a smaller sequence family.

`rtg.randomize_sequence` resolves random constructs in a fully substituted sequence and returns `!rtg.randomized_sequence`.

`rtg.embed_sequence` embeds a randomized sequence into a surrounding sequence or test.

`rtg.interleave_sequences` interleaves randomized sequences round-robin, optionally by batch size.

`rtg.on_context` places a sequence on a context, inserting context-switch instructions around it.

`rtg.context_switch` appears inside `rtg.target` and defines how to switch from one context resource to another using a sequence.

### Random and Constraint Operations

`rtg.random_scope` introduces an isolated randomization scope, optionally with a fixed seed.

`rtg.random_number_in_range` returns a uniformly random index in an inclusive range.

`rtg.constraint` enforces a boolean constraint. It should be used sparingly because backward constraints are more expensive than direct construction.

`rtg.constant` creates an SSA value from a typed attribute.

### Set and Bag Operations

`rtg.set_create` constructs a set from values.

`rtg.set_select_random` selects one element uniformly at random from a set.

`rtg.set_difference` subtracts one set from another.

`rtg.set_union` computes the union of one or more sets.

`rtg.set_size` returns the number of elements in a set.

`rtg.set_cartesian_product` computes the cartesian product of one or more sets and returns a set of tuples.

`rtg.set_convert_to_bag` converts a set to a bag with one copy of each element.

`rtg.bag_create` constructs a bag from elements and multiplicities.

`rtg.bag_select_random` selects a random element from a bag, where duplicates bias probability.

`rtg.bag_difference` subtracts multiplicities from a bag and can remove all matching elements with `inf`.

`rtg.bag_union` computes the union of bags.

`rtg.bag_unique_size` returns the number of unique elements in a bag.

`rtg.bag_convert_to_set` drops duplicates and returns a set.

### Array and Tuple Operations

`rtg.array_create` creates a dynamic array from values.

`rtg.array_extract` returns the element at an index.

`rtg.array_inject` returns a new array with one element replaced.

`rtg.array_size` returns the array size.

`rtg.array_append` returns a new array with one element appended.

`rtg.tuple_create` creates a tuple.

`rtg.tuple_extract` extracts one tuple element by index.

### String and Label Operations

`rtg.string_concat` concatenates strings.

`rtg.int_format` formats an index value as a string.

`rtg.immediate_format` formats an immediate as a string.

`rtg.register_format` formats a register as its assembly name.

`rtg.label_unique_decl` declares a unique label using a prefix.

`rtg.string_to_label` converts a string to a non-uniqued label.

`rtg.label` places a label in the instruction stream with local, global, or external visibility.

`rtg.comment` emits a comment in the instruction stream.

### Generator state, alternatives and handlers

Use `rtg.struct.decl`, `rtg.struct_create` and `rtg.struct_extract` to
keep related choices together. A `rtg.variant.decl` instead describes
alternatives: construct one with `rtg.variant_create` and handle its
case with `rtg.match`. `rtg.env_box` and `rtg.env_unbox` carry an
opaque environment whose underlying type must agree at both ends.

`rtg.mut_create`, `rtg.mut_read` and `rtg.mut_write` let the generator
keep state, such as the next unused slot. These are not stores in
the emitted processor program. `rtg.effect` declares a request and
`rtg.perform` makes it. `rtg.with_handlers` supplies a policy, such
as how to choose a legal register, and `rtg.resume` passes the result
back to the suspended computation. A different policy can serve the
same template.

`rtg.string_to_ascii_array` exposes string bytes as generator data.
It does not by itself reserve storage in the emitted assembly.

### ISA Helper Operations

`rtg.isa.int_to_immediate` converts an index to a fixed-width immediate.

`rtg.isa.concat_immediate` concatenates immediate values.

`rtg.isa.slice_immediate` extracts a bit slice from an immediate.

`rtg.virtual_reg` creates a virtual register constrained by `#rtg.virtual_register_config`.

`rtg.isa.register_to_index` converts a register to its class index.

`rtg.isa.index_to_register` converts an index to a register of a target-specific register type.

`rtg.isa.memory_block_declare` declares a target memory block inside `rtg.target`.

`rtg.isa.memory_alloc` allocates a memory region from a memory block.

`rtg.isa.memory_base_address` returns a memory's base address as an immediate.

`rtg.isa.memory_size` returns the size of a memory in bytes.

`rtg.isa.space` reserves a number of bytes in emitted assembly.

`rtg.isa.string_data` reserves a zero-terminated string.

`rtg.isa.segment` defines a `data` or `text` segment.

## Transformations and conversions

The `rtg-randomization-pipeline` and `rtg-emission-pipeline` group the following passes into generation and output stages.

`rtg-elaborate` interprets most randomization operations. After it runs, tests should no longer contain random constructs. It accepts a seed and can delete tests that do not match any target.

`rtg-inline-sequences` inlines sequences into tests and removes `rtg.sequence` operations. It also materializes `rtg.interleave_sequences`.

`rtg-linear-scan-register-allocation` assigns virtual registers created by `rtg.virtual_reg`, using a simple linear-scan allocator after elaboration.

`rtg-lower-unique-labels` converts `rtg.label_unique_decl` into concrete label declarations by choosing unique strings.

`rtg-unique-validate` assigns unique IDs to `rtg.validate` operations without one.

`rtg-memory-allocation` lowers memory allocation operations to immediates or labels by computing offsets within memory blocks.

`rtg-embed-validation-values` replaces `rtg.validate` operations with externally supplied values, typically collected from a simulator run.

`rtg-lower-validate-to-labels` lowers validation operations to special intrinsic labels that a target simulator can use to print values.

`rtg-print-test-names` writes the generated test names and original template names to a CSV-style output.

`rtg-insert-test-to-file-mapping` inserts `emit` dialect operations to group tests into output files.

`rtg-simple-test-inliner` inlines test contents into `emit.file` operations. It is described as a simple helper rather than a production-quality inliner.

`rtg-emit-isa-assembly` emits instruction streams in an assembler-readable format from `emit.file` operations. It can emit binary representations for unsupported instruction names.

`rtg-materialize-constraints` materializes implicit constraints.

## Avoid bias by accident

Suppose you want twice as many increments of 1 as of 4. Listing 1
twice in `rtg.set_create` does not express that distribution: a set
does not preserve duplicate elements. Use a bag with the intended
multiplicities. If a pair of registers must be distinct, consider
selecting the second from the set difference after the first choice,
instead of drawing twice and hoping an equality constraint is rare.

A generator can be correct and still make a poor test. Here the
initial value is positive and small. Nothing checks sign extension,
overflow or hazards involving a delayed result. Write down which
behaviors need directed boundary cases and which interactions are
worth exploring randomly. `rtg.validate` and a reference execution
can help check generated results; successful emission by itself
only says you obtained an instruction stream.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/RTG/IR/RTG.td)
- [Target matching, selection and random scopes](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/RTG/Transform/elaboration.mlir)
- [Register assignment and assembly output](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/RTG/Transform/emission-pipeline.mlir)
- [Effect handlers during generation](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/RTG/Transform/elaboration-effects.mlir)
- [Mutable generator state](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/RTG/Transform/elaboration-mutable.mlir)
- [Generator types and resources](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/RTG/IR/RTGTypes.td)
