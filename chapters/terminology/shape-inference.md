# Shape Inference

Two batches of images arrive at a server. Each image has 32 features.
The batches might contain 16 and 9 rows today and completely different
counts tomorrow. The scheduler wants the combined row count before
reserving space for the output. Does it have to concatenate both
batches just to find out?

No. The output has as many rows as the two inputs together. That
relationship is useful even when neither input size is a compile-time
constant. Understanding how MLIR represents it helps explain why
shape work can eliminate a large computation.

## Three different kinds of knowledge

Consider the type `tensor<?x32xf32>`. It has rank two. The second
extent is exactly 32. The first extent is dynamic, meaning the type
alone does not tell us its value. The question mark is neither a
runtime variable we can read nor a promise that two such tensors
have equal row counts. A `tensor<*xf32>` makes a weaker promise:
even the rank is not stated.

The compiler can use a static extent directly. It can emit a query
for a dynamic extent. It can also use relationships between extents
to compute one from others. Let's find all three in
[dimensions.mlir](../../examples/dimensions.mlir).

```mlir
func.func @image_size(%image: tensor<?x32xf32>) -> (index, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %rows = tensor.dim %image, %c0 : tensor<?x32xf32>
  %cols = tensor.dim %image, %c1 : tensor<?x32xf32>
  return %rows, %cols : index, index
}
```

```bash
mlir-opt examples/dimensions.mlir --canonicalize
```

The column query becomes an index constant 32. The row query survives.
For a `0 × 32` input the answer is `(0, 32)`, a perfectly meaningful
shape even though no element can be read from it. Computing extents
and reading elements are different operations.

## A dynamic type can hide a static fact

```mlir
func.func @after_widening(%image: tensor<24x32xf32>) -> index {
  %c0 = arith.constant 0 : index
  %wide = tensor.cast %image : tensor<24x32xf32> to tensor<?x32xf32>
  %rows = tensor.dim %wide, %c0 : tensor<?x32xf32>
  return %rows : index
}
```

`tensor.cast` here forgets some type information without rearranging
the data. If we only inspected `%wide`'s type we would leave the
query in place. Following the definition shows that this particular
value has 24 rows. The same canonicalization command reduces the body
to a constant and a return.

The reverse direction deserves caution. Casting a less precise input
to a more precise type asserts that the input is compatible. It
doesn't resize an image or supply a general-purpose runtime check.
If an external input can violate a precondition, decide where it is
checked and what the program should do when the check fails.

## Compute the shape without computing the data

Here is the part of the file that answers the scheduler's question.

```mlir
func.func @combined_rows(%a: tensor<?x32xf32>, %b: tensor<?x32xf32>) -> index {
  %ab = tensor.concat dim(0) %a, %b
      : (tensor<?x32xf32>, tensor<?x32xf32>) -> tensor<?x32xf32>
  %zero = arith.constant 0 : index
  %n = tensor.dim %ab, %zero : tensor<?x32xf32>
  return %n : index
}
```

Dimension zero is the concatenation axis. The output still has 32
columns because both inputs do. We cannot put 25 in the result
type just because today's calls have 16 and 9 rows. What we *can*
establish is the equation `rows(ab) = rows(a) + rows(b)`.

The first command above leaves the concatenation in this function.
Now explicitly ask the compiler to express result dimensions in
terms of the inputs.

```bash
mlir-opt examples/dimensions.mlir \
  --resolve-ranked-shaped-type-result-dims --canonicalize
```

The resulting computation, with names restored, is:

```mlir
#sum = affine_map<()[s0, s1] -> (s0 + s1)>
func.func @combined_rows(%a: tensor<?x32xf32>, %b: tensor<?x32xf32>) -> index {
  %zero = arith.constant 0 : index
  %m = tensor.dim %a, %zero : tensor<?x32xf32>
  %n = tensor.dim %b, %zero : tensor<?x32xf32>
  %rows = affine.apply #sum()[%m, %n]
  return %rows : index
}
```

Read `affine.apply` as substituting the two extents for `s0` and `s1`
in the formula. On the sample input it computes 16 + 9. The function
needs neither a copy of the first 512 floats nor a copy of the next
288. The concatenated tensor has no remaining user, so it disappears.
If another operation actually consumed its elements, that use would
still have to be served.

## Inference, reification and verification

**Inference** derives information about the result from operands,
attributes and the rules of the operation. It might conclude that
the result has rank two, a dynamic first dimension and 32 columns.
`InferTypeOpInterface` describes inferring result types.
`InferShapedTypeOpInterface` provides finer-grained information about
shaped results. Implementations vary by operation.

**Reification** expresses a fact about the result shape as something
IR can use. In the scheduler example, knowing the equation on paper
was useful to us. Emitting the two queries and an addition made it
useful to another compiler pass. A
`ReifyRankedShapedTypeOpInterface` implementation can supply static
components and SSA values for dynamic ones.

**Verification** asks whether the stated result and known inputs
agree with the operation's requirements. Concatenating a
`tensor<16x32xf32>` and a `tensor<9x31xf32>` along the first axis
has a visible contradiction in the second axis. If both column
counts were dynamic, the absence of a visible contradiction would
not prove equality at runtime. A frontend might need a check, a
guarded fast path or a shape constraint supplied by its language.
The [shape dialect](../shape.md) gives some of these relationships
an explicit representation.

**Try another axis.** Two tensors shaped `16 × 32` and `16 × 9`
concatenated along axis one produce `16 × 41`. Adding the number of
rows would be wrong here. Write down which dimensions must agree
and which are added before attempting a shape rule. That small
exercise catches more errors than checking only the result rank.

See the [upstream inference interfaces](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Interfaces/InferTypeOpInterface.td)
and the [tensor operations](../tensor.md) for the details of
individual producers.
