# Type

A camera hands a compiler a row of pixels. Each pixel occupies one byte.
Should widening the byte `0xff` produce 255 or -1? Can two rows share
a buffer? Could a pass replace the row with four vector registers?
"One byte per pixel" is useful, but it leaves all three questions open.

A type describes what a value represents and constrains what operations
may do with it. It can describe a domain, shape, representation or form of
access. To understand what the compiler knows, separate the facts in the
type from the choices made by the operation using it.

## Width and interpretation

Start with the eight-bit question. This function returns both possible
extensions so we can compare their results on exactly the same input.

```mlir
func.func @widen(%pixel: i8) -> (i32, i32) {
  %bright = arith.extui %pixel : i8 to i32
  %delta = arith.extsi %pixel : i8 to i32
  return %bright, %delta : i32, i32
}
```

`i8` is a **signless** eight-bit integer. Zero extension fills the extra
bits with zeros. Sign extension copies the old high bit into each new
position. With `0x7f` both give 127. With `0xff`, zero extension produces
`0x000000ff` and sign extension produces `0xffffffff`. As signed
32-bit integers these are 255 and -1. A test using only dark pixels could
miss a wrong extension for years.

The [builtin integer definition](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/BuiltinTypes.td#L646)
also provides explicitly signed and unsigned types, such as `si8` and
`ui8`. Individual operations decide which forms they accept. Many
[`arith` operations](../arith.md) require signless operands and express
the interpretation in the operation or predicate. Adding the letter `u`
to every type is unlikely to repair a signedness bug in that IR.

Similarly, `index` expresses a target-dependent integer used for sizes and
positions. A loop index and a pixel may both have the printed value 127,
yet a narrowing conversion that works for a pixel can lose significant
bits in a large image offset. Look for the chosen data layout and
conversion policy before assuming a fixed index width.

## Rank, shape and elements

Read `tensor<3x?xi8>` from right to left. The element type is `i8`.
There are two dimensions, so the rank is two. The first extent is three,
and the second will be supplied at runtime. A question mark can include
zero. A rank-two image with zero columns has a perfectly definite rank.

| Type | Example value or shape | What a pass can assume |
|---|---|---|
| `i8` | A byte | Scalar integer operations are possible. |
| `tensor<i8>` | A rank-zero tensor containing a byte | Access needs zero indices, but the value still has a tensor type. |
| `tensor<0xi8>` | An empty row | Rank one and no elements. |
| `tensor<3x?xi8>` | Three rows of width 640 | Two indices are required. The width may differ on another call. |
| `tensor<*xi8>` | A row or an image | The rank itself is unavailable from the type. |
| `vector<4xi8>` | Four lanes of bytes | The vector shape is fixed. The target chooses its physical implementation. |

Two arguments of type `tensor<3x?xi8>` can arrive with widths 640 and 800.
The same spelling imposes no equality between those two question marks.
A pointwise combination needs an additional guarantee, an appropriate
broadcast rule, or a runtime check. [Shape inference](shape-inference.md)
shows how to keep such facts separate.

## The same shape with different access rules

Compare a picture as a `tensor<3x4xi32>` with a
`memref<3x4xi32>`. Updating the tensor yields a new logical value.
A consumer that still uses the old tensor must observe the old pixels.
A store through the memory reference changes the contents another alias
may read. Which one you choose determines what a later optimization has
to prove.

There is a second difference even between two *memrefs*. A display may
pad each row to eight elements even though only four are visible. This
function also skips two elements at the beginning of the storage.

```mlir
func.func @read(%p: memref<3x4xi32, strided<[8, 1], offset: 2>>) -> i32 {
  %row = arith.constant 1 : index
  %col = arith.constant 2 : index
  %v = memref.load %p[%row, %col] : memref<3x4xi32, strided<[8, 1], offset: 2>>
  return %v : i32
}
```

The two strides count **elements**. Moving down one row advances eight
elements. Moving across one column advances one. The selected address is
`2 + 1 * 8 + 2 * 1 = 12` elements past the aligned base. On a target
with four-byte `i32` storage that is 48 bytes. Rebuilding the type as
a plain contiguous `memref<3x4xi32>` would select element 6. Every
shape and element-type check in a careless pass could succeed while it
reads the wrong pixel.

Try `mlir-opt read.mlir --convert-to-llvm --canonicalize`. Look for the
initial offset, the multiplication by eight and the element type on the
address calculation. The converted pointer type alone no longer tells you
the row stride. The operations computing the address preserve that
information.

Memory space is another independent part of a memref type. A device's
workgroup memory can obey different accessibility and lifetime rules from
its global memory. Interpret a numeric memory space with the target's
mapping. A tensor can similarly carry a dialect-defined encoding, for
example a sparse layout. Preserve those fields deliberately when rebuilding
types.

## The C++ type handle and the value that carries it

A `Type` is a lightweight handle to storage managed by an `MLIRContext`.
For ordinary builtin types the context uniques equal constructions.
Comparing two types in the same context is cheap. Equality says the types
agree. It says nothing about the identity of their values or storage.

An inspection utility that needs a constant number of columns might use
the following body with an input `mlir::Value image`.

```cpp
auto type = llvm::dyn_cast<mlir::RankedTensorType>(image.getType());
if (!type || type.getRank() != 2 || type.isDynamicDim(1))
  return mlir::failure();
int64_t columns = type.getDimSize(1);
// The caller can now specialize for a known width, including zero.
```

Check rank before accessing dimension one. Check for a dynamic dimension
before treating the returned size as an allocation count. If the intended
algorithm also works on memrefs, decide whether a broader shaped-type API
can supply the facts it uses. Sharing a shape API does not make a store
through a tensor valid.

Ordinary types are immutable. The IR object carrying the type can be edited.
Changing a value's type field in place leaves every operation that depends on
it to be checked again. In `@widen` the caller promises an eight-bit input.
Changing its argument to `i32` changes that promise and makes the two
extensions invalid. Introducing an explicit conversion records how the
bits change and leaves the old value available for users that need it.

## What a type can prove

A builder can infer a result type from its operands if the operation
specifies that relationship. For `arith.addi` the result agrees with its
operands. For `arith.cmpi` the scalar result is `i1`, regardless of the
input width. For a tensor operation, rank may be inferable even when
some dimensions remain dynamic. Inference and verification have distinct
jobs. One proposes a type. The other checks whether the proposed type
and the rest of the operation agree.

For a final check, change the example stride from eight to four, keeping
the initial offset. The selected element becomes 8. Changing the row
count alone from three to five leaves the selected element at 12 with
the original stride. When a pass changes a layout, run this little
calculation before and after. The [`memref` chapter](../memref.md)
continues with views of an existing allocation, and
[Type Conversion](type-conversion.md) follows a type through a change
in the calling convention.
