include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Picture_Dialect : Dialect {
  let name = "picture";
  let cppNamespace = "::picture";
  let useDefaultOperationRegistration = 1;
  let hasInitializer = 0;
  let hasConstantMaterializer = 1;
  let dependentDialects = ["::mlir::arith::ArithDialect"];
}

def Picture_ClipOp : Op<Picture_Dialect, "clip", [Pure, SameOperandsAndResultType]> {
  let summary = "Clamp a signed pixel value to a nonnegative display range";
  let description = [{
    Interpret the i32 input as signed. Return zero for negative inputs,
    the limit for inputs above it, and the input otherwise. The limit
    must be in [0, 255] and defaults to 255. The result remains an i32.
  }];
  let arguments = (ins I32:$input, DefaultValuedAttr<I32Attr, "255">:$limit);
  let results = (outs I32:$result);
  let assemblyFormat = "$input (`to` $limit^)? attr-dict `:` type($input)";
  let extraClassDeclaration = [{
    int64_t getSignedLimit() { return getLimitAttr().getInt(); }
  }];
  let hasVerifier = 1;
  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;
}
