func.func @main() -> i32 {
  %a = arith.constant 1.0001220703125 : f32
  %x = arith.constant 0.9998779296875 : f32
  %b = arith.constant -1.0 : f32
  %p = arith.mulf %a, %x : f32
  %s = arith.addf %p, %b : f32
  %f = math.fma %a, %x, %b : f32
  %negative = arith.cmpf olt, %f, %s : f32
  %out = arith.extui %negative : i1 to i32
  return %out : i32
}
