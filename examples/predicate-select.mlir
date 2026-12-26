func.func @main() -> f32 {
  %two = arith.constant 2 : index
  %mask = vector.create_mask %two : vector<[4]xi1>
  %a = arith.constant dense<5.0> : vector<[4]xf32>
  %b = arith.constant dense<2.0> : vector<[4]xf32>
  %c = arith.constant dense<3.0> : vector<[4]xf32>
  %sum = arm_sve.masked.addf %mask, %a, %b
      : vector<[4]xi1>, vector<[4]xf32>
  %product = arm_sve.masked.mulf %mask, %c, %sum
      : vector<[4]xi1>, vector<[4]xf32>
  %r = arith.select %mask, %product, %c : vector<[4]xi1>, vector<[4]xf32>
  %active = vector.extract %r[1] : f32 from vector<[4]xf32>
  %inactive = vector.extract %r[2] : f32 from vector<[4]xf32>
  %delta = arith.subf %active, %inactive : f32
  return %delta : f32
}
