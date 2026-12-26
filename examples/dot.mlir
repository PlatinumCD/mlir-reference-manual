func.func @dot2d(%acc: vector<4xi32>,
                 %lhs: vector<4x4xi8>,
                 %rhs: vector<4x4xi8>) -> vector<4xi32> {
  %0 = arm_neon.2d.sdot %acc, %lhs, %rhs
    : vector<4x4xi8>, vector<4x4xi8> to vector<4xi32>
  return %0 : vector<4xi32>
}

func.func @main() -> i32 {
  %acc = arith.constant dense<[10, 20, 30, 40]> : vector<4xi32>
  %lhs = arith.constant dense<[[1, 2, 3, 4], [-1, 2, 1, 4],
                               [2, 2, 2, 2], [0, 1, 0, 1]]> : vector<4x4xi8>
  %rhs = arith.constant dense<[[1, 2, 3, 4], [4, 3, 2, 1],
                               [1, 1, 1, 1], [5, 1, 5, 2]]> : vector<4x4xi8>
  %v = func.call @dot2d(%acc, %lhs, %rhs) :
      (vector<4xi32>, vector<4x4xi8>, vector<4x4xi8>) -> vector<4xi32>
  %value = vector.extract %v[1] : i32 from vector<4xi32>
  return %value : i32
}
