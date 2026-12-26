func.func @pick(%matrix: tensor<3x8xf32>) -> vector<4xf32> {
  %row = arith.constant 1 : index
  %start = arith.constant 0 : index
  %indices = arith.constant dense<[6, 1, 1, 4]> : vector<4xindex>
  %pad = arith.constant -1.0 : f32
  %mask = arith.constant dense<[true, false, true, false]> : vector<4xi1>
  %v = iree_vector_ext.transfer_gather %matrix[%row, %start]
      [%indices : vector<4xindex>], %pad, %mask <
        indexing_maps = [affine_map<(d0)[s0] -> (0, s0)>,
                         affine_map<(d0)[s0] -> (d0)>,
                         affine_map<(d0)[s0] -> (d0)>]
      > : tensor<3x8xf32>, vector<4xf32>, vector<4xi1>
  return %v : vector<4xf32>
}
