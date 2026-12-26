module {
  func.func @tile_load_store(
      %src: memref<?x?xf32>, %dst: memref<?x?xf32>,
      %i: index, %j: index) {
    %tile = arm_sme.tile_load %src[%i, %j]
      : memref<?x?xf32>, vector<[4]x[4]xf32>

    arm_sme.tile_store %tile, %dst[%i, %j]
      : memref<?x?xf32>, vector<[4]x[4]xf32>

    return
  }
}
