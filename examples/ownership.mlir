module {
  shard.grid @workers(shape = 2)
  func.func @same_rows(%part: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %all = shard.all_gather %part on @workers grid_axes = [0] gather_axis = 0
        : tensor<2x4xf32> -> tensor<4x4xf32>
    %mine = shard.all_slice %all on @workers grid_axes = [0] slice_axis = 0
        : tensor<4x4xf32> -> tensor<2x4xf32>
    return %mine : tensor<2x4xf32>
  }

  func.func @my_columns(%part: tensor<2x4xf32>) -> tensor<4x2xf32> {
    %all = shard.all_gather %part on @workers grid_axes = [0] gather_axis = 0
        : tensor<2x4xf32> -> tensor<4x4xf32>
    %mine = shard.all_slice %all on @workers grid_axes = [0] slice_axis = 1
        : tensor<4x4xf32> -> tensor<4x2xf32>
    return %mine : tensor<4x2xf32>
  }
}
