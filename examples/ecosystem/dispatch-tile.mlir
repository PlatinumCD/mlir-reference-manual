func.func @tile(
    %source: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x8xf32>>,
    %dest: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2x3xf32>>) {
  %two = arith.constant 2 : index
  %three = arith.constant 3 : index
  %part = iree_tensor_ext.dispatch.tensor.load %source,
      offsets = [1, 2], sizes = [%two, %three], strides = [2, 2] :
      !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x8xf32>>
      -> tensor<?x?xf32>
  iree_tensor_ext.dispatch.tensor.store %part, %dest,
      offsets = [0, 0], sizes = [%two, %three], strides = [1, 1] :
      tensor<?x?xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2x3xf32>>
  return
}
