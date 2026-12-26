func.func @read_third(%base: !ptr.ptr<#ptr.generic_space>) -> f32 {
  %two = index.constant 2
  %size = ptr.type_offset f32 : index
  %delta = index.mul %two, %size
  %at = ptr.ptr_add %base, %delta : !ptr.ptr<#ptr.generic_space>, index
  %v = ptr.load %at : !ptr.ptr<#ptr.generic_space> -> f32
  return %v : f32
}
