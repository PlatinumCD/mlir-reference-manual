!Output = !spirv.ptr<!spirv.struct<(!spirv.array<8 x i32, stride=4> [0])>, StorageBuffer>
spirv.module Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @gid built_in("GlobalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
  spirv.GlobalVariable @out bind(0, 0) : !Output
  spirv.func @step() -> () "None" {
    %id = spirv.mlir.addressof @gid : !spirv.ptr<vector<3xi32>, Input>
    %vec = spirv.Load "Input" %id : vector<3xi32>
    %x = spirv.CompositeExtract %vec[0 : i32] : vector<3xi32>
    %one = spirv.Constant 1 : i32
    %next = spirv.IAdd %x, %one : i32
    %out = spirv.mlir.addressof @out : !Output
    %zero = spirv.Constant 0 : i32
    %slot = spirv.AccessChain %out[%zero, %x] :
        !Output, i32, i32 -> !spirv.ptr<i32, StorageBuffer>
    spirv.Store "StorageBuffer" %slot, %next : i32
    spirv.Return
  }
  spirv.EntryPoint "GLCompute" @step, @gid
  spirv.ExecutionMode @step "LocalSize", 8, 1, 1
}
