module <{dlti = #dlti.map<"MPI:Implementation" = "OpenMPI">}> {
  func.func @main() -> i32 {
    %init = mpi.init : !mpi.retval
    %world = mpi.comm_world : !mpi.comm
    %size = mpi.comm_size(%world) : i32
    %expected = arith.constant 2 : i32
    %ok = arith.cmpi eq, %size, %expected : i32
    cf.cond_br %ok, ^run, ^skip
  ^run:
    %r = mpi.comm_rank(%world) : i32
    %one = arith.constant 1 : i32
    %zero = arith.constant 0 : index
    %value = arith.addi %r, %one : i32
    %send = memref.alloca() : memref<1xi32>
    %recv = memref.alloca() : memref<2xi32>
    memref.store %value, %send[%zero] : memref<1xi32>
    mpi.allgather(%send, %recv, %world)
        : memref<1xi32>, memref<2xi32>
    %sum = memref.alloca() : memref<1xi32>
    mpi.allreduce(%send, %sum, MPI_SUM, %world)
        : memref<1xi32>, memref<1xi32>
    %total = memref.load %sum[%zero] : memref<1xi32>
    %three = arith.constant 3 : i32
    %bad_total = arith.cmpi ne, %total, %three : i32
    %next = arith.constant 1 : index
    %a = memref.load %recv[%zero] : memref<2xi32>
    %b = memref.load %recv[%next] : memref<2xi32>
    %two = arith.constant 2 : i32
    %bad_a = arith.cmpi ne, %a, %one : i32
    %bad_b = arith.cmpi ne, %b, %two : i32
    %bad_pair = arith.ori %bad_a, %bad_b : i1
    %wrong = arith.ori %bad_pair, %bad_total : i1
    %status = arith.extui %wrong : i1 to i32
    cf.br ^done(%status : i32)
  ^skip:
    cf.br ^done(%expected : i32)
  ^done(%code: i32):
    %finish = mpi.finalize : !mpi.retval
    return %code : i32
  }
}
