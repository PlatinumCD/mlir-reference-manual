ssp.instance @Pair of "SharedOperatorsProblem" {
  library {
    operator_type @mul [latency<3>]
    operator_type @add [latency<1>]
    operator_type @out [latency<0>]
  }
  resource { resource_type @unit [limit<1>] }
  graph {
    %a = operation<@mul>() uses[@unit]
    %b = operation<@mul>() uses[@unit]
    %sum = operation<@add>(%a, %b)
    operation<@out> @sink(%sum)
  }
}
