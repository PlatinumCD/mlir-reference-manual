module Split(input logic clk, input logic [7:0] data,
             output logic [2:0] tag, output logic [4:0] payload);
  always_ff @(posedge clk)
    {tag, payload} <= data;
endmodule
