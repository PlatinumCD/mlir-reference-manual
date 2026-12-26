module tb;
  logic clk = 0, rst = 0, enable = 0;
  logic [7:0] left, right;
  wire [7:0] value;
  integer a, b, total;

  ByteStage dut(.clk(clk), .rst(rst), .enable(enable),
                .left(left), .right(right), .value(value));

  task automatic tick(input [7:0] expected);
    #1 clk = 1;
    #1;
    if (value !== expected)
      $fatal(1, "a=%0d b=%0d rst=%b en=%b expected=%0d got=%0d",
             left, right, rst, enable, expected, value);
    clk = 0;
  endtask

  initial begin
    rst = 1; enable = 1; left = 8'd250; right = 8'd10;
    tick(0);
    rst = 0;
    tick(255);
    enable = 0; left = 8'd2; right = 8'd3;
    tick(255);
    enable = 1;
    tick(5);
    enable = 0; rst = 1;
    tick(0);
    rst = 0; enable = 1;
    for (a = 0; a < 256; a = a + 1)
      for (b = 0; b < 256; b = b + 1) begin
        left = a; right = b;
        total = a + b;
        tick(total > 255 ? 255 : total);
      end
    $display("PASS: reset, hold, capture and all 65536 input pairs");
    $finish;
  end
endmodule
