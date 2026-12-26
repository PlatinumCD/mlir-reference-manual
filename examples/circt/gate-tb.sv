module tb;
  logic clk = 0;
  logic rst, start, cancel, done;
  wire busy;
  Gate dut(.*);

  task automatic tick(input logic r, s, c, d, expected);
    rst = r; start = s; cancel = c; done = d;
    #1 clk = 1;
    #1;
    if (busy !== expected)
      $fatal(1, "rst=%b start=%b cancel=%b done=%b: expected %b, got %b",
             r, s, c, d, expected, busy);
    clk = 0;
  endtask

  initial begin
    tick(1, 0, 0, 0, 0);
    tick(0, 1, 1, 0, 0);
    tick(0, 1, 0, 0, 1);
    tick(0, 0, 0, 0, 1);
    tick(0, 1, 0, 1, 0);
    tick(0, 1, 0, 0, 1);
    tick(0, 0, 1, 0, 0);
    tick(0, 1, 0, 0, 1);
    tick(1, 1, 0, 0, 0);
    $display("PASS: priority, hold, completion, cancellation and reset");
    $finish;
  end
endmodule
