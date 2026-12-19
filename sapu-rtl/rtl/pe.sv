// Output-stationary Processing Element (PE) with registered pass-through.
module pe #(
    parameter int A_W   = 8,
    parameter int B_W   = 8,
    parameter int OUT_W = 32
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    clear,
    input  logic                    valid,
    input  logic signed [A_W-1:0]   a_in,
    input  logic signed [B_W-1:0]   b_in,
    // Fault injection port (driven to 0 when INJECT_EN=0)
    input  logic                    inj_acc_en,
    input  logic [1:0]              inj_kind,
    input  logic [OUT_W-1:0]        inj_mask,
    output logic signed [A_W-1:0]   a_out,
    output logic signed [B_W-1:0]   b_out,
    output logic signed [OUT_W-1:0] acc_out
);
    logic signed [A_W+B_W-1:0] prod;
    logic signed [OUT_W-1:0]   next_acc;

    assign prod = a_in * b_in;

    always_comb begin
        next_acc = acc_out + {{(OUT_W-(A_W+B_W)){prod[A_W+B_W-1]}}, prod};
        if (inj_acc_en) begin
            case (inj_kind)
                2'd1: next_acc = next_acc ^ $signed(inj_mask);   // flip
                2'd2: next_acc = next_acc & $signed(~inj_mask);  // stuck-0
                2'd3: next_acc = next_acc | $signed(inj_mask);   // stuck-1
                default: ;
            endcase
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_out   <= '0;
            b_out   <= '0;
            acc_out <= '0;
        end else if (clear) begin
            a_out   <= '0;
            b_out   <= '0;
            acc_out <= '0;
        end else begin
            if (valid) begin
                a_out   <= a_in;
                b_out   <= b_in;
                acc_out <= next_acc;
            end else begin
                a_out <= '0;
                b_out <= '0;
            end
        end
    end

endmodule : pe
