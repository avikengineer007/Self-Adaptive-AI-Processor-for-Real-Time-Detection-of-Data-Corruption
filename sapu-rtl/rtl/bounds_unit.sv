// Bounds Unit: pipelined 1-element-per-cycle range clamp with sticky flag and counter.
module bounds_unit #(
    parameter int W = sapu_pkg::ACC_W
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                clear_sticky,
    input  logic                en,
    input  logic                valid_in,
    input  logic signed [W-1:0] data_in,
    input  logic signed [W-1:0] lo,
    input  logic signed [W-1:0] hi,
    output logic                valid_out,
    output logic signed [W-1:0] data_out,
    output logic                flagged_out,
    output logic                sticky_flag,
    output logic [31:0]         clip_count
);
    logic                viol_lo;
    logic                viol_hi;
    logic                viol;
    logic signed [W-1:0] clamped;

    assign viol_lo = en && valid_in && (data_in < lo);
    assign viol_hi = en && valid_in && (data_in > hi);
    assign viol    = viol_lo || viol_hi;

    always_comb begin
        if (viol_lo) begin
            clamped = lo;
        end else if (viol_hi) begin
            clamped = hi;
        end else begin
            clamped = data_in;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out   <= 1'b0;
            data_out    <= '0;
            flagged_out <= 1'b0;
            sticky_flag <= 1'b0;
            clip_count  <= '0;
        end else begin
            valid_out   <= valid_in;
            data_out    <= clamped;
            flagged_out <= viol;
            if (clear_sticky) begin
                sticky_flag <= 1'b0;
                clip_count  <= '0;
            end else if (viol) begin
                sticky_flag <= 1'b1;
                clip_count  <= clip_count + 32'd1;
            end
        end
    end

endmodule : bounds_unit
