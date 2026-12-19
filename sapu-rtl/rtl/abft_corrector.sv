// ABFT Corrector: classifies mismatch pattern and corrects single accumulator faults.
module abft_corrector #(
    parameter int N     = sapu_pkg::N,
    parameter int ACC_W = sapu_pkg::ACC_W,
    parameter int CHK_W = sapu_pkg::CHK_W
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    valid_in,
    input  logic signed [ACC_W-1:0] c_in [N][N],
    input  logic [N-1:0]            row_mismatch,
    input  logic [N-1:0]            col_mismatch,
    input  logic signed [CHK_W-1:0] row_delta [N],
    input  logic signed [CHK_W-1:0] col_delta [N],
    output logic                    valid_out,
    output logic [1:0]              status,
    output logic                    recompute_req,
    output logic [3:0]              fault_row,
    output logic [3:0]              fault_col,
    output logic signed [ACC_W-1:0] c_out [N][N]
);
    import sapu_pkg::*;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out     <= 1'b0;
            status        <= ABFT_CLEAN;
            recompute_req <= 1'b0;
            fault_row     <= '0;
            fault_col     <= '0;
            for (int r = 0; r < N; r = r + 1) begin
                for (int c = 0; c < N; c = c + 1) begin
                    c_out[r][c] <= '0;
                end
            end
        end else begin
            valid_out     <= valid_in;
            recompute_req <= 1'b0;
            if (valid_in) begin
                int r_cnt;
                int c_cnt;
                int r_idx;
                int c_idx;
                r_cnt = 0;
                c_cnt = 0;
                r_idx = 0;
                c_idx = 0;

                for (int i = 0; i < N; i = i + 1) begin
                    if (row_mismatch[i]) begin
                        r_cnt = r_cnt + 1;
                        r_idx = i;
                    end
                    if (col_mismatch[i]) begin
                        c_cnt = c_cnt + 1;
                        c_idx = i;
                    end
                end

                for (int r = 0; r < N; r = r + 1) begin
                    for (int c = 0; c < N; c = c + 1) begin
                        c_out[r][c] <= c_in[r][c];
                    end
                end

                if (r_cnt == 0 && c_cnt == 0) begin
                    status    <= ABFT_CLEAN;
                    fault_row <= '0;
                    fault_col <= '0;
                end else if ((r_cnt > 0 && c_cnt == 0) || (r_cnt == 0 && c_cnt > 0)) begin
                    status    <= ABFT_CHECKSUM_FAULT;
                    fault_row <= 4'(r_idx);
                    fault_col <= 4'(c_idx);
                end else if (r_cnt == 1 && c_cnt == 1 && (row_delta[r_idx] == col_delta[c_idx])) begin
                    status             <= ABFT_CORRECTED;
                    fault_row          <= 4'(r_idx);
                    fault_col          <= 4'(c_idx);
                    c_out[r_idx][c_idx] <= c_in[r_idx][c_idx] - row_delta[r_idx][ACC_W-1:0];
                end else begin
                    status        <= ABFT_UNCORRECTABLE;
                    recompute_req <= 1'b1;
                    fault_row     <= 4'(r_idx);
                    fault_col     <= 4'(c_idx);
                end
            end
        end
    end

endmodule : abft_corrector
