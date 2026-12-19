// ABFT Checker: compares actual row/col sums of C against checksum-lane expectations.
// Exact integer arithmetic: zero tolerance required.
module abft_checker #(
    parameter int N              = sapu_pkg::N,
    parameter int ACC_W          = sapu_pkg::ACC_W,
    parameter int CHK_W          = sapu_pkg::CHK_W,
    parameter int PARALLEL_CHECK = sapu_pkg::PARALLEL_CHECK
) (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        start_check,
    input  logic signed [ACC_W-1:0]     c_mat [N][N],
    input  logic signed [CHK_W-1:0]     rowsum_expected [N],
    input  logic signed [CHK_W-1:0]     colsum_expected [N],
    output logic                        check_done,
    output logic [N-1:0]                row_mismatch,
    output logic [N-1:0]                col_mismatch,
    output logic signed [CHK_W-1:0]     row_delta [N],
    output logic signed [CHK_W-1:0]     col_delta [N]
);
    generate
        if (PARALLEL_CHECK != 0) begin : gen_parallel
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    check_done   <= 1'b0;
                    row_mismatch <= '0;
                    col_mismatch <= '0;
                    for (int i = 0; i < N; i = i + 1) begin
                        row_delta[i] <= '0;
                        col_delta[i] <= '0;
                    end
                end else begin
                    check_done <= start_check;
                    if (start_check) begin
                        for (int i = 0; i < N; i = i + 1) begin
                            logic signed [CHK_W-1:0] r_act;
                            logic signed [CHK_W-1:0] c_act;
                            logic signed [CHK_W-1:0] r_d;
                            logic signed [CHK_W-1:0] c_d;
                            r_act = '0;
                            c_act = '0;
                            for (int j = 0; j < N; j = j + 1) begin
                                r_act = r_act + {{(CHK_W-ACC_W){c_mat[i][j][ACC_W-1]}}, c_mat[i][j]};
                                c_act = c_act + {{(CHK_W-ACC_W){c_mat[j][i][ACC_W-1]}}, c_mat[j][i]};
                            end
                            r_d = r_act - rowsum_expected[i];
                            c_d = c_act - colsum_expected[i];
                            row_delta[i]    <= r_d;
                            col_delta[i]    <= c_d;
                            row_mismatch[i] <= (r_d != '0);
                            col_mismatch[i] <= (c_d != '0);
                        end
                    end
                end
            end
        end else begin : gen_sequential
            logic       active;
            logic [4:0] idx;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    active       <= 1'b0;
                    idx          <= '0;
                    check_done   <= 1'b0;
                    row_mismatch <= '0;
                    col_mismatch <= '0;
                    for (int i = 0; i < N; i = i + 1) begin
                        row_delta[i] <= '0;
                        col_delta[i] <= '0;
                    end
                end else begin
                    check_done <= 1'b0;
                    if (start_check && !active) begin
                        active       <= 1'b1;
                        idx          <= '0;
                        row_mismatch <= '0;
                        col_mismatch <= '0;
                    end else if (active) begin
                        logic signed [CHK_W-1:0] r_act;
                        logic signed [CHK_W-1:0] c_act;
                        logic signed [CHK_W-1:0] r_d;
                        logic signed [CHK_W-1:0] c_d;
                        r_act = '0;
                        c_act = '0;
                        for (int j = 0; j < N; j = j + 1) begin
                            r_act = r_act + {{(CHK_W-ACC_W){c_mat[idx][j][ACC_W-1]}}, c_mat[idx][j]};
                            c_act = c_act + {{(CHK_W-ACC_W){c_mat[j][idx][ACC_W-1]}}, c_mat[j][idx]};
                        end
                        r_d = r_act - rowsum_expected[idx];
                        c_d = c_act - colsum_expected[idx];
                        row_delta[idx]    <= r_d;
                        col_delta[idx]    <= c_d;
                        row_mismatch[idx] <= (r_d != '0);
                        col_mismatch[idx] <= (c_d != '0);

                        if (int'(idx) == N - 1) begin
                            active     <= 1'b0;
                            check_done <= 1'b1;
                        end else begin
                            idx <= idx + 5'd1;
                        end
                    end
                end
            end
        end
    endgenerate

endmodule : abft_checker
