// ABFT Encoder: computes widened column-sum row of A and row-sum column of B.
module abft_encoder #(
    parameter int N      = sapu_pkg::N,
    parameter int DATA_W = sapu_pkg::DATA_W,
    parameter int SUM_W  = sapu_pkg::SUM_IN_W,
    parameter int K_MAX  = sapu_pkg::K_MAX
) (
    input  logic signed [DATA_W-1:0] a_mat [N][K_MAX],
    input  logic signed [DATA_W-1:0] b_mat [K_MAX][N],
    output logic signed [SUM_W-1:0]  a_colsum_vec [K_MAX],
    output logic signed [SUM_W-1:0]  b_rowsum_vec [K_MAX]
);
    genvar k;
    generate
        for (k = 0; k < K_MAX; k = k + 1) begin : gen_enc
            always_comb begin
                logic signed [SUM_W-1:0] acc_a;
                logic signed [SUM_W-1:0] acc_b;
                acc_a = '0;
                acc_b = '0;
                for (int i = 0; i < N; i = i + 1) begin
                    acc_a = acc_a + {{(SUM_W-DATA_W){a_mat[i][k][DATA_W-1]}}, a_mat[i][k]};
                    acc_b = acc_b + {{(SUM_W-DATA_W){b_mat[k][i][DATA_W-1]}}, b_mat[k][i]};
                end
                a_colsum_vec[k] = acc_a;
                b_rowsum_vec[k] = acc_b;
            end
        end
    endgenerate

endmodule : abft_encoder
