// N x N (or (N+1)x(N+1) with ABFT) output-stationary systolic array.
// Reference latency: K + 2*N - 1 cycles from `start` to `done`.
module systolic_array #(
    parameter int N       = sapu_pkg::N,
    parameter int DATA_W  = sapu_pkg::DATA_W,
    parameter int ACC_W   = sapu_pkg::ACC_W,
    parameter int CHK_W   = sapu_pkg::CHK_W,
    parameter int SUM_W   = sapu_pkg::SUM_IN_W,
    parameter int K_MAX   = sapu_pkg::K_MAX,
    parameter int ABFT_EN = 1
) (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        start,
    input  logic [7:0]                  k_len,
    input  logic signed [DATA_W-1:0]    a_mat [N][K_MAX],
    input  logic signed [DATA_W-1:0]    b_mat [K_MAX][N],
    // Checksum vectors from abft_encoder (indexed by k)
    input  logic signed [SUM_W-1:0]     a_colsum_vec [K_MAX],
    input  logic signed [SUM_W-1:0]     b_rowsum_vec [K_MAX],
    // Fault injection interface
    input  logic                        inj_active,
    input  logic [4:0]                  inj_row,
    input  logic [4:0]                  inj_col,
    input  logic [7:0]                  inj_cycle,
    input  logic [1:0]                  inj_kind,
    input  logic [ACC_W-1:0]            inj_mask,
    input  logic                        inj_stream_en,
    output logic                        busy,
    output logic                        done,
    output logic signed [ACC_W-1:0]     c_mat [N][N],
    output logic signed [CHK_W-1:0]     colsum_expected [N],
    output logic signed [CHK_W-1:0]     rowsum_expected [N]
);
    localparam int G = (ABFT_EN != 0) ? (N + 1) : N;

    logic [8:0] cyc_cnt;
    logic [8:0] total_cycles;
    logic       clear_pes;
    logic       run_valid;

    assign total_cycles = {1'b0, k_len} + 9'(2 * N - 1);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy    <= 1'b0;
            done    <= 1'b0;
            cyc_cnt <= '0;
        end else begin
            done <= 1'b0;
            if (start && !busy) begin
                busy    <= 1'b1;
                cyc_cnt <= '0;
            end else if (busy) begin
                if (cyc_cnt + 9'd1 >= total_cycles) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end else begin
                    cyc_cnt <= cyc_cnt + 9'd1;
                end
            end
        end
    end

    assign clear_pes = start && !busy;
    assign run_valid = busy;

    // Interconnect wires for (G) x (G) PE grid
    logic signed [DATA_W-1:0] a_bus_d  [N][G+1];
    logic signed [DATA_W-1:0] b_bus_d  [G+1][N];
    logic signed [SUM_W-1:0]  a_sum_bus [G+1];
    logic signed [SUM_W-1:0]  b_sum_bus [G+1];

    // Skewed input feed for data rows/cols
    genvar r, c;
    generate
        for (r = 0; r < N; r = r + 1) begin : gen_a_feed
            always_comb begin
                int k_idx;
                k_idx = int'(cyc_cnt) - r;
                if (busy && (k_idx >= 0) && (k_idx < int'(k_len))) begin
                    a_bus_d[r][0] = a_mat[r][k_idx];
                    if (inj_active && inj_stream_en && (int'(inj_row) == r) && (cyc_cnt[7:0] == inj_cycle)) begin
                        a_bus_d[r][0] = a_mat[r][k_idx] ^ $signed(inj_mask[DATA_W-1:0]);
                    end
                end else begin
                    a_bus_d[r][0] = '0;
                end
            end
        end

        for (c = 0; c < N; c = c + 1) begin : gen_b_feed
            always_comb begin
                int k_idx;
                k_idx = int'(cyc_cnt) - c;
                if (busy && (k_idx >= 0) && (k_idx < int'(k_len))) begin
                    b_bus_d[0][c] = b_mat[k_idx][c];
                end else begin
                    b_bus_d[0][c] = '0;
                end
            end
        end
    endgenerate

    // Checksum lane feeds (skewed by N)
    generate
        if (ABFT_EN != 0) begin : gen_chk_feed
            always_comb begin
                int k_idx;
                k_idx = int'(cyc_cnt) - N;
                if (busy && (k_idx >= 0) && (k_idx < int'(k_len))) begin
                    a_sum_bus[0] = a_colsum_vec[k_idx];
                    b_sum_bus[0] = b_rowsum_vec[k_idx];
                end else begin
                    a_sum_bus[0] = '0;
                    b_sum_bus[0] = '0;
                end
            end
        end
    endgenerate

    // Instantiate N x N data PEs
    generate
        for (r = 0; r < N; r = r + 1) begin : gen_row
            for (c = 0; c < N; c = c + 1) begin : gen_col
                logic inj_here;
                assign inj_here = inj_active && !inj_stream_en &&
                                  (int'(inj_row) == r) && (int'(inj_col) == c) &&
                                  (cyc_cnt[7:0] == inj_cycle);

                pe #(
                    .A_W(DATA_W),
                    .B_W(DATA_W),
                    .OUT_W(ACC_W)
                ) u_pe (
                    .clk(clk),
                    .rst_n(rst_n),
                    .clear(clear_pes),
                    .valid(run_valid),
                    .a_in(a_bus_d[r][c]),
                    .b_in(b_bus_d[r][c]),
                    .inj_acc_en(inj_here),
                    .inj_kind(inj_kind),
                    .inj_mask(inj_mask),
                    .a_out(a_bus_d[r][c+1]),
                    .b_out(b_bus_d[r+1][c]),
                    .acc_out(c_mat[r][c])
                );
            end
        end
    endgenerate

    // Instantiate checksum row (r=N, c=0..N-1) and checksum col (r=0..N-1, c=N)
    generate
        if (ABFT_EN != 0) begin : gen_abft_lanes
            for (c = 0; c < N; c = c + 1) begin : gen_chk_row
                logic inj_here_r;
                logic signed [DATA_W-1:0] unused_b_out;
                assign inj_here_r = inj_active && !inj_stream_en &&
                                    (int'(inj_row) == N) && (int'(inj_col) == c) &&
                                    (cyc_cnt[7:0] == inj_cycle);

                pe #(
                    .A_W(SUM_W),
                    .B_W(DATA_W),
                    .OUT_W(CHK_W)
                ) u_pe_chk_row (
                    .clk(clk),
                    .rst_n(rst_n),
                    .clear(clear_pes),
                    .valid(run_valid),
                    .a_in(a_sum_bus[c]),
                    .b_in(b_bus_d[N][c]),
                    .inj_acc_en(inj_here_r),
                    .inj_kind(inj_kind),
                    .inj_mask({{(CHK_W-ACC_W){1'b0}}, inj_mask}),
                    .a_out(a_sum_bus[c+1]),
                    .b_out(unused_b_out),
                    .acc_out(colsum_expected[c])
                );
            end

            for (r = 0; r < N; r = r + 1) begin : gen_chk_col
                logic inj_here_c;
                logic signed [DATA_W-1:0] unused_a_out;
                assign inj_here_c = inj_active && !inj_stream_en &&
                                    (int'(inj_row) == r) && (int'(inj_col) == N) &&
                                    (cyc_cnt[7:0] == inj_cycle);

                pe #(
                    .A_W(DATA_W),
                    .B_W(SUM_W),
                    .OUT_W(CHK_W)
                ) u_pe_chk_col (
                    .clk(clk),
                    .rst_n(rst_n),
                    .clear(clear_pes),
                    .valid(run_valid),
                    .a_in(a_bus_d[r][N]),
                    .b_in(b_sum_bus[r]),
                    .inj_acc_en(inj_here_c),
                    .inj_kind(inj_kind),
                    .inj_mask({{(CHK_W-ACC_W){1'b0}}, inj_mask}),
                    .a_out(unused_a_out),
                    .b_out(b_sum_bus[r+1]),
                    .acc_out(rowsum_expected[r])
                );
            end
        end else begin : gen_no_abft
            for (c = 0; c < N; c = c + 1) begin : gen_zero_chk
                assign colsum_expected[c] = '0;
                assign rowsum_expected[c] = '0;
            end
        end
    endgenerate

endmodule : systolic_array
