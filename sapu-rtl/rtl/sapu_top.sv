// Top-level SAPU RTL: CSR + Systolic Array + ABFT + Bounds + Adaptive Controller.
module sapu_top #(
    parameter int N              = sapu_pkg::N,
    parameter int DATA_W         = sapu_pkg::DATA_W,
    parameter int ACC_W          = sapu_pkg::ACC_W,
    parameter int CHK_W          = sapu_pkg::CHK_W,
    parameter int K_MAX          = sapu_pkg::K_MAX,
    parameter int ABFT_EN        = 1,
    parameter int INJECT_EN      = 1,
    parameter int PARALLEL_CHECK = sapu_pkg::PARALLEL_CHECK
) (
    input  logic                    clk,
    input  logic                    rst_n,
    // CSR bus
    input  logic                    csr_valid,
    input  logic                    csr_write,
    input  logic [7:0]              csr_addr,
    input  logic [31:0]             csr_wdata,
    output logic                    csr_ready,
    output logic [31:0]             csr_rdata,
    // Matrix tile inputs
    input  logic signed [DATA_W-1:0] a_mat [N][K_MAX],
    input  logic signed [DATA_W-1:0] b_mat [K_MAX][N],
    // Final protected outputs
    output logic                    tile_done_out,
    output logic signed [ACC_W-1:0] c_final [N][N]
);
    import sapu_pkg::*;

    // CSR wires
    logic        start_pulse, clear_counters;
    logic [7:0]  k_len;
    logic        energy_budget_en;
    logic [1:0]  energy_max_level, floor_level, ceiling_level;
    logic [3:0]  decay_shift;
    logic        static_mode_en;
    logic [1:0]  static_level;
    logic [15:0] escalate_thresh, hysteresis, deescalate_clean_target;
    logic signed [31:0] bounds_lo, bounds_hi;
    logic        inj_enable, inj_stream_en;
    logic [4:0]  inj_row, inj_col;
    logic [7:0]  inj_cycle;
    logic [1:0]  inj_kind;
    logic [31:0] inj_mask;

    // Injector wires
    logic        inj_active, inj_stream_w;
    logic [4:0]  inj_row_w, inj_col_w;
    logic [7:0]  inj_cycle_w;
    logic [1:0]  inj_kind_w;
    logic [31:0] inj_mask_w;
    logic        inj_mask_suppress;

    // Array wires
    logic signed [SUM_IN_W-1:0] a_colsum_vec [K_MAX];
    logic signed [SUM_IN_W-1:0] b_rowsum_vec [K_MAX];
    logic                       arr_start, arr_busy, arr_done;
    logic signed [ACC_W-1:0]    arr_c [N][N];
    logic signed [CHK_W-1:0]    colsum_exp [N];
    logic signed [CHK_W-1:0]    rowsum_exp [N];

    // Checker & Corrector wires
    logic                       chk_start, chk_done;
    logic [N-1:0]               row_mismatch, col_mismatch;
    logic signed [CHK_W-1:0]    row_delta [N];
    logic signed [CHK_W-1:0]    col_delta [N];
    logic                       corr_valid;
    logic [1:0]                 corr_status;
    logic                       recompute_req;
    logic [3:0]                 fault_row, fault_col;
    logic signed [ACC_W-1:0]    corr_c [N][N];

    // Bounds streaming wires
    logic                       bnd_valid_in, bnd_valid_out, bnd_flagged_out, bnd_sticky;
    logic signed [ACC_W-1:0]    bnd_data_in, bnd_data_out;
    logic [31:0]                cnt_bounds_clip;

    // Controller wires
    logic [1:0]                 current_level;
    logic [15:0]                fault_est;
    logic [31:0]                cnt_clean, cnt_corrected, cnt_uncorrectable, cnt_checksum_fault, cnt_recompute;
    logic [3:0]                 last_fault_row, last_fault_col;

    // Top FSM
    typedef enum logic [3:0] {
        ST_IDLE        = 4'd0,
        ST_RUN_ARR     = 4'd1,
        ST_ABFT_CHK    = 4'd2,
        ST_ABFT_CORR   = 4'd3,
        ST_BOUNDS_FEED = 4'd4,
        ST_BOUNDS_DRAIN= 4'd5,
        ST_DONE        = 4'd6
    } top_state_t;

    top_state_t state;
    logic [1:0] dmr_pass;       // 0, 1, 2 for L3 DMR
    logic       recomp_pending; // 1 if currently recomputing after UNCORRECTABLE
    logic       recomp_happened;
    logic       dmr_mismatch_flag;
    logic       bnd_tile_flagged;
    logic [1:0] latched_abft_status;
    logic [3:0] latched_fault_row, latched_fault_col;
    logic       done_sticky;
    logic [31:0] cycle_counter, last_total_cycles;
    logic [6:0] elem_idx;

    logic signed [ACC_W-1:0] buf0 [N][N];
    logic signed [ACC_W-1:0] buf1 [N][N];
    logic signed [ACC_W-1:0] work_c [N][N];

    fault_injector #(
        .INJECT_EN(INJECT_EN),
        .ACC_W(ACC_W)
    ) u_inj (
        .enable_csr(inj_enable && !inj_mask_suppress),
        .cfg_row(inj_row),
        .cfg_col(inj_col),
        .cfg_cycle(inj_cycle),
        .cfg_kind(inj_kind),
        .cfg_mask(inj_mask),
        .cfg_stream_en(inj_stream_en),
        .inj_active(inj_active),
        .inj_row(inj_row_w),
        .inj_col(inj_col_w),
        .inj_cycle(inj_cycle_w),
        .inj_kind(inj_kind_w),
        .inj_mask(inj_mask_w),
        .inj_stream_en(inj_stream_w)
    );

    abft_encoder #(
        .N(N),
        .DATA_W(DATA_W),
        .K_MAX(K_MAX)
    ) u_enc (
        .a_mat(a_mat),
        .b_mat(b_mat),
        .a_colsum_vec(a_colsum_vec),
        .b_rowsum_vec(b_rowsum_vec)
    );

    systolic_array #(
        .N(N),
        .DATA_W(DATA_W),
        .ACC_W(ACC_W),
        .CHK_W(CHK_W),
        .K_MAX(K_MAX),
        .ABFT_EN(ABFT_EN)
    ) u_arr (
        .clk(clk),
        .rst_n(rst_n),
        .start(arr_start),
        .k_len(k_len),
        .a_mat(a_mat),
        .b_mat(b_mat),
        .a_colsum_vec(a_colsum_vec),
        .b_rowsum_vec(b_rowsum_vec),
        .inj_active(inj_active),
        .inj_row(inj_row_w),
        .inj_col(inj_col_w),
        .inj_cycle(inj_cycle_w),
        .inj_kind(inj_kind_w),
        .inj_mask(inj_mask_w),
        .inj_stream_en(inj_stream_w),
        .busy(arr_busy),
        .done(arr_done),
        .c_mat(arr_c),
        .colsum_expected(colsum_exp),
        .rowsum_expected(rowsum_exp)
    );

    abft_checker #(
        .N(N),
        .ACC_W(ACC_W),
        .CHK_W(CHK_W),
        .PARALLEL_CHECK(PARALLEL_CHECK)
    ) u_chk (
        .clk(clk),
        .rst_n(rst_n),
        .start_check(chk_start),
        .c_mat(arr_c),
        .rowsum_expected(rowsum_exp),
        .colsum_expected(colsum_exp),
        .check_done(chk_done),
        .row_mismatch(row_mismatch),
        .col_mismatch(col_mismatch),
        .row_delta(row_delta),
        .col_delta(col_delta)
    );

    abft_corrector #(
        .N(N),
        .ACC_W(ACC_W),
        .CHK_W(CHK_W)
    ) u_corr (
        .clk(clk),
        .rst_n(rst_n),
        .valid_in(chk_done),
        .c_in(arr_c),
        .row_mismatch(row_mismatch),
        .col_mismatch(col_mismatch),
        .row_delta(row_delta),
        .col_delta(col_delta),
        .valid_out(corr_valid),
        .status(corr_status),
        .recompute_req(recompute_req),
        .fault_row(fault_row),
        .fault_col(fault_col),
        .c_out(corr_c)
    );

    bounds_unit #(.W(ACC_W)) u_bounds (
        .clk(clk),
        .rst_n(rst_n),
        .clear_sticky(clear_counters),
        .en(current_level != PROT_L0_OFF),
        .valid_in(bnd_valid_in),
        .data_in(bnd_data_in),
        .lo(bounds_lo),
        .hi(bounds_hi),
        .valid_out(bnd_valid_out),
        .data_out(bnd_data_out),
        .flagged_out(bnd_flagged_out),
        .sticky_flag(bnd_sticky),
        .clip_count(cnt_bounds_clip)
    );

    adaptive_ctrl u_ctrl (
        .clk(clk),
        .rst_n(rst_n),
        .clear_counters(clear_counters),
        .tile_done(tile_done_out),
        .abft_status(latched_abft_status),
        .bounds_flagged(bnd_tile_flagged),
        .dmr_mismatch(dmr_mismatch_flag),
        .recompute_happened(recomp_happened),
        .fault_row_in(latched_fault_row),
        .fault_col_in(latched_fault_col),
        .static_mode_en(static_mode_en),
        .static_level(static_level),
        .floor_level(floor_level),
        .ceiling_level(ceiling_level),
        .decay_shift(decay_shift),
        .escalate_thresh(escalate_thresh),
        .hysteresis(hysteresis),
        .deescalate_clean_target(deescalate_clean_target),
        .energy_budget_en(energy_budget_en),
        .energy_max_level(energy_max_level),
        .current_level(current_level),
        .fault_est(fault_est),
        .cnt_clean(cnt_clean),
        .cnt_corrected(cnt_corrected),
        .cnt_uncorrectable(cnt_uncorrectable),
        .cnt_checksum_fault(cnt_checksum_fault),
        .cnt_recompute(cnt_recompute),
        .last_fault_row(last_fault_row),
        .last_fault_col(last_fault_col)
    );

    csr u_csr (
        .clk(clk),
        .rst_n(rst_n),
        .csr_valid(csr_valid),
        .csr_write(csr_write),
        .csr_addr(csr_addr),
        .csr_wdata(csr_wdata),
        .csr_ready(csr_ready),
        .csr_rdata(csr_rdata),
        .start_pulse(start_pulse),
        .clear_counters(clear_counters),
        .k_len(k_len),
        .energy_budget_en(energy_budget_en),
        .energy_max_level(energy_max_level),
        .floor_level(floor_level),
        .ceiling_level(ceiling_level),
        .decay_shift(decay_shift),
        .static_mode_en(static_mode_en),
        .static_level(static_level),
        .escalate_thresh(escalate_thresh),
        .hysteresis(hysteresis),
        .deescalate_clean_target(deescalate_clean_target),
        .bounds_lo(bounds_lo),
        .bounds_hi(bounds_hi),
        .inj_enable(inj_enable),
        .inj_row(inj_row),
        .inj_col(inj_col),
        .inj_cycle(inj_cycle),
        .inj_kind(inj_kind),
        .inj_stream_en(inj_stream_en),
        .inj_mask(inj_mask),
        .busy(state != ST_IDLE),
        .done_sticky(done_sticky),
        .current_level(current_level),
        .last_abft_status(latched_abft_status),
        .bounds_sticky(bnd_sticky),
        .cnt_clean(cnt_clean),
        .cnt_corrected(cnt_corrected),
        .cnt_uncorrectable(cnt_uncorrectable),
        .cnt_checksum_fault(cnt_checksum_fault),
        .cnt_recompute(cnt_recompute),
        .cnt_bounds_clip(cnt_bounds_clip),
        .fault_est(fault_est),
        .last_fault_row(last_fault_row),
        .last_fault_col(last_fault_col),
        .total_cycles(last_total_cycles)
    );

    // Helper function for DMR mismatch check
    function automatic logic matrices_differ(
        input logic signed [ACC_W-1:0] m0 [N][N],
        input logic signed [ACC_W-1:0] m1 [N][N]
    );
        logic diff;
        diff = 1'b0;
        for (int r = 0; r < N; r = r + 1) begin
            for (int c = 0; c < N; c = c + 1) begin
                if (m0[r][c] != m1[r][c]) diff = 1'b1;
            end
        end
        return diff;
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state               <= ST_IDLE;
            arr_start           <= 1'b0;
            chk_start           <= 1'b0;
            bnd_valid_in        <= 1'b0;
            bnd_data_in         <= '0;
            tile_done_out       <= 1'b0;
            done_sticky         <= 1'b0;
            dmr_pass            <= 2'd0;
            recomp_pending      <= 1'b0;
            recomp_happened     <= 1'b0;
            dmr_mismatch_flag   <= 1'b0;
            bnd_tile_flagged    <= 1'b0;
            latched_abft_status <= ABFT_CLEAN;
            latched_fault_row   <= 4'd0;
            latched_fault_col   <= 4'd0;
            inj_mask_suppress   <= 1'b0;
            cycle_counter       <= 32'd0;
            last_total_cycles   <= 32'd0;
            elem_idx            <= 7'd0;
            for (int r = 0; r < N; r = r + 1) begin
                for (int c = 0; c < N; c = c + 1) begin
                    c_final[r][c] <= '0;
                    buf0[r][c]    <= '0;
                    buf1[r][c]    <= '0;
                    work_c[r][c]  <= '0;
                end
            end
        end else begin
            arr_start     <= 1'b0;
            chk_start     <= 1'b0;
            bnd_valid_in  <= 1'b0;
            tile_done_out <= 1'b0;

            if (state != ST_IDLE) begin
                cycle_counter <= cycle_counter + 32'd1;
            end

            case (state)
                ST_IDLE: begin
                    if (start_pulse) begin
                        done_sticky         <= 1'b0;
                        dmr_pass            <= 2'd0;
                        recomp_pending      <= 1'b0;
                        recomp_happened     <= 1'b0;
                        dmr_mismatch_flag   <= 1'b0;
                        bnd_tile_flagged    <= 1'b0;
                        latched_abft_status <= ABFT_CLEAN;
                        inj_mask_suppress   <= 1'b0;
                        cycle_counter       <= 32'd1;
                        arr_start           <= 1'b1;
                        state               <= ST_RUN_ARR;
                    end
                end

                ST_RUN_ARR: begin
                    if (arr_done) begin
                        if ((current_level == PROT_L2_ABFT || current_level == PROT_L3_DMR) && (ABFT_EN != 0)) begin
                            chk_start <= 1'b1;
                            state     <= ST_ABFT_CHK;
                        end else begin
                            for (int r = 0; r < N; r = r + 1) begin
                                for (int c = 0; c < N; c = c + 1) begin
                                    work_c[r][c] <= arr_c[r][c];
                                    if (current_level == PROT_L0_OFF) begin
                                        c_final[r][c] <= arr_c[r][c];
                                    end
                                end
                            end
                            if (current_level == PROT_L0_OFF) begin
                                state <= ST_DONE;
                            end else begin
                                elem_idx <= 7'd0;
                                state    <= ST_BOUNDS_FEED;
                            end
                        end
                    end
                end

                ST_ABFT_CHK: begin
                    if (chk_done) begin
                        state <= ST_ABFT_CORR;
                    end
                end

                ST_ABFT_CORR: begin
                    if (corr_valid) begin
                        if (corr_status != ABFT_CLEAN) begin
                            latched_abft_status <= corr_status;
                            latched_fault_row   <= fault_row;
                            latched_fault_col   <= fault_col;
                        end

                        if (recompute_req && !recomp_pending) begin
                            // Recompute once cleanly on UNCORRECTABLE
                            recomp_pending    <= 1'b1;
                            recomp_happened   <= 1'b1;
                            inj_mask_suppress <= 1'b1;
                            arr_start         <= 1'b1;
                            state             <= ST_RUN_ARR;
                        end else begin
                            recomp_pending    <= 1'b0;
                            inj_mask_suppress <= 1'b0;
                            if (current_level == PROT_L3_DMR) begin
                                if (dmr_pass == 2'd0) begin
                                    for (int r = 0; r < N; r = r + 1) begin
                                        for (int c = 0; c < N; c = c + 1) begin
                                            buf0[r][c] <= corr_c[r][c];
                                        end
                                    end
                                    dmr_pass  <= 2'd1;
                                    arr_start <= 1'b1;
                                    state     <= ST_RUN_ARR;
                                end else if (dmr_pass == 2'd1) begin
                                    if (matrices_differ(buf0, corr_c)) begin
                                        for (int r = 0; r < N; r = r + 1) begin
                                            for (int c = 0; c < N; c = c + 1) begin
                                                buf1[r][c] <= corr_c[r][c];
                                            end
                                        end
                                        dmr_mismatch_flag <= 1'b1;
                                        dmr_pass          <= 2'd2;
                                        inj_mask_suppress <= 1'b1;
                                        arr_start         <= 1'b1;
                                        state             <= ST_RUN_ARR;
                                    end else begin
                                        for (int r = 0; r < N; r = r + 1) begin
                                            for (int c = 0; c < N; c = c + 1) begin
                                                work_c[r][c] <= corr_c[r][c];
                                            end
                                        end
                                        elem_idx <= 7'd0;
                                        state    <= ST_BOUNDS_FEED;
                                    end
                                end else begin
                                    // Pass 2: bitwise majority of buf0, buf1, corr_c
                                    for (int r = 0; r < N; r = r + 1) begin
                                        for (int c = 0; c < N; c = c + 1) begin
                                            work_c[r][c] <= (buf0[r][c] & buf1[r][c]) |
                                                            (buf1[r][c] & corr_c[r][c]) |
                                                            (buf0[r][c] & corr_c[r][c]);
                                        end
                                    end
                                    elem_idx <= 7'd0;
                                    state    <= ST_BOUNDS_FEED;
                                end
                            end else begin
                                for (int r = 0; r < N; r = r + 1) begin
                                    for (int c = 0; c < N; c = c + 1) begin
                                        work_c[r][c] <= corr_c[r][c];
                                    end
                                end
                                elem_idx <= 7'd0;
                                state    <= ST_BOUNDS_FEED;
                            end
                        end
                    end
                end

                ST_BOUNDS_FEED: begin
                    int r_f, c_f;
                    r_f = int'(elem_idx) / N;
                    c_f = int'(elem_idx) % N;
                    bnd_valid_in <= 1'b1;
                    bnd_data_in  <= work_c[r_f][c_f];

                    if (bnd_valid_out) begin
                        int prev_idx, r_p, c_p;
                        prev_idx = int'(elem_idx) - 1;
                        r_p = prev_idx / N;
                        c_p = prev_idx % N;
                        c_final[r_p][c_p] <= bnd_data_out;
                        if (bnd_flagged_out) bnd_tile_flagged <= 1'b1;
                    end

                    if (int'(elem_idx) == (N * N - 1)) begin
                        state <= ST_BOUNDS_DRAIN;
                    end else begin
                        elem_idx <= elem_idx + 7'd1;
                    end
                end

                ST_BOUNDS_DRAIN: begin
                    if (bnd_valid_out) begin
                        int last_idx, r_l, c_l;
                        last_idx = N * N - 1;
                        r_l = last_idx / N;
                        c_l = last_idx % N;
                        c_final[r_l][c_l] <= bnd_data_out;
                        if (bnd_flagged_out) bnd_tile_flagged <= 1'b1;
                    end
                    state <= ST_DONE;
                end

                ST_DONE: begin
                    tile_done_out     <= 1'b1;
                    done_sticky       <= 1'b1;
                    last_total_cycles <= cycle_counter;
                    state             <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule : sapu_top
