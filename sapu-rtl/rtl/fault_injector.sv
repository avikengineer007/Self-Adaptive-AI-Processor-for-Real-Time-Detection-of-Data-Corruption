// Test-only Fault Injector (synthesizes away when INJECT_EN = 0).
module fault_injector #(
    parameter int INJECT_EN = 1,
    parameter int ACC_W     = sapu_pkg::ACC_W
) (
    input  logic             enable_csr,
    input  logic [4:0]       cfg_row,
    input  logic [4:0]       cfg_col,
    input  logic [7:0]       cfg_cycle,
    input  logic [1:0]       cfg_kind,
    input  logic [ACC_W-1:0] cfg_mask,
    input  logic             cfg_stream_en,
    output logic             inj_active,
    output logic [4:0]       inj_row,
    output logic [4:0]       inj_col,
    output logic [7:0]       inj_cycle,
    output logic [1:0]       inj_kind,
    output logic [ACC_W-1:0] inj_mask,
    output logic             inj_stream_en
);
    generate
        if (INJECT_EN != 0) begin : gen_inj_on
            assign inj_active    = enable_csr;
            assign inj_row       = cfg_row;
            assign inj_col       = cfg_col;
            assign inj_cycle     = cfg_cycle;
            assign inj_kind      = cfg_kind;
            assign inj_mask      = cfg_mask;
            assign inj_stream_en = cfg_stream_en;
        end else begin : gen_inj_off
            assign inj_active    = 1'b0;
            assign inj_row       = '0;
            assign inj_col       = '0;
            assign inj_cycle     = '0;
            assign inj_kind      = '0;
            assign inj_mask      = '0;
            assign inj_stream_en = 1'b0;
        end
    endgenerate

endmodule : fault_injector
