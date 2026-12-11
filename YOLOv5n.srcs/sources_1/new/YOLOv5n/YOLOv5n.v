/**
 * @file YOLOv5n.v
 * @brief 层级时分复用的 YOLOv5n 推理顶层。
 *
 * @details 输入握手启动一帧。最后一路 Detect 的 DDR 写回完成后，
 * O_data_valid 有效并保持至后处理接收完成事件。
 * @pre 启动前已装载 BUF0、量化权重和偏置。部分和缓冲区与特征、
 * 权重及偏置区域互不重叠。各端口与 clk 同步。
 */
module YOLOv5n #(
    /**
     * @name 缓冲区描述、参数地址表和定点配置
     * @{
     */
    parameter BUF_META_FILE       = "buf_meta.mem",
    parameter PARAM_MAP_FILE      = "addresses.mem",
    parameter BUF_FRAC_FILE = "fraction_bits.mem",
    parameter integer SUM_FRAC    = 14,
    parameter integer DATA_FRAC   = 7,
    parameter SIGMOID_ROM_FILE    = "sigmoid_lut.mem"
    /** @} */
)(
    /**
     * @name 帧启动、部分和基址及完成事件
     * @{
     */
    input  wire        clk, rstn,
    input  wire        I_data_valid,
    output wire        I_data_ready,
    input  wire [31:0] cfg_ps_base0, cfg_ps_base1,
    output wire        O_data_valid,
    input  wire        O_data_ready,
    /** @} */

    /**
     * @name 单字 DDR 适配器接口
     *
     * 一次请求传输一个 64 位字。每笔请求均须应答，写应答表示对后续读可见。
     * @{
     */
    output wire        mem_req_valid,
    input  wire        mem_req_ready,
    output wire        mem_req_write,
    output wire [31:0] mem_req_addr,
    output wire [63:0] mem_req_data,
    input  wire        mem_rsp_valid,
    output wire        mem_rsp_ready,
    input  wire [63:0] mem_rsp_data
    /** @} */
);

    /**
     * @brief 整帧复用的部分和基址。
     */
    reg [31:0] ps_base0, ps_base1;
    always @(posedge clk) begin
        if (I_data_valid && I_data_ready) begin
            ps_base0 <= cfg_ps_base0;
            ps_base1 <= cfg_ps_base1; ///< 本帧各层共用已锁存的基址
        end
    end

    /**
     * @brief 在 Dispatch 与共享层执行器之间传递层命令。
     */
    wire cmd_valid, cmd_ready, exec_done;
    wire [1:0] cmd_op;
    wire [6:0] cmd_dst, skip_buf;
    wire [27:0] cmd_src;
    wire [2:0] cmd_kernel, cmd_stride, cmd_pad;

    Dispatch u_dispatch (
        .clk          (clk),
        .rstn         (rstn),
        .I_data_valid (I_data_valid),
        .I_data_ready (I_data_ready),
        .O_data_valid (O_data_valid), ///< BUF65 写回完成后交付帧事件
        .O_data_ready (O_data_ready),
        .cmd_valid    (cmd_valid),
        .cmd_ready    (cmd_ready),
        .exec_done    (exec_done),
        .cmd_dst      (cmd_dst),
        .cmd_op       (cmd_op),
        .cmd_src      (cmd_src),
        .skip_buf     (skip_buf),
        .cmd_kernel   (cmd_kernel),
        .cmd_stride   (cmd_stride),
        .cmd_pad      (cmd_pad)
    );

    /**
     * @brief 连接唯一的层执行器及其权重、特征和写回通道。
     */
    wire tile_req_valid, tile_req_ready, tile_load_bias;
    wire tile_done_valid, tile_done_ready, wt_rd_en;
    wire [31:0] tile_wt_addr, tile_bias_addr, tile_wfrac_addr;
    wire [63:0] tile_wfrac;
    wire [5:0] tile_taps, wt_rd_addr;
    wire [255:0] tile_bias;
    wire [511:0] wt_rd_data;

    wire ps_req_valid, ps_req_ready, ps_req_write, ps_rsp_valid, ps_rsp_ready;
    wire skip_req_valid, skip_req_ready, skip_rsp_valid, skip_rsp_ready;
    wire rd_req_valid, rd_req_ready, rd_rsp_valid, rd_rsp_ready;
    wire wr_req_valid, wr_req_ready, wr_rsp_valid, wr_rsp_ready;
    wire [31:0] ps_req_addr, skip_req_addr, rd_req_addr, wr_req_addr;
    wire [319:0] ps_req_data, ps_rsp_data;
    wire [63:0] skip_rsp_data, rd_rsp_data, wr_req_data;

    LayerExec #(
        .BUF_META_FILE   (BUF_META_FILE),
        .PARAM_MAP_FILE  (PARAM_MAP_FILE),
        .BUF_FRAC_FILE(BUF_FRAC_FILE),
        .SUM_FRAC        (SUM_FRAC),
        .DATA_FRAC       (DATA_FRAC),
        .SIGMOID_ROM_FILE(SIGMOID_ROM_FILE)
    ) u_exec (
        .clk            (clk),
        .rstn           (rstn),
        .cmd_valid      (cmd_valid),
        .cmd_ready      (cmd_ready),
        .cmd_op         (cmd_op),
        .cmd_dst        (cmd_dst),
        .skip_buf       (skip_buf),
        .cmd_src        (cmd_src),
        .cmd_kernel     (cmd_kernel),
        .cmd_stride     (cmd_stride),
        .cmd_pad        (cmd_pad),
        .cfg_ps_base0   (ps_base0),
        .cfg_ps_base1   (ps_base1),
        .exec_done      (exec_done), ///< 由本层最后一笔写应答产生

        .tile_req_valid (tile_req_valid),
        .tile_req_ready (tile_req_ready),
        .tile_wt_addr   (tile_wt_addr),
        .tile_bias_addr (tile_bias_addr),
        .tile_wfrac_addr(tile_wfrac_addr),
        .tile_taps      (tile_taps),
        .tile_load_bias (tile_load_bias),
        .tile_done_valid(tile_done_valid),
        .tile_done_ready(tile_done_ready),
        .tile_bias      (tile_bias),
        .tile_wfrac(tile_wfrac),
        .wt_rd_en       (wt_rd_en),
        .wt_rd_addr     (wt_rd_addr),
        .wt_rd_data     (wt_rd_data),

        .ps_req_valid   (ps_req_valid),
        .ps_req_ready   (ps_req_ready),
        .ps_req_write   (ps_req_write),
        .ps_req_addr    (ps_req_addr),
        .ps_req_data    (ps_req_data),
        .ps_rsp_valid   (ps_rsp_valid),
        .ps_rsp_ready   (ps_rsp_ready),
        .ps_rsp_data    (ps_rsp_data),
        .skip_req_valid (skip_req_valid),
        .skip_req_ready (skip_req_ready),
        .skip_req_addr  (skip_req_addr),
        .skip_rsp_valid (skip_rsp_valid),
        .skip_rsp_ready (skip_rsp_ready),
        .skip_rsp_data  (skip_rsp_data),

        .rd_req_valid   (rd_req_valid),
        .rd_req_ready   (rd_req_ready),
        .rd_req_addr    (rd_req_addr),
        .rd_rsp_valid   (rd_rsp_valid),
        .rd_rsp_ready   (rd_rsp_ready),
        .rd_rsp_data    (rd_rsp_data),
        .wr_req_valid   (wr_req_valid),
        .wr_req_ready   (wr_req_ready),
        .wr_req_addr    (wr_req_addr),
        .wr_req_data    (wr_req_data),
        .wr_rsp_valid   (wr_rsp_valid),
        .wr_rsp_ready   (wr_rsp_ready)
    );

    /**
     * @brief 将当前权重块从 DDR 复制到 CBS 的本地缓存。
     */
    wire wt_req_valid, wt_req_ready, wt_rsp_valid, wt_rsp_ready;
    wire [31:0] wt_req_addr;
    wire [63:0] wt_rsp_data;

    weight_tile u_weight_tile (
        .clk            (clk),
        .rstn           (rstn),
        .tile_req_valid (tile_req_valid),
        .tile_req_ready (tile_req_ready),
        .tile_wt_addr   (tile_wt_addr),
        .tile_bias_addr (tile_bias_addr),
        .tile_wfrac_addr(tile_wfrac_addr),
        .tile_taps      (tile_taps),
        .tile_load_bias (tile_load_bias),
        .tile_done_valid(tile_done_valid),
        .tile_done_ready(tile_done_ready),
        .tile_bias      (tile_bias),
        .tile_wfrac(tile_wfrac),
        .wt_rd_en       (wt_rd_en),
        .wt_rd_addr     (wt_rd_addr),
        .wt_rd_data     (wt_rd_data),
        .rd_req_valid   (wt_req_valid),
        .rd_req_ready   (wt_req_ready),
        .rd_req_addr    (wt_req_addr),
        .rd_rsp_valid   (wt_rsp_valid),
        .rd_rsp_ready   (wt_rsp_ready),
        .rd_rsp_data    (wt_rsp_data)
    );

    /**
     * @brief 共用 DDR 接口。低位客户端依次为结果、部分和、残差、
     * 权重、特征，单字客户端取应答的最低 64 位。
     */
    assign {rd_rsp_data, skip_rsp_data, wt_rsp_data} =
        {3{ps_rsp_data[63:0]}};

    ddr_arbiter u_ddr (
        .clk          (clk),
        .rstn         (rstn),
        .req_valid    ({rd_req_valid, wt_req_valid, skip_req_valid, ps_req_valid, wr_req_valid}),
        .req_ready    ({rd_req_ready, wt_req_ready, skip_req_ready, ps_req_ready, wr_req_ready}),
        .req_write    ({3'b000, ps_req_write, 1'b1}),
        .req_addr     ({rd_req_addr, wt_req_addr, skip_req_addr, ps_req_addr, wr_req_addr}),
        .result_data  (wr_req_data),
        .ps_data      (ps_req_data),
        .rsp_valid    ({rd_rsp_valid, wt_rsp_valid, skip_rsp_valid, ps_rsp_valid, wr_rsp_valid}),
        .rsp_ready    ({rd_rsp_ready, wt_rsp_ready, skip_rsp_ready, ps_rsp_ready, wr_rsp_ready}),
        .rsp_data     (ps_rsp_data), ///< 部分和接收五字拼接后的完整应答
        .mem_req_valid(mem_req_valid),
        .mem_req_ready(mem_req_ready),
        .mem_req_write(mem_req_write),
        .mem_req_addr (mem_req_addr),
        .mem_req_data (mem_req_data),
        .mem_rsp_valid(mem_rsp_valid),
        .mem_rsp_ready(mem_rsp_ready),
        .mem_rsp_data (mem_rsp_data)
    );

endmodule
