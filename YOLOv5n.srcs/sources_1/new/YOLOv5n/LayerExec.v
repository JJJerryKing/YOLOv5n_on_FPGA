/**
 * @file LayerExec.v
 * @brief 执行一条 YOLOv5n 层命令，并在 DDR 写回完成后应答 Dispatch。
 *
 * @details 特征采用 PACK=8 的有符号 INT8 布局。CBS、MaxPool 和 Upsample
 * 共用特征读取 FIFO 及结果写口。特征布局和参数基址均按 BUF 编号查表。
 * @pre DDR 读写应答保持至握手，写应答表示数据已对后续读取可见。
 * @pre 池化使用 SPPF 的 stride=1，池化和上采样均处理完整通道组。
 */
module LayerExec #(
    /**
     * @name BUF 表、参数地址表及计算精度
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
     * @name 层命令与完成信号
     * @{
     */
    input  wire         clk, rstn,
    input  wire         cmd_valid,
    output wire         cmd_ready,
    input  wire [1:0]   cmd_op,
    input  wire [6:0]   cmd_dst, skip_buf,
    input  wire [27:0]  cmd_src,
    input  wire [2:0]   cmd_kernel, cmd_stride, cmd_pad,
    input  wire [31:0]  cfg_ps_base0, cfg_ps_base1,
    output wire         exec_done,
    /** @} */

    /**
     * @name 权重 BRAM 装载
     * @{
     */
    output wire         tile_req_valid,
    input  wire         tile_req_ready,
    output wire [31:0]  tile_wt_addr, tile_bias_addr, tile_wfrac_addr,
    output wire [5:0]   tile_taps,
    output wire         tile_load_bias,
    input  wire         tile_done_valid,
    output wire         tile_done_ready,
    input  wire [255:0] tile_bias,
    input wire [63:0] tile_wfrac,
    output wire         wt_rd_en,
    output wire [5:0]   wt_rd_addr,
    input  wire [511:0] wt_rd_data,
    /** @} */

    /**
     * @name CBS 部分和读写及残差特征读取
     * @{
     */
    output wire         ps_req_valid,
    input  wire         ps_req_ready,
    output wire         ps_req_write,
    output wire [31:0]  ps_req_addr,
    output wire [319:0] ps_req_data,
    input  wire         ps_rsp_valid,
    output wire         ps_rsp_ready,
    input  wire [319:0] ps_rsp_data,
    output wire         skip_req_valid,
    input  wire         skip_req_ready,
    output wire [31:0]  skip_req_addr,
    input  wire         skip_rsp_valid,
    output wire         skip_rsp_ready,
    input  wire [63:0]  skip_rsp_data,
    /** @} */

    /**
     * @name 共用 DDR 特征读取和结果写回
     * @{
     */
    output wire         rd_req_valid,
    input  wire         rd_req_ready,
    output wire [31:0]  rd_req_addr,
    input  wire         rd_rsp_valid,
    output wire         rd_rsp_ready,
    input  wire [63:0]  rd_rsp_data,
    output wire         wr_req_valid,
    input  wire         wr_req_ready,
    output wire [31:0]  wr_req_addr,
    output wire [63:0]  wr_req_data,
    input  wire         wr_rsp_valid,
    output wire         wr_rsp_ready
    /** @} */
);

    /**
     * @name 算子编码、执行状态及池化状态
     * @{
     */
    localparam [1:0] OP_POOL = 2'd1, OP_UP2 = 2'd2, OP_HEAD = 2'd3;
    localparam [2:0] S_IDLE      = 3'd0, S_CFG     = 3'd1,
                     S_CBS_START = 3'd2, S_CBS_RUN = 3'd3,
                     S_AUX_RUN   = 3'd4, S_DONE    = 3'd5;
    localparam [1:0] P_REQ = 2'd0, P_FEED = 2'd1, P_OUT = 2'd2;
    localparam [6:0] NO_BUF = 7'd127;
    localparam integer WORD_BYTES = 8;
    /** @} */

    /**
     * @brief 锁存层命令和部分和地址，直到本层结束。
     */
    reg [2:0] state;
    reg [1:0] op;
    reg [6:0] dst, skip;
    reg [27:0] src;
    reg [2:0] kernel, stride, pad;
    reg [31:0] ps_base0, ps_base1;

    assign cmd_ready = rstn && (state == S_IDLE);
    assign exec_done = (state == S_DONE);

    always @(posedge clk) begin
        if (cmd_valid && cmd_ready) begin
            op       <= cmd_op;
            src      <= cmd_src;
            dst      <= cmd_dst;
            skip     <= skip_buf;
            kernel   <= cmd_kernel;
            stride   <= cmd_stride;
            pad      <= cmd_pad;
            ps_base0 <= cfg_ps_base0;
            ps_base1 <= cfg_ps_base1;
        end
    end

    /**
     * @brief 参数地址 ROM 和本层卷积参数基址。
     *
     * 与 BUF 描述表同索引，每项依次存权重基址和偏置基址。
     * 池化和上采样不使用卷积参数，查询条件因此排除这两种算子。
     */
    reg [95:0] param_rom [0:65];
    /** @brief 按 BUF 编号查询特征尺度，层配置期间锁存。 */
    reg [7:0] buf_frac_rom [0:65];
    initial $readmemh(BUF_FRAC_FILE, buf_frac_rom);
    reg [4:0] in_frac, out_frac;
    initial $readmemh(PARAM_MAP_FILE, param_rom);

    wire [95:0] param_entry = (dst <= 7'd65) ? param_rom[dst] : 96'd0;
    wire param_sel = rstn && (state == S_CFG) &&
                     (op != OP_POOL) && (op != OP_UP2);

    reg [31:0] wt_base, bias_base, wfrac_base;

    always @(posedge clk) begin
        if (state == S_CFG) begin
            in_frac <= buf_frac_rom[src[6:0]];
            out_frac <= buf_frac_rom[dst];
        end
        if (param_sel) begin
            wt_base   <= param_entry[95:64];
            bias_base <= param_entry[63:32];
            wfrac_base <= param_entry[31:0];
        end
    end

    /**
     * @brief BUF 描述 ROM。
     *
     * 每项依次存 AXI 基址、宽、高、有效通道数和打包字节数。
     * cmd_src 的最低 7 位是 Concat 的第一个源。
     */
    reg [111:0] buf_rom [0:65];
    initial $readmemh(BUF_META_FILE, buf_rom);

    function [111:0] buf_meta;
        input [6:0] id;
        begin
            buf_meta = (id <= 7'd65) ? buf_rom[id] : 112'd0;
        end
    endfunction

    wire [111:0] src_meta [0:3];
    wire [111:0] dst_meta  = buf_meta(dst);
    wire [111:0] skip_meta = buf_meta(skip);
    wire [15:0] in_w = src_meta[0][79:64];
    wire [15:0] in_h = src_meta[0][63:48];
    wire [15:0] out_w = dst_meta[79:64];
    wire [15:0] out_h = dst_meta[63:48];
    wire [15:0] cin = src_meta[0][47:32] + src_meta[1][47:32] +
                      src_meta[2][47:32] + src_meta[3][47:32];

    genvar seg;
    generate
        for (seg = 0; seg < 4; seg = seg + 1) begin : GEN_SRC
            assign src_meta[seg] = buf_meta(src[seg*7 +: 7]);
        end
    endgenerate

    /**
     * @brief 当前算子的读写握手。
     */
    wire cbs_run  = (state == S_CBS_RUN);
    wire aux_run  = (state == S_AUX_RUN);
    wire pool_run = aux_run && (op == OP_POOL);
    wire up_run   = aux_run && (op == OP_UP2);

    wire cbs_ready, cbs_done;
    wire cbs_x_valid, cbs_x_ready, cbs_x_rsp_ready;
    wire [31:0] cbs_x_addr;
    wire cbs_wr_valid, cbs_wr_rsp_ready;
    wire [31:0] cbs_wr_addr;
    wire [63:0] cbs_wr_data;

    wire buf_req_valid, buf_req_ready;
    wire [31:0] buf_addr;
    wire buf_valid, buf_ready;
    wire [63:0] buf_data;

    /**
     * @brief 复用一个 CBS 处理普通卷积和 Detect 卷积。
     */
    CBS #(
        .SUM_FRAC  (SUM_FRAC),
        .ROM_FILE  (SIGMOID_ROM_FILE)
    ) u_cbs (
        .clk             (clk),
        .rstn            (rstn),
        .I_data_valid    (state == S_CBS_START),
        .I_data_ready    (cbs_ready),
        .cfg_cin         (cin),
        .cfg_cout        (dst_meta[47:32]),
        .cfg_in_w        (in_w),
        .cfg_in_h        (in_h),
        .cfg_out_w       (out_w),
        .cfg_out_h       (out_h),
        .cfg_kernel_size (kernel),
        .cfg_stride      (stride),
        .cfg_padding     (pad),
        .cfg_x_base      (32'd0), ///< 特征地址由 buf_buffer 映射
        .cfg_wt_base     (wt_base),
        .cfg_bias_base   (bias_base),
        .cfg_wfrac_base (wfrac_base),
        .cfg_in_frac(in_frac),
        .cfg_out_frac(out_frac),
        .cfg_ps_base0    (ps_base0),
        .cfg_ps_base1    (ps_base1),
        .cfg_dst_base    (dst_meta[111:80]),
        .cfg_add_skip    (skip != NO_BUF),
        .cfg_bypass_silu (op == OP_HEAD),
        .cfg_skip_base   (skip_meta[111:80]),
        .layer_done      (cbs_done),
        .tile_req_valid  (tile_req_valid),
        .tile_req_ready  (tile_req_ready),
        .tile_wt_addr    (tile_wt_addr),
        .tile_bias_addr  (tile_bias_addr),
        .tile_wfrac_addr(tile_wfrac_addr),
        .tile_taps       (tile_taps),
        .tile_load_bias  (tile_load_bias),
        .tile_done_valid (tile_done_valid),
        .tile_done_ready (tile_done_ready),
        .tile_bias       (tile_bias),
        .tile_wfrac(tile_wfrac),
        .wt_rd_en        (wt_rd_en),
        .wt_rd_addr      (wt_rd_addr),
        .wt_rd_data      (wt_rd_data),
        .x_req_valid     (cbs_x_valid),
        .x_req_ready     (cbs_x_ready),
        .x_req_addr      (cbs_x_addr),
        .x_rsp_valid     (cbs_run && buf_valid),
        .x_rsp_ready     (cbs_x_rsp_ready),
        .x_rsp_data      (buf_data),
        .ps_req_valid    (ps_req_valid),
        .ps_req_ready    (ps_req_ready),
        .ps_req_write    (ps_req_write),
        .ps_req_addr     (ps_req_addr),
        .ps_req_data     (ps_req_data),
        .ps_rsp_valid    (ps_rsp_valid),
        .ps_rsp_ready    (ps_rsp_ready),
        .ps_rsp_data     (ps_rsp_data),
        .skip_req_valid  (skip_req_valid),
        .skip_req_ready  (skip_req_ready),
        .skip_req_addr   (skip_req_addr),
        .skip_rsp_valid  (skip_rsp_valid),
        .skip_rsp_ready  (skip_rsp_ready),
        .skip_rsp_data   (skip_rsp_data),
        .O_data_valid    (cbs_wr_valid),
        .O_data_ready    (cbs_run && wr_req_ready),
        .O_wr_addr       (cbs_wr_addr),
        .result_q        (cbs_wr_data),
        .wr_rsp_valid    (cbs_run && wr_rsp_valid),
        .wr_rsp_ready    (cbs_wr_rsp_ready)
    );

    /**
     * @brief 单源或四段 Concat 的 DDR 读取及响应缓存。
     */
    assign cbs_x_ready = cbs_run && buf_req_ready;

    buf_buffer u_buf (
        .clk          (clk),
        .rstn         (rstn),
        .cfg_base0    (src_meta[0][111:80]),
        .cfg_base1    (src_meta[1][111:80]),
        .cfg_base2    (src_meta[2][111:80]),
        .cfg_base3    (src_meta[3][111:80]),
        .cfg_bytes0   (src_meta[0][31:0]),
        .cfg_bytes1   (src_meta[1][31:0]),
        .cfg_bytes2   (src_meta[2][31:0]),
        .I_data_valid (buf_req_valid),
        .I_data_ready (buf_req_ready),
        .I_addr       (buf_addr),
        .ddr_req_valid(rd_req_valid),
        .ddr_req_ready(rd_req_ready),
        .ddr_req_addr (rd_req_addr),
        .ddr_rsp_valid(rd_rsp_valid),
        .ddr_rsp_ready(rd_rsp_ready),
        .ddr_rsp_data (rd_rsp_data),
        .O_data_valid (buf_valid),
        .O_data_ready (buf_ready),
        .O_data       (buf_data)
    );

    /**
     * @brief 选择写回来源。池化和上采样最多保留一笔未应答的写请求。
     */
    reg wr_pending;
    reg [31:0] wr_off;
    wire pool_valid, up_valid;
    wire [63:0] pool_data, up_data;

    assign wr_req_valid = cbs_run ? cbs_wr_valid :
                          aux_run && !wr_pending && (pool_run ? pool_valid : up_valid);
    assign wr_req_addr  = cbs_run ? cbs_wr_addr : dst_meta[111:80] + wr_off;
    assign wr_req_data  = cbs_run ? cbs_wr_data : (pool_run ? pool_data : up_data);
    assign wr_rsp_ready = cbs_run ? cbs_wr_rsp_ready : aux_run && wr_pending;

    wire aux_ack = aux_run && wr_rsp_valid && wr_rsp_ready;
    wire aux_done = aux_ack && (wr_off + WORD_BYTES == dst_meta[31:0]);

    /**
     * @brief 更新未应答标志及目标字节偏移。
     */
    always @(posedge clk) begin
        if (state == S_CFG)
            wr_pending <= 1'b0;
        else if (aux_run && wr_req_valid && wr_req_ready)
            wr_pending <= 1'b1;
        else if (aux_ack)
            wr_pending <= 1'b0;
    end

    always @(posedge clk) begin
        if (state == S_CFG)
            wr_off <= 0;
        else if (aux_ack)
            wr_off <= wr_off + WORD_BYTES; ///< 写应答后才推进目标地址
    end

    /**
     * @brief 将池化窗口坐标转换为当前组的特征读地址。
     */
    reg [1:0] pool_state;
    reg [15:0] x, y;
    reg [2:0] kx, ky;
    reg [31:0] pool_grp_off;

    wire signed [17:0] sx = $signed({1'b0, x}) +
                            $signed({1'b0, kx}) - $signed({1'b0, pad});
    wire signed [17:0] sy = $signed({1'b0, y}) +
                            $signed({1'b0, ky}) - $signed({1'b0, pad});
    wire is_pad = (sx < 0) || (sy < 0) ||
                  (sx >= $signed({1'b0, in_w})) ||
                  (sy >= $signed({1'b0, in_h}));
    wire last_tap = (kx == kernel - 1'b1) && (ky == kernel - 1'b1);
    wire pool_in_ready;
    wire pool_in_valid = pool_run &&
                         (((pool_state == P_REQ) && is_pad) ||
                          ((pool_state == P_FEED) && buf_valid));
    wire tap_fire = pool_in_valid && pool_in_ready;

    MaxPool u_pool (
        .clk           (clk),
        .rstn          (rstn),
        .data_in       (is_pad ? {8{8'h80}} : buf_data), ///< 最大池化边界填 INT8 最小值
        .I_window_first((kx == 0) && (ky == 0)),
        .I_window_last (last_tap),
        .I_data_valid  (pool_in_valid),
        .I_data_ready  (pool_in_ready),
        .result_q      (pool_data),
        .O_data_valid  (pool_valid),
        .O_data_ready  (pool_run && !wr_pending && wr_req_ready)
    );

    /**
     * @brief 等待读响应，或直接提交越界点，然后等待窗口写回。
     */
    always @(posedge clk) begin
        if (state == S_CFG) begin
            pool_state <= P_REQ;
        end else if (pool_run) begin
            case (pool_state)
                P_REQ:  if (!is_pad && buf_req_ready)
                            pool_state <= P_FEED;
                        else if (tap_fire && last_tap)
                            pool_state <= P_OUT;
                P_FEED: if (tap_fire)
                            pool_state <= last_tap ? P_OUT : P_REQ;
                P_OUT:  if (aux_ack)
                            pool_state <= P_REQ; ///< 本窗口完成后开始下一窗口
                default: pool_state <= P_REQ;
            endcase
        end
    end

    /**
     * @brief 最大池化接收窗口点时推进核内坐标。
     */
    always @(posedge clk) begin
        if (state == S_CFG) begin
            kx <= 0;
            ky <= 0;
        end else if (tap_fire) begin
            if (kx == kernel - 1'b1) begin
                kx <= 0;
                ky <= last_tap ? 0 : ky + 1'b1;
            end else begin
                kx <= kx + 1'b1;
            end
        end
    end

    /**
     * @brief 按通道组、行、列推进池化输出位置。
     */
    always @(posedge clk) begin
        if (state == S_CFG) begin
            x <= 0;
            y <= 0;
            pool_grp_off <= 0;
        end else if (pool_run && aux_ack) begin
            if (x == out_w - 1'b1) begin
                x <= 0;
                if (y == out_h - 1'b1) begin
                    y <= 0;
                    pool_grp_off <= pool_grp_off + in_w * in_h * WORD_BYTES;
                end else begin
                    y <= y + 1'b1;
                end
            end else begin
                x <= x + 1'b1;
            end
        end
    end

    /**
     * @brief 上采样顺序读源特征，按实际消耗的输入字生成行末标志。
     */
    reg [31:0] up_rd_off;
    reg [15:0] up_col;
    wire up_in_ready;
    wire up_req_valid = up_run && (up_rd_off < src_meta[0][31:0]);

    Upsample u_up (
        .clk          (clk),
        .rstn         (rstn),
        .data_in      (buf_data),
        .I_line_last  (up_col == in_w - 1'b1),
        .I_data_valid (up_run && buf_valid),
        .I_data_ready (up_in_ready),
        .result_q     (up_data),
        .O_line_last  (),
        .O_data_valid (up_valid),
        .O_data_ready (up_run && !wr_pending && wr_req_ready)
    );

    always @(posedge clk) begin
        if (state == S_CFG)
            up_rd_off <= 0;
        else if (up_req_valid && buf_req_ready)
            up_rd_off <= up_rd_off + WORD_BYTES; ///< 请求被接收后再推进
    end

    always @(posedge clk) begin
        if (state == S_CFG)
            up_col <= 0;
        else if (up_run && buf_valid && up_in_ready)
            up_col <= (up_col == in_w - 1'b1) ? 0 : up_col + 1'b1;
    end

    /**
     * @brief 将请求和响应路由到当前算子。
     */
    assign buf_req_valid = cbs_run ? cbs_x_valid :
                           pool_run ? ((pool_state == P_REQ) && !is_pad) :
                           up_req_valid;
    assign buf_addr = cbs_run ? cbs_x_addr :
                      pool_run ? pool_grp_off +
                                 ($unsigned(sy) * in_w + $unsigned(sx)) * WORD_BYTES :
                      up_rd_off;
    assign buf_ready = cbs_run ? cbs_x_rsp_ready :
                       pool_run ? ((pool_state == P_FEED) && pool_in_ready) :
                       up_run && up_in_ready;

    /**
     * @brief 选择执行路径并在最终写应答后产生单拍完成信号。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            state <= S_IDLE;
        end else begin
            case (state)
                S_IDLE:      if (cmd_valid && cmd_ready)
                                 state <= S_CFG;
                S_CFG:       if ((op == OP_POOL) || (op == OP_UP2))
                                 state <= S_AUX_RUN;
                             else
                                 state <= S_CBS_START;
                S_CBS_START: if (cbs_ready)
                                 state <= S_CBS_RUN;
                S_CBS_RUN:   if (cbs_done)
                                 state <= S_DONE;
                S_AUX_RUN:   if (aux_done)
                                 state <= S_DONE;
                S_DONE:      state <= S_IDLE; ///< 完成事件只占一个周期
                default:     state <= S_IDLE;
            endcase
        end
    end

endmodule
