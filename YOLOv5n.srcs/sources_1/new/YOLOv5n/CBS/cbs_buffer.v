/**
 * @file cbs_writeback.v
 * @brief 双项 FIFO、可选残差加法及 DDR 写回。
 *
 * @details 输入和 DDR 写请求均按通道组、行、列的顺序传输。
 * 一个写应答确认对应写入已对后续 DDR 读请求可见。
 * @pre 层配置在 FIFO 空闲时提交。残差两路采用相同定点尺度和打包布局。
 */
module cbs_writeback #(
    /**
     * @name 特征打包与地址位宽
     * @{
     */
    parameter integer LANES      = 8,
    parameter integer DATA_WIDTH = 8,
    parameter integer ADDR_WIDTH = 32
    /** @} */
)(
    /**
     * @name 层配置与激活数据
     * @{
     */
    input  wire                         clk, rstn,
    input  wire                         layer_start,
    input  wire                         cfg_add_skip,
    input  wire [ADDR_WIDTH-1:0]        cfg_dst_base, cfg_skip_base,
    output reg                          busy,
    output wire                         layer_done,
    input  wire                         I_data_valid,
    output wire                         I_data_ready,
    input  wire [LANES*DATA_WIDTH-1:0]  I_data,
    input  wire [LANES-1:0]             I_keep,
    input  wire                         I_last,
    /** @} */

    /**
     * @name DDR 跳连读取及结果写入
     * @{
     */
    output wire                         skip_req_valid,
    input  wire                         skip_req_ready,
    output wire [ADDR_WIDTH-1:0]        skip_req_addr,
    input  wire                         skip_rsp_valid,
    output wire                         skip_rsp_ready,
    input  wire [LANES*DATA_WIDTH-1:0]  skip_rsp_data,
    output wire                         O_data_valid,
    input  wire                         O_data_ready,
    output wire [ADDR_WIDTH-1:0]        O_addr,
    output wire [LANES*DATA_WIDTH-1:0]  O_data,
    input  wire                         wr_rsp_valid,
    output wire                         wr_rsp_ready
    /** @} */
);

    /**
     * @name FIFO 条目格式与饱和边界
     * @{
     */
    localparam integer WORD_WIDTH  = LANES * DATA_WIDTH;
    localparam integer WORD_BYTES  = (WORD_WIDTH + 7) / 8;
    localparam integer ENTRY_WIDTH = 1 + ADDR_WIDTH + LANES + WORD_WIDTH;
    localparam signed [DATA_WIDTH-1:0] DATA_MAX =
        {1'b0, {(DATA_WIDTH-1){1'b1}}};
    localparam signed [DATA_WIDTH-1:0] DATA_MIN =
        {1'b1, {(DATA_WIDTH-1){1'b0}}};
    /** @} */

    /**
     * @name FIFO 队首的 DDR 状态
     * @{
     */
    localparam [1:0] S_HEAD      = 2'd0,
                     S_SKIP_WAIT = 2'd1,
                     S_WRITE     = 2'd2,
                     S_WRITE_ACK = 2'd3;
    /** @} */

    /**
     * @brief 为当前层锁存写入和跳连配置。
     */
    reg add_skip;
    reg [ADDR_WIDTH-1:0] dst_base, skip_base;

    always @(posedge clk) begin
        if (layer_start) begin
            add_skip  <= cfg_add_skip;
            dst_base  <= cfg_dst_base;
            skip_base <= cfg_skip_base;
        end
    end

    /**
     * @brief 访问队首并生成 DDR 握手。
     *
     * 写入和跳连读取使用同一字节偏移，队首保持到写应答。
     */
    reg [1:0] state, count;
    reg wr_ptr, rd_ptr;
    reg [ADDR_WIDTH-1:0] offset;
    reg [ENTRY_WIDTH-1:0] fifo [0:1];

    wire head_last;
    wire [ADDR_WIDTH-1:0] head_offset;
    wire [LANES-1:0] head_keep;
    wire [WORD_WIDTH-1:0] head_data;

    assign {head_last, head_offset, head_keep, head_data} = fifo[rd_ptr];
    assign I_data_ready = busy && (count != 2'd2);
    assign skip_req_valid = (state == S_HEAD) && (count != 0) && add_skip;
    assign skip_req_addr  = skip_base + head_offset;
    assign skip_rsp_ready = (state == S_SKIP_WAIT);
    assign O_data_valid = ((state == S_HEAD) && (count != 0) && !add_skip) ||
                          (state == S_WRITE);
    assign O_addr       = dst_base + head_offset;
    assign wr_rsp_ready = (state == S_WRITE_ACK);

    wire push = I_data_valid && I_data_ready;
    wire pop  = wr_rsp_valid && wr_rsp_ready;

    assign layer_done = pop && head_last; ///< 该层最后一个写应答

    /**
     * @brief 管理层占用和 FIFO 进度。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn)
            busy <= 1'b0;
        else if (layer_start)
            busy <= 1'b1;
        else if (layer_done)
            busy <= 1'b0;
    end

    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            wr_ptr <= 1'b0;
            rd_ptr <= 1'b0;
            count  <= 2'd0;
        end else begin
            if (push)
                wr_ptr <= ~wr_ptr;
            if (pop)
                rd_ptr <= ~rd_ptr;

            case ({push, pop})
                2'b10: count <= count + 1'b1;
                2'b01: count <= count - 1'b1;
                default: count <= count;
            endcase
        end
    end

    /**
     * @brief 顺序分配地址偏移并锁存入队数据。
     */
    always @(posedge clk) begin
        if (layer_start)
            offset <= 0;
        else if (push)
            offset <= offset + WORD_BYTES;
    end

    always @(posedge clk) begin
        if (push)
            fifo[wr_ptr] <= {I_last, offset, I_keep, I_data}; ///< 层末随结果入队
    end

    /**
     * @brief 有符号饱和加法。
     */
    function [DATA_WIDTH-1:0] sat_add;
        input signed [DATA_WIDTH-1:0] a, b;
        reg signed [DATA_WIDTH:0] sum;
        begin
            sum = a + b; ///< 扩展一位，保留有符号溢出
            if (sum > DATA_MAX)
                sat_add = DATA_MAX;
            else if (sum < DATA_MIN)
                sat_add = DATA_MIN;
            else
                sat_add = sum[DATA_WIDTH-1:0];
        end
    endfunction

    /**
     * @brief 收到跳连数据后锁存各路加法结果。
     */
    reg [WORD_WIDTH-1:0] sum_q;
    integer lane;
    always @(posedge clk) begin
        if (skip_rsp_valid && skip_rsp_ready) begin
            for (lane = 0; lane < LANES; lane = lane + 1)
                sum_q[lane*DATA_WIDTH +: DATA_WIDTH] <= sat_add(
                    $signed(head_data[lane*DATA_WIDTH +: DATA_WIDTH]),
                    $signed(skip_rsp_data[lane*DATA_WIDTH +: DATA_WIDTH])
                );
        end
    end

    /**
     * @brief 选择写入的数据并清零尾组填充通道。
     */
    genvar out_lane;
    generate
        for (out_lane = 0; out_lane < LANES; out_lane = out_lane + 1)
        begin : GEN_WRITE_DATA
            assign O_data[out_lane*DATA_WIDTH +: DATA_WIDTH] =
                !head_keep[out_lane] ? {DATA_WIDTH{1'b0}} :
                add_skip ? sum_q[out_lane*DATA_WIDTH +: DATA_WIDTH] :
                           head_data[out_lane*DATA_WIDTH +: DATA_WIDTH];
        end
    endgenerate

    /**
     * @brief 调度队首，等写应答后才开始处理下一项。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            state <= S_HEAD;
        end else begin
            case (state)
                S_HEAD: begin
                    if (skip_req_valid && skip_req_ready)
                        state <= S_SKIP_WAIT;
                    else if (O_data_valid && O_data_ready)
                        state <= S_WRITE_ACK;
                end
                S_SKIP_WAIT: if (skip_rsp_valid)
                                 state <= S_WRITE;
                S_WRITE:     if (O_data_ready)
                                 state <= S_WRITE_ACK;
                S_WRITE_ACK: if (pop)
                                 state <= S_HEAD; ///< DDR 提交后释放队首
                default:     state <= S_HEAD;
            endcase
        end
    end

endmodule
