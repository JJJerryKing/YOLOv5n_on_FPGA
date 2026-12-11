/**
 * @file Upsample.v
 * @brief 多通道 2 倍最近邻上采样。
 *
 * @details 每次握手传输同一空间位置的 LANES 路特征。
 * 每个像素沿 x 方向输出两次，每条源行沿 y 方向输出两遍。
 * @pre 每条输入行包含 1 到 MAX_LINE_WIDTH 个像素。
 * I_line_last 随源行最后一个像素一起握手。
 */
module Upsample #(
    /**
     * @name 数据打包与行缓存容量
     * @{
     */
    parameter integer LANES          = 8,
    parameter integer DATA_WIDTH     = 8,
    parameter integer MAX_LINE_WIDTH = 40
    /** @} */
)(
    /**
     * @name 输入像素及行末标志
     * @{
     */
    input  wire                         clk, rstn,
    input  wire [LANES*DATA_WIDTH-1:0]  data_in,
    input  wire                         I_line_last,
    input  wire                         I_data_valid,
    output wire                         I_data_ready,
    /** @} */

    /**
     * @name 输出像素及行末标志
     * @{
     */
    output reg  [LANES*DATA_WIDTH-1:0]  result_q,
    output wire                         O_line_last,
    output wire                         O_data_valid,
    input  wire                         O_data_ready
    /** @} */
);

    /**
     * @brief 编译期向上取整的二进制对数，兼容 Vivado 2017.4 Verilog。
     */
    function integer ceil_log2;
        input integer n;
        integer remaining;
        begin
            ceil_log2 = 0;
            for (remaining = n - 1; remaining > 0; remaining = remaining >> 1)
                ceil_log2 = ceil_log2 + 1;
        end
    endfunction

    /**
     * @name 行缓存地址位宽
     * @{
     */
    localparam integer COL_WIDTH =
        (MAX_LINE_WIDTH <= 1) ? 1 : ceil_log2(MAX_LINE_WIDTH);
    /** @} */

    /**
     * @name 行调度状态
     * @{
     */
    localparam [1:0] S_LOAD  = 2'd0,
                     S_PRIME = 2'd1,
                     S_EMIT  = 2'd2;
    /** @} */

    /**
     * @brief 当前列及重复输出进度。
     *
     * dup_x 表示当前像素的第二次输出，dup_y 表示当前行的第二遍。
     */
    reg [1:0] state;
    reg [COL_WIDTH-1:0] col, end_col;
    reg dup_x, dup_y;

    wire last_col = (col == end_col);

    assign I_data_ready = rstn && (state == S_LOAD);
    assign O_data_valid = (state == S_EMIT);
    assign O_line_last  = O_data_valid && dup_x && last_col; ///< 标记每条输出行的末点

    wire in_fire  = I_data_valid && I_data_ready;
    wire out_fire = O_data_valid && O_data_ready;

    /**
     * @brief 写入源行并同步预读下一像素。
     *
     * 首次输出前读取第 0 列。第二次交付当前像素时预读下一列，
     * 第一遍行末回读第 0 列，供第二遍紧接着输出。
     */
    reg [LANES*DATA_WIDTH-1:0] line_mem [0:MAX_LINE_WIDTH-1];

    wire [COL_WIDTH-1:0] mem_addr =
        (state == S_LOAD) ? col :
        ((state == S_PRIME) || last_col) ? {COL_WIDTH{1'b0}} :
        col + 1'b1;

    always @(posedge clk) begin
        if (in_fire)
            line_mem[mem_addr] <= data_in;
        else if ((state == S_PRIME) ||
                 (out_fire && dup_x && !(last_col && dup_y)))
            result_q <= line_mem[mem_addr]; ///< 输出反压期间保留当前像素
    end

    /**
     * @brief 接收源行末点时记录其列号。
     */
    always @(posedge clk) begin
        if (in_fire && I_line_last)
            end_col <= col;
    end

    /**
     * @brief 在输入握手或第二次输出握手时推进列号。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn)
            col <= 0;
        else if (in_fire)
            col <= I_line_last ? 0 : col + 1'b1;
        else if (out_fire && dup_x)
            col <= last_col ? 0 : col + 1'b1; ///< 行末回到第 0 列
    end

    /**
     * @brief 在输出握手时更新水平与垂直重复标志。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            dup_x <= 1'b0;
            dup_y <= 1'b0;
        end else if (out_fire) begin
            dup_x <= ~dup_x;
            if (dup_x && last_col)
                dup_y <= ~dup_y; ///< 每条输出行交付后切换遍数
        end
    end

    /**
     * @brief 调度行装载、同步预读和两遍输出。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            state <= S_LOAD;
        end else begin
            case (state)
                S_LOAD:  if (in_fire && I_line_last)
                             state <= S_PRIME;
                S_PRIME: state <= S_EMIT;
                S_EMIT:  if (out_fire && O_line_last && dup_y)
                             state <= S_LOAD; ///< 两遍交付后再接收下一条源行
                default: state <= S_LOAD;
            endcase
        end
    end

endmodule
