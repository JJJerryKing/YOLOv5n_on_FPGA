/**
 * @file mac.v
 * @brief 累加一个输入通道组在方形卷积核上的点积。
 *
 * @details 每个输入事务对应一个卷积核位置，包含 INPUT_NUM 路有符号
 * 数据及权重。每接收 K*K 个点积，产生一个输出通道、一个输出位置的部分和。
 * @pre kernel_size 大于零，同一层内保持不变，最后一个部分和完成输出握手后方可切换。
 */
module mac #(
    /**
     * @name 通道并行度与输入位宽
     * @{
     */
    parameter integer INPUT_NUM    = 8,
    parameter integer DATA_WIDTH   = 8,
    parameter integer WEIGHT_WIDTH = 8,
    /** @} */

    /**
     * @name 卷积核配置与部分和位宽
     * @{
     */
    parameter integer K_WIDTH   = 3,
    parameter integer MAC_WIDTH = DATA_WIDTH + WEIGHT_WIDTH
                                + ceil_log2(INPUT_NUM) + 2*K_WIDTH
    /** @} */
)(
    input  wire                              clk,
    input  wire                              rstn,
    input  wire [K_WIDTH-1:0]                kernel_size, ///< 运行时配置的方形卷积核边长

    input  wire [INPUT_NUM*DATA_WIDTH-1:0]   data_in,
    input  wire [INPUT_NUM*WEIGHT_WIDTH-1:0] weight_in,
    input  wire                              I_data_valid,
    output wire                              I_data_ready,

    output reg signed [MAC_WIDTH-1:0]        result_q,
    output reg                               O_data_valid,
    input  wire                              O_data_ready
);

    /**
     * @brief 向上取整的二进制对数，用于编译期位宽计算。
     * @param n 正整数并行度。
     */
    function integer ceil_log2;
        input integer n;
        integer remaining;
        begin
            ceil_log2 = 0;
            for (remaining = n - 1; remaining > 0; remaining = remaining >> 1)
                ceil_log2 = ceil_log2 + 1; ///< 统计 n-1 的有效位数
        end
    endfunction

    /**
     * @brief 通道组点积位宽。
     */
    localparam integer DOT_WIDTH = DATA_WIDTH + WEIGHT_WIDTH
                                 + ceil_log2(INPUT_NUM);

    /**
     * @brief 卷积核面积与当前位置计数。
     */
    wire [2*K_WIDTH-1:0] kernel_area;
    reg  [2*K_WIDTH-1:0] tap_idx;
    wire                 last_tap;

    assign kernel_area = kernel_size * kernel_size;     ///< 保留 K*K 的完整位宽
    assign last_tap    = (tap_idx == kernel_area - 1'b1); ///< 最后一个卷积核位置

    /**
     * @brief 点积流水线及输出反压。
     *
     * result_q 同时保存累加中间值和待输出结果。
     */
    wire signed [DOT_WIDTH-1:0] dot_q;
    wire                        dot_valid;
    wire                        dot_ready;

    assign dot_ready = !O_data_valid || O_data_ready; ///< 可同时取走旧结果并接收新点积

    acc #(
        .INPUT_NUM    (INPUT_NUM),
        .DATA_WIDTH   (DATA_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .ACC_WIDTH    (DOT_WIDTH)
    ) u_acc (
        .clk          (clk),
        .rstn         (rstn),
        .data_in      (data_in),
        .weight_in    (weight_in),
        .I_data_valid (I_data_valid),
        .I_data_ready (I_data_ready),
        .result_q     (dot_q),
        .O_data_valid (dot_valid),
        .O_data_ready (dot_ready)
    );

    /**
     * @brief 点积累加与位置推进。
     *
     * 两个寄存器只在点积握手时更新。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            result_q <= 0;
            tap_idx  <= 0;
        end else if (dot_valid && dot_ready) begin
            if (tap_idx == 0)
                result_q <= dot_q;            ///< 首项覆盖旧值并自动符号扩展
            else
                result_q <= result_q + dot_q; ///< 有符号点积累加

            if (last_tap)
                tap_idx <= 0;                 ///< 下一点积属于新的部分和
            else
                tap_idx <= tap_idx + 1'b1;
        end
    end

    /**
     * @brief 输出有效标志。
     *
     * 最后一次累加时置位，下游反压时保持。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn)
            O_data_valid <= 1'b0;
        else if (dot_ready)
            O_data_valid <= dot_valid && last_tap; ///< 标记完整的部分和
    end

endmodule
