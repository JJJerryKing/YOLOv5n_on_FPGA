/**
 * @file Requant.v
 * @brief 最近偶数舍入、饱和和带反压的重定标寄存级。
 */
module RoundShift #(
    /** @name 数值位宽
     * @{
     */
    parameter integer IN_WIDTH = 40,
    parameter integer OUT_WIDTH = 40
    /** @} */
)(
    input wire signed [IN_WIDTH-1:0] data_in,
    input wire signed [5:0] shift, ///< 正值右移，负值左移；合法范围 -15..31
    output reg signed [OUT_WIDTH-1:0] result_q
);
    /**
     * @brief 扩展后取幅值，保留左移及最小负数的有效位。
     */
    localparam integer EXT_WIDTH = IN_WIDTH + 16;
    localparam signed [OUT_WIDTH-1:0] OUT_MAX = {1'b0, {(OUT_WIDTH-1){1'b1}}};
    localparam signed [OUT_WIDTH-1:0] OUT_MIN = {1'b1, {(OUT_WIDTH-1){1'b0}}};
    wire signed [EXT_WIDTH-1:0] extended = {{16{data_in[IN_WIDTH-1]}}, data_in};
    wire [EXT_WIDTH-1:0] magnitude = data_in[IN_WIDTH-1] ? -extended : extended;
    reg [EXT_WIDTH-1:0] rounded, remainder, half;
    reg signed [EXT_WIDTH-1:0] scaled;

    /**
     * @brief 对幅值进行最近偶数舍入，恢复符号后比较完整结果。
     */
    always @* begin
        rounded = magnitude;
        remainder = 0;
        half = 0;
        if (shift > 0) begin
            rounded = magnitude >> shift;
            half = {{(EXT_WIDTH-1){1'b0}}, 1'b1} << (shift - 1'b1);
            remainder = magnitude & ((half << 1) - 1'b1);
            if ((remainder > half) || ((remainder == half) && rounded[0]))
                rounded = rounded + 1'b1; ///< 恰好半整数时使结果最低位为偶数
        end else if (shift < 0) begin
            rounded = magnitude << (-shift);
        end
        scaled = data_in[IN_WIDTH-1] ? -$signed(rounded) : $signed(rounded);
        if (scaled > OUT_MAX)
            result_q = OUT_MAX;
        else if (scaled < OUT_MIN)
            result_q = OUT_MIN;
        else
            result_q = scaled[OUT_WIDTH-1:0];
    end
endmodule

/**
 * @brief 一项弹性寄存器，阻塞时保持重定标结果。
 * @pre 层控制器保证 shift 在对应输入握手时有效。
 */
module Requant #(
    /** @name 数据位宽
     * @{
     */
    parameter integer IN_WIDTH = 40,
    parameter integer OUT_WIDTH = 40
    /** @} */
)(
    input wire clk, rstn,
    input wire signed [IN_WIDTH-1:0] data_in,
    input wire signed [5:0] shift,
    input wire I_data_valid,
    output wire I_data_ready,
    output reg signed [OUT_WIDTH-1:0] result_q,
    output reg O_data_valid,
    input wire O_data_ready
);
    wire signed [OUT_WIDTH-1:0] rounded;
    RoundShift #(.IN_WIDTH(IN_WIDTH), .OUT_WIDTH(OUT_WIDTH)) u_round (
        .data_in(data_in), .shift(shift), .result_q(rounded)
    );
    assign I_data_ready = rstn && (!O_data_valid || O_data_ready);

    /** @brief 仅在可推进时更新有效位。 */
    always @(posedge clk or negedge rstn) begin
        if (!rstn)
            O_data_valid <= 1'b0;
        else if (I_data_ready)
            O_data_valid <= I_data_valid;
    end

    /** @brief 输入握手时保存数值，反压期间保持。 */
    always @(posedge clk) begin
        if (I_data_valid && I_data_ready)
            result_q <= rounded;
    end
endmodule
