/**
 * @file SiLU.v
 * @brief 带反压的单通道定点 SiLU。
 *
 * @details 输入和输出均为有符号补码。ROM 保存无符号
 * Sigmoid 系数，最高数据位可表示 1.0。
 * @pre IN_FRAC >= LUT_ADDR_FRAC，且 IN_FRAC + SIG_FRAC >= cfg_out_frac；配置在本层流水排空前保持。
 * @pre MAG_ADDR_WIDTH 在 1 到 IN_WIDTH 之间，OUT_WIDTH 不超过乘积位宽。
 * @pre ROM 文件的地址布局和系数精度与参数一致。
 */
module SiLU #(
    /**
     * @name 输入输出定点格式
     * @{
     */
    parameter integer IN_WIDTH  = 40,
    parameter integer IN_FRAC   = 14,
    parameter integer OUT_WIDTH = 8,
    /** @} */

    /**
     * @name Sigmoid ROM 格式
     * @{
     */
    parameter integer MAG_ADDR_WIDTH = 8,
    parameter integer LUT_ADDR_FRAC = 5,
    parameter integer SIG_FRAC = 15,
    parameter ROM_FILE = "sigmoid_lut.mem"
    /** @} */
)(
    input  wire                        clk,
    input  wire                        rstn,
    input  wire [4:0] cfg_out_frac, ///< 本层输出特征的小数位
    input  wire signed [IN_WIDTH-1:0]  data_in,
    input  wire                        I_data_valid,
    output wire                        I_data_ready,
    output wire signed [OUT_WIDTH-1:0] result_q,
    output reg                         O_data_valid,
    input  wire                        O_data_ready
);

    /**
     * @name 内部位宽、移位量与输出边界
     * @{
     */
    localparam integer SIG_WIDTH  = SIG_FRAC + 1;
    localparam integer PROD_WIDTH = IN_WIDTH + SIG_WIDTH + 1;
    localparam integer ADDR_SHIFT = IN_FRAC - LUT_ADDR_FRAC;
    wire signed [5:0] out_shift = IN_FRAC + SIG_FRAC - $signed({1'b0, cfg_out_frac});

    /** @} */

    /**
     * @brief 将符号和量化幅值拼成 ROM 地址。
     *
     * 幅值索引为无符号数，可处理最小负数。
     * 各半区最后一项对应超出查表范围的输入。
     */
    wire [IN_WIDTH-1:0] mag_idx =
        (data_in[IN_WIDTH-1] ? (~data_in + 1'b1) : data_in) >> ADDR_SHIFT;
    wire [MAG_ADDR_WIDTH:0] rom_addr = {
        data_in[IN_WIDTH-1],
        (mag_idx > {MAG_ADDR_WIDTH{1'b1}})
            ? {MAG_ADDR_WIDTH{1'b1}}
            : mag_idx[MAG_ADDR_WIDTH-1:0]
    }; ///< 幅值索引越界时钳位到半区末项

    /**
     * @brief 声明同步 ROM 和两级流水寄存器。
     */
    reg [SIG_WIDTH-1:0] sigmoid_rom [0:(1 << (MAG_ADDR_WIDTH+1))-1];
    initial $readmemh(ROM_FILE, sigmoid_rom);

    reg signed [IN_WIDTH-1:0]   rom_x;
    reg        [SIG_WIDTH-1:0]  rom_sig;
    reg signed [PROD_WIDTH-1:0] product;
    reg                         rom_valid;

    /**
     * @brief 更新流水有效位，并将输出反压传回输入。
     */
    wire mul_ready = !O_data_valid || O_data_ready;
    wire rom_ready = !rom_valid || mul_ready;

    assign I_data_ready = rstn && rom_ready;

    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            rom_valid    <= 1'b0;
            O_data_valid <= 1'b0;
        end else begin
            if (rom_ready)
                rom_valid <= I_data_valid;
            if (mul_ready)
                O_data_valid <= rom_valid; ///< 阻塞期间保持输出有效
        end
    end

    /**
     * @brief 第一级同步查表。
     *
     * 查表系数和对应的原始输入在同一拍锁存。
     */
    always @(posedge clk) begin
        if (I_data_valid && I_data_ready) begin
            rom_x   <= data_in;
            rom_sig <= sigmoid_rom[rom_addr]; ///< 读取近似的 Sigmoid 系数
        end
    end

    /**
     * @brief 第二级将查表系数乘回输入。
     */
    always @(posedge clk) begin
        if (rom_valid && mul_ready)
            product <= rom_x * $signed({1'b0, rom_sig}); ///< 补零后转为有符号正系数
    end

    /**
     * @brief 算术右移后饱和到下一层的定点格式。
     *
     * 输出由乘积寄存器驱动，反压期间保持稳定。
     */
    RoundShift #(.IN_WIDTH(PROD_WIDTH), .OUT_WIDTH(OUT_WIDTH)) u_output (
        .data_in(product), .shift(out_shift), .result_q(result_q)
    );

endmodule
