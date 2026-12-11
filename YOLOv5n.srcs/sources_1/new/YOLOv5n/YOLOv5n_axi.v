/**
 * @file YOLOv5n_axi.v
 * @brief 带参数地址表和 AXI DDR 接口的整帧推理顶层。
 *
 * @pre 输入图和参数已写入 DDR，PS 缓存已清理。三个初始化文件已加入工程。
 * @pre 使用同一个 AXI 时钟及已同步释放的 rstn。axi_error 有效后由外部复位恢复。
 */
module YOLOv5n_axi #(
    /**
     * @name 参数文件和计算尺度
     * @{
     */
    parameter BUF_META_FILE = "buf_meta.mem",
    parameter PARAM_MAP_FILE = "addresses.mem",
    parameter BUF_FRAC_FILE = "fraction_bits.mem",
    parameter SIGMOID_ROM_FILE = "sigmoid_lut.mem",
    parameter integer SUM_FRAC = 14,
    parameter integer DATA_FRAC = 7,
    /** @} */
    /**
     * @name 当前 DDR 地址布局中的部分和预留区
     * @{
     */
    parameter [31:0] PS_BASE0 = 32'h11200000,
    parameter [31:0] PS_BASE1 = 32'h11600000
    /** @} */
)(
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME clk, ASSOCIATED_BUSIF m_axi, ASSOCIATED_RESET rstn, FREQ_HZ 50000000" *)
    input wire clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rstn RST" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME rstn, POLARITY ACTIVE_LOW" *)
    input wire rstn,
    input wire I_data_valid,
    output wire I_data_ready,
    output wire O_data_valid,
    input wire O_data_ready,
    output wire axi_error,
    /**
     * @name 单字 64 位 AXI 主接口
     * @{
     */
    output wire [31:0] m_axi_awaddr,
    output wire [7:0] m_axi_awlen,
    output wire [2:0] m_axi_awsize,
    output wire [1:0] m_axi_awburst,
    output wire [3:0] m_axi_awcache,
    output wire [2:0] m_axi_awprot,
    output wire  m_axi_awvalid,
    input wire  m_axi_awready,
    output wire [63:0] m_axi_wdata,
    output wire [7:0] m_axi_wstrb,
    output wire  m_axi_wlast,
    output wire  m_axi_wvalid,
    input wire  m_axi_wready,
    input wire [1:0] m_axi_bresp,
    input wire  m_axi_bvalid,
    output wire  m_axi_bready,
    output wire [31:0] m_axi_araddr,
    output wire [7:0] m_axi_arlen,
    output wire [2:0] m_axi_arsize,
    output wire [1:0] m_axi_arburst,
    output wire [3:0] m_axi_arcache,
    output wire [2:0] m_axi_arprot,
    output wire  m_axi_arvalid,
    input wire  m_axi_arready,
    input wire [63:0] m_axi_rdata,
    input wire [1:0] m_axi_rresp,
    input wire  m_axi_rlast,
    input wire  m_axi_rvalid,
    output wire  m_axi_rready
    /** @} */
);
    /**
     * @brief 内存事务连线。
     */
    wire mem_req_valid, mem_req_ready, mem_req_write;
    wire [31:0] mem_req_addr;
    wire [63:0] mem_req_data, mem_rsp_data;
    wire mem_rsp_valid, mem_rsp_ready;
    wire core_ready, core_done;
    wire core_rstn = rstn && !axi_error;

    assign I_data_ready = core_ready && !axi_error;
    assign O_data_valid = core_done && !axi_error;

    /**
     * @brief 保留原推理核心，接入参数地址表和内存适配器。
     */
    YOLOv5n #(
        .BUF_META_FILE(BUF_META_FILE),
        .PARAM_MAP_FILE(PARAM_MAP_FILE),
        .BUF_FRAC_FILE(BUF_FRAC_FILE),
        .SUM_FRAC(SUM_FRAC),
        .DATA_FRAC(DATA_FRAC),
        .SIGMOID_ROM_FILE(SIGMOID_ROM_FILE)
    ) u_core (
        .clk(clk),
        .rstn(core_rstn),
        .I_data_valid(I_data_valid && !axi_error),
        .I_data_ready(core_ready),
        .cfg_ps_base0(PS_BASE0),
        .cfg_ps_base1(PS_BASE1),
        .O_data_valid(core_done),
        .O_data_ready(O_data_ready),
        .mem_req_valid(mem_req_valid),
        .mem_req_ready(mem_req_ready),
        .mem_req_write(mem_req_write),
        .mem_req_addr(mem_req_addr),
        .mem_req_data(mem_req_data),
        .mem_rsp_valid(mem_rsp_valid),
        .mem_rsp_ready(mem_rsp_ready),
        .mem_rsp_data(mem_rsp_data)
    );

    /**
     * @brief AXI 主接口在收到 B/R 应答后才完成内存事务。
     */
    ddr_axi_master u_axi (
        .clk(clk),
        .rstn(rstn),
        .mem_req_valid(mem_req_valid),
        .mem_req_ready(mem_req_ready),
        .mem_req_write(mem_req_write),
        .mem_req_addr(mem_req_addr),
        .mem_req_data(mem_req_data),
        .mem_rsp_valid(mem_rsp_valid),
        .mem_rsp_ready(mem_rsp_ready),
        .mem_rsp_data(mem_rsp_data),
        .axi_error(axi_error),
        .m_axi_awaddr(m_axi_awaddr),
        .m_axi_awlen(m_axi_awlen),
        .m_axi_awsize(m_axi_awsize),
        .m_axi_awburst(m_axi_awburst),
        .m_axi_awcache(m_axi_awcache),
        .m_axi_awprot(m_axi_awprot),
        .m_axi_awvalid(m_axi_awvalid),
        .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata),
        .m_axi_wstrb(m_axi_wstrb),
        .m_axi_wlast(m_axi_wlast),
        .m_axi_wvalid(m_axi_wvalid),
        .m_axi_wready(m_axi_wready),
        .m_axi_bresp(m_axi_bresp),
        .m_axi_bvalid(m_axi_bvalid),
        .m_axi_bready(m_axi_bready),
        .m_axi_araddr(m_axi_araddr),
        .m_axi_arlen(m_axi_arlen),
        .m_axi_arsize(m_axi_arsize),
        .m_axi_arburst(m_axi_arburst),
        .m_axi_arcache(m_axi_arcache),
        .m_axi_arprot(m_axi_arprot),
        .m_axi_arvalid(m_axi_arvalid),
        .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata),
        .m_axi_rresp(m_axi_rresp),
        .m_axi_rlast(m_axi_rlast),
        .m_axi_rvalid(m_axi_rvalid),
        .m_axi_rready(m_axi_rready)
    );
endmodule
