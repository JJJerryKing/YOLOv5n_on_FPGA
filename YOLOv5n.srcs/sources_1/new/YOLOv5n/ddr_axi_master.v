/**
 * @file ddr_axi_master.v
 * @brief 单笔 64 位内存请求到 AXI4 主接口。
 *
 * @details AW 和 W 独立握手，读写响应经寄存后交付内存客户端。
 * @pre 地址按 8 字节对齐，AXI 与客户端采用同一时钟。
 * @pre 外部复位必须同时复位 AXI 互连及主接口，复位前排空旧事务。
 */
module ddr_axi_master (
    input  wire        clk, rstn,
    /**
     * @name 内存客户端及粘滞错误
     * @{
     */
    input  wire        mem_req_valid,
    output wire        mem_req_ready,
    input  wire        mem_req_write,
    input  wire [31:0] mem_req_addr,
    input  wire [63:0] mem_req_data,
    output wire        mem_rsp_valid,
    input  wire        mem_rsp_ready,
    output reg  [63:0] mem_rsp_data,
    output reg         axi_error,
    /** @} */
    /**
     * @name AXI 写地址、写数据和写响应
     * @{
     */
    output reg  [31:0] m_axi_awaddr,
    output wire [7:0]  m_axi_awlen,
    output wire [2:0]  m_axi_awsize,
    output wire [1:0]  m_axi_awburst,
    output wire [3:0]  m_axi_awcache,
    output wire [2:0]  m_axi_awprot,
    output reg         m_axi_awvalid,
    input  wire        m_axi_awready,
    output reg  [63:0] m_axi_wdata,
    output wire [7:0]  m_axi_wstrb,
    output wire        m_axi_wlast,
    output reg         m_axi_wvalid,
    input  wire        m_axi_wready,
    input  wire [1:0]  m_axi_bresp,
    input  wire        m_axi_bvalid,
    output wire        m_axi_bready,
    /** @} */
    /**
     * @name AXI 读地址和读响应
     * @{
     */
    output reg  [31:0] m_axi_araddr,
    output wire [7:0]  m_axi_arlen,
    output wire [2:0]  m_axi_arsize,
    output wire [1:0]  m_axi_arburst,
    output wire [3:0]  m_axi_arcache,
    output wire [2:0]  m_axi_arprot,
    output reg         m_axi_arvalid,
    input  wire        m_axi_arready,
    input  wire [63:0] m_axi_rdata,
    input  wire [1:0]  m_axi_rresp,
    input  wire        m_axi_rlast,
    input  wire        m_axi_rvalid,
    output wire        m_axi_rready
    /** @} */
);
    /**
     * @name 单事务执行状态
     * @{
     */
    localparam [2:0] S_IDLE = 0, S_WRITE = 1, S_READ = 2,
                     S_REPLY = 3, S_ERROR = 4;
    /** @} */
    reg [2:0] state;

    /**
     * @brief 固定单字传输属性。采用非缓存访问，由外部维护 PS 缓存。
     */
    assign m_axi_awlen = 0;
    assign m_axi_arlen = 0;
    assign m_axi_awsize = 3'd3;
    assign m_axi_arsize = 3'd3;
    assign m_axi_awburst = 2'b01;
    assign m_axi_arburst = 2'b01;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_arcache = 4'b0011;
    assign m_axi_awprot = 0;
    assign m_axi_arprot = 0;
    assign m_axi_wstrb = 8'hFF;
    assign m_axi_wlast = 1'b1;

    assign mem_req_ready = rstn && (state == S_IDLE);
    assign mem_rsp_valid = (state == S_REPLY);
    assign m_axi_bready = (state == S_WRITE) && !m_axi_awvalid && !m_axi_wvalid;
    assign m_axi_rready = (state == S_READ) && !m_axi_arvalid;

    wire accept = mem_req_valid && mem_req_ready;
    wire write_ack = m_axi_bvalid && m_axi_bready;
    wire read_ack = m_axi_rvalid && m_axi_rready;
    wire fault = (accept && (mem_req_addr[2:0] != 0)) ||
                 (write_ack && (m_axi_bresp != 0)) ||
                 (read_ack && ((m_axi_rresp != 0) || !m_axi_rlast));

    /**
     * @brief 锁存请求载荷，AXI 各地址和写数据停顿期间保持。
     */
    always @(posedge clk) begin
        if (accept) begin
            m_axi_awaddr <= mem_req_addr;
            m_axi_araddr <= mem_req_addr;
            m_axi_wdata  <= mem_req_data;
        end
    end

    /**
     * @brief 独立维护 AW、W、AR 的有效标志。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            m_axi_awvalid <= 0;
            m_axi_wvalid  <= 0;
            m_axi_arvalid <= 0;
        end else if (accept) begin
            m_axi_awvalid <= mem_req_write && (mem_req_addr[2:0] == 0);
            m_axi_wvalid  <= mem_req_write && (mem_req_addr[2:0] == 0);
            m_axi_arvalid <= !mem_req_write && (mem_req_addr[2:0] == 0);
        end else begin
            if (m_axi_awready) m_axi_awvalid <= 0;
            if (m_axi_wready)  m_axi_wvalid  <= 0;
            if (m_axi_arready) m_axi_arvalid <= 0;
        end
    end

    /**
     * @brief 返回读数据，写应答返回零载荷。
     */
    always @(posedge clk) begin
        if (read_ack)
            mem_rsp_data <= m_axi_rdata;
        else if (write_ack)
            mem_rsp_data <= 0;
    end

    /**
     * @brief 错误保持到外部复位，阻止失败事务被当作成功完成。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn)
            axi_error <= 0;
        else if (fault)
            axi_error <= 1;
    end

    /**
     * @brief 等 AXI 响应后才提交客户端应答。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn)
            state <= S_IDLE;
        else if (fault)
            state <= S_ERROR;
        else case (state)
            S_IDLE:  if (accept) state <= mem_req_write ? S_WRITE : S_READ;
            S_WRITE: if (write_ack) state <= S_REPLY;
            S_READ:  if (read_ack) state <= S_REPLY;
            S_REPLY: if (mem_rsp_ready) state <= S_IDLE;
            S_ERROR: state <= S_ERROR;
            default: state <= S_IDLE;
        endcase
    end
endmodule
