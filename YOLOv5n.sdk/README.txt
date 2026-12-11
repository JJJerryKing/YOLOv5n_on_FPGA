YOLOv5n PS TCP application — SDK 2017.4 / standalone / lwIP raw API
================================================================

来源
----
基于 JJJerryKing/LeNet5-on-AX7020 的 v1.2 标签：
https://github.com/JJJerryKing/LeNet5-on-AX7020/tree/v1.2/LeNet5.sdk/PS_Ethernet/src
platform.c、platform.h、platform_config.h、platform_zynq.c 直接拷贝；
lscript.ld 基于该版本修改，只保留 0x10000000 以下的普通 DDR。
main.c 保留参考程序的 Xilinx 版权声明，修改推理状态机。
ethernet.c 基于参考程序的单客户端、pbuf 遍历和 DDR 接收流程改写。
参考平台初始化文件及链接脚本保留原版权声明。
v1.2 使用 lwip141 2.0，本应用沿用它；未使用 main 分支的其他版本实现。

硬件前提
--------
当前源码只使用已有的 AXI GPIO 控制接口，不要求修改推理核心接口。
必须先在 Vivado 启用 PS ENET0：
  RGMII: MIO16..27，MDIO: MIO52..53，1000 Mbps。
然后生成配套 bitstream，重新 Export Hardware（含 bitstream）。
当前硬件采用逐输出通道权重量化和按 BUF 配置的特征尺度；重建时确认 ENET0 已启用，并使用对应 HDF。
使用同一个新硬件平台的 ps7_init 初始化 DDR；下载匹配的 bitstream/ELF。
板上以太网连接到 PS GEM0。推理完成使用轮询，不要求 IRQ_F2P。
串口 UART1 为 115200。main.c 中 IP=10.4.162.19/24，网关=10.4.162.254；
PC 的有线网卡需配置同一子网的其他地址，并避免 IP/MAC 冲突。

创建工程
--------
方式一：在 SDK 中用新 HDF 创建硬件平台，创建 standalone BSP：
  库 lwip141 2.0，DHCP=false，stdin/stdout=ps7_uart_1；
  tcp_wnd=65535，tcp_snd_buf=65535，pbuf_pool_size=512，
  pbuf_pool_bufsize=1700，mem_size=262144。
生成 BSP，然后建立 Empty Application，导入本目录 YOLO_PS/src 中全部源码。
使用 YOLO_PS/src/lscript.ld，链接库增加 lwip4 和 m；不要保留示例 echo.c/helloworld.c。
ARM Cortex-A9 使用 platform_zynq.c；platform.c 中其他架构代码有条件编译保护。

方式二：使用附带脚本创建独立工作区并编译：
  C:/Xilinx/SDK/2017.4/bin/xsct.bat <工程根目录>/scripts/create_sdk.tcl <新硬件.hdf> [新工作区]
默认生成在 YOLOv5n.sdk/tcp_workspace，唯一维护的应用源码位于 YOLO_PS/src；脚本创建 YOLO_PS 和 YOLO_PS_bsp。
脚本不会覆盖已有工作区。之后修改源文件时须同步到 SDK 工程的 src。
脚本会实际生成 BSP 并编译，因此必须传入启用 ENET0 的新 HDF。
当前硬件平台、BSP 和 Debug/YOLO_PS.elf 保留；已取得的板端结果见 PC/results/evaluation。
上述创建脚本用于在新工作区重建，清理时不会重新运行或覆盖当前应用。

协议
----
每条请求为 12 字节头：ASCII "Y5N1" + u32 LE command + u32 LE payload_bytes。
command=1 LOAD_PARAM：1892816 字节 parameters.bin，写 0x12000000。
command=2 LOAD_INPUT：3276800 字节 input.bin，写 0x10000000。
command=3 RUN_ONCE：零负载。参数与输入都接收完成后才允许执行。
响应头格式相同，响应命令为 command | 0x80000000。
所有响应负载的首个 u32 为状态：0=成功，1=AXI 错误，2=超时，3=未装载。
LOAD 响应负载仅含状态码，长度=4；错误 RUN 响应也仅含状态码。
成功 RUN 响应负载顺序：
  u32 状态 + u64 PL 推理微秒数
  三个 {u32 BUF编号, u32 字节数} 描述符（全部先发送）
  BUF63 原始数据 + BUF64 原始数据 + BUF65 原始数据
负载总长=2150436 字节。帧头不会写入 DDR 特征区域。
采用严格请求/响应：每次 LOAD 后等待确认，再发下一条命令。
每次连接先加载参数、再加载输入、最后 RUN。完成后可重新装载输入再 RUN。
不支持原始 JPEG、LeNet 的 RGB8 头、流水发送多帧或多客户端。

控制、缓存与断线
--------------
现有双通道 AXI GPIO：
  0x41200000 输出：bit0 START，bit1 ACK。
  0x41200008 输入：bit0 READY，bit1 DONE，bit2 AXI_ERROR。
PS 完成接收后 flush 参数/输入；看到 DONE 后 invalidate 三路输出。
TCP 分块 COPY 发送，通过 tcp_sent 确认全部响应后才确认 PL 完成事件。
推理期间始终服务 TCP 定时器及网络；默认推理超时 3600 秒，可改 yolo_layout.h。
断线时已启动的帧继续完成，并执行 PL 完成确认，再释放 DDR。
AXI 错误/推理超时进入 FAULT，不强制中断尚未结束的 AXI 事务；
应整体复位并重新初始化硬件、重启应用、重新加载参数和输入。
发送无进展 120 秒后断开客户端，但仍正常完成 PL 的收尾。

DDR 预留
--------
普通程序、堆栈、lwIP 分配均放在 [0x00100000,0x10000000)。
PL 特征区 [0x10000000,0x11130000)；
部分和 [0x11200000,0x11A00000)；
当前参数 [0x12000000,0x121CE1D0)。
重新导出模型时，须同步修改 yolo_layout.h 和 PC/infer_tcp.py 的参数长度，
并使用同批 addresses.mem、fraction_bits.mem、buf_meta.mem、sigmoid_lut.mem 和参数镜像。
