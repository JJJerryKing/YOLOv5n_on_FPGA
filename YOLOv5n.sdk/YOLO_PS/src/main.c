/******************************************************************************
*
* Copyright (C) 2009 - 2014 Xilinx, Inc.  All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* Use of the Software is limited solely to applications:
* (a) running on a Xilinx device, or
* (b) that interact with a Xilinx device through a bus or interconnect.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
* XILINX  BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
* WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF
* OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
*
* Except as contained in this notice, the name of the Xilinx shall not be used
* in advertising or otherwise to promote the sale, use or other dealings in
* this Software without prior written authorization from Xilinx.
*
******************************************************************************/

/**
 * @file main.c
 * @brief 由 LeNet v1.2 主循环改为 YOLOv5n 单帧 DDR 推理调度。
 */
#include "xparameters.h"
#include "lwip/init.h"
#include "lwip/tcp.h"
#include "netif/xadapter.h"
#include "xil_printf.h"
#include "platform.h"
#include "platform_config.h"
#include "ethernet.h"
#include "yolo_ctrl.h"
#include "yolo_layout.h"

#ifndef XPAR_XEMACPS_0_BASEADDR
#error "Export hardware with PS ENET0 enabled, then regenerate the BSP."
#endif

/**
 * @name 单帧执行状态
 * @{
 */
enum app_state {
    FRAME, WAIT_READY, START_ACK, RESULT, SEND_RESULT, RESULT_ACK, FAULT
};
/** @} */

/**
 * @brief 保留参考平台定时器与 Ethernet RX watchdog 使用的网络接口。
 */
extern volatile int TcpFastTmrFlag;
extern volatile int TcpSlowTmrFlag;
static struct netif server_netif;
struct netif *echo_netif = &server_netif;

/**
 * @brief 在所有等待阶段持续服务网络和 TCP 定时器。
 */
static void service_network(void)
{
    if (TcpFastTmrFlag) {
        TcpFastTmrFlag = 0;
        tcp_fasttmr();
    }
    if (TcpSlowTmrFlag) {
        TcpSlowTmrFlag = 0;
        tcp_slowtmr();
    }
    xemacif_input(echo_netif);
    ethernet_poll();
}

/**
 * @brief 终止本次软件流程；未完成 AXI 事务时不强行复位 PL。
 */
static void fail_frame(u32 error)
{
    yolo_set_control(0U);
    ethernet_reply_error(error);
    xil_printf("Inference error %lu; reset/reinitialize hardware before retry.\r\n",
               (unsigned long)error);
}

/**
 * @brief 初始化 TCP 服务，并按握手顺序执行一次 RUN 请求。
 */
int main(void)
{
    struct ip_addr ipaddr, netmask, gw;
    unsigned char mac_addr[] = {0x00, 0x0A, 0x35, 0x00, 0x01, 0x02};
    enum app_state state = FRAME;
    u32 flags;
    u64 now, stage_us = 0U, start_us = 0U;

    init_platform();
    lwip_init();
    IP4_ADDR(&ipaddr, 10, 4, 162, 19);
    IP4_ADDR(&netmask, 255, 255, 255, 0);
    IP4_ADDR(&gw, 10, 4, 162, 254);
    if (xemac_add(echo_netif, &ipaddr, &netmask, &gw, mac_addr,
                  PLATFORM_EMAC_BASEADDR) == NULL)
        return -1;
    netif_set_default(echo_netif);
    netif_set_up(echo_netif);
    yolo_ctrl_init();
    if (ethernet_init() != 0)
        return -1;
    platform_enable_interrupts();
    xil_printf("YOLOv5n TCP server: 10.4.162.19:6001\r\n");

    while (1) {
        service_network();
        flags = yolo_read_status();
        now = yolo_time_us();

        if (state >= WAIT_READY && state <= RESULT &&
            (flags & YOLO_ST_ERROR) != 0U) {
            fail_frame(YOLO_ERR_AXI);
            state = FAULT;
        }

        switch (state) {
        case FRAME:
            if (ethernet_run_requested()) {
                if (!ethernet_connected()) {
                    ethernet_release_frame();
                } else {
                    stage_us = now;
                    state = WAIT_READY;
                }
            }
            break;

        case WAIT_READY:
            if ((flags & (YOLO_ST_READY | YOLO_ST_DONE)) == YOLO_ST_READY) {
                yolo_set_control(YOLO_CTRL_START);
                start_us = now;
                stage_us = now;
                state = START_ACK;
            } else if (now - stage_us >
                       (u64)YOLO_CTRL_TIMEOUT_SEC * 1000000ULL) {
                fail_frame(YOLO_ERR_TIMEOUT);
                state = FAULT;
            }
            break;

        case START_ACK:
            if ((flags & YOLO_ST_READY) == 0U) {
                yolo_set_control(0U); ///< 完成事件确认前保持 START 为低
                state = RESULT;
            } else if (now - stage_us >
                       (u64)YOLO_CTRL_TIMEOUT_SEC * 1000000ULL) {
                fail_frame(YOLO_ERR_TIMEOUT);
                state = FAULT;
            }
            break;

        case RESULT:
            if ((flags & YOLO_ST_DONE) != 0U) {
                yolo_invalidate_outputs();
                ethernet_reply_result(now - start_us);
                state = SEND_RESULT;
            } else if (now - start_us >
                       (u64)YOLO_INFER_TIMEOUT_SEC * 1000000ULL) {
                fail_frame(YOLO_ERR_TIMEOUT);
                state = FAULT;
            }
            break;

        case SEND_RESULT:
            if (ethernet_tx_done()) {
                yolo_set_control(YOLO_CTRL_ACK);
                stage_us = now;
                state = RESULT_ACK;
            }
            break;

        case RESULT_ACK:
            if ((flags & YOLO_ST_DONE) == 0U) {
                yolo_set_control(0U);
                ethernet_release_frame();
                state = FRAME;
            } else if (now - stage_us >
                       (u64)YOLO_CTRL_TIMEOUT_SEC * 1000000ULL) {
                /* 结果已发送，避免再追加一个 RUN 响应造成协议歧义。 */
                yolo_set_control(0U);
                xil_printf("Completion ACK timeout; reset hardware.\r\n");
                state = FAULT;
            }
            break;

        case FAULT:
            break; ///< 继续服务网络，但保持帧占用直到外部复位

        default:
            state = FAULT;
            break;
        }
    }
}
