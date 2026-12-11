/**
 * @file ethernet.h
 * @brief 基于 LeNet v1.2 TCP 接口改写的单帧推理传输接口。
 */
#ifndef YOLO_ETHERNET_H
#define YOLO_ETHERNET_H
#include "xil_types.h"
int ethernet_init(void);
void ethernet_poll(void);
int ethernet_connected(void);
int ethernet_run_requested(void);
void ethernet_reply_result(u64 elapsed_us);
void ethernet_reply_error(u32 status);
int ethernet_tx_done(void);
void ethernet_release_frame(void);
#endif
