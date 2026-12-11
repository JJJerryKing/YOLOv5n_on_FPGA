/**
 * @file yolo_ctrl.h
 * @brief PS 对 PL 的控制和缓存维护接口。
 */
#ifndef YOLO_CTRL_H
#define YOLO_CTRL_H
#include "xil_types.h"
void yolo_ctrl_init(void);
u32 yolo_read_status(void);
void yolo_set_control(u32 value);
void yolo_invalidate_outputs(void);
u64 yolo_time_us(void);
#endif
