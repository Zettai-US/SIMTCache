/* SPDX-License-Identifier: Apache-2.0
 *
 * Stand-in for hw/femu/csd/csd.h's FemuCsdArgs so the plugin compiles
 * standalone (gcc + pytest cross-validation) without QEMU headers.
 * The real struct is QEMU_PACKED and the packing DOES change the ABI
 * here (int numr followed by pointers shifts every later field by 4),
 * so the shim carries the packed attribute too. When building inside
 * the FEMU tree, include the real csd.h instead
 * (-DSIMTSSD_CSD_REAL_HEADERS). Keep in sync with hw/femu/csd/csd.h.
 */
#ifndef SIMTSSD_CSD_ARGS_SHIM_H
#define SIMTSSD_CSD_ARGS_SHIM_H

#include <stddef.h>
#include <stdint.h>

typedef struct __attribute__((packed)) FemuCsdArgs {
    int numr;
    void **mr_addr;
    long long *mr_len;
    long long cparam1;
    long long cparam2;
    void *data_buffer;
    long long buffer_len;
} FemuCsdArgs;

#endif /* SIMTSSD_CSD_ARGS_SHIM_H */
