/* SPDX-License-Identifier: Apache-2.0
 *
 * Guest-side end-to-end test against a FEMU-emulated CSD NVMe device.
 *
 * Runs INSIDE the FEMU VM: opens the emulated device's char node
 * (/dev/ngXnY), loads the SIMT SSD hetgpu program through the CSD
 * COMPUTE LOAD/ACTIVATE vendor commands, allocates an AFDM, writes the
 * fused-attention operands (16-token KV pages + page tables + appends)
 * through WRITE_AFDM, drives EXECUTE, and reads O_final back through
 * READ_AFDM — the full guest -> NVMe -> CSD plugin -> host GPU ->
 * guest path. The expected output is embedded (generated on the host
 * by gen_embed.py from the Python reference) and verified with an
 * element-wise tolerance check.
 *
 * Static build; PRPs are built from guest-physical addresses read out
 * of /proc/self/pagemap (root).
 */

#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "simtssd_embed.h"

/* Kernel NVMe passthrough ABI, transcribed from
 * /usr/include/linux/nvme_ioctl.h (72 bytes; metadata/addr precede the
 * length fields). */
struct nvme_pt {
    uint8_t opcode;
    uint8_t flags;
    uint16_t rsvd;
    uint32_t nsid;
    uint32_t cdw2;
    uint32_t cdw3;
    uint64_t metadata;
    uint64_t addr;
    uint32_t metadata_len;
    uint32_t data_len;
    uint32_t cdw10;
    uint32_t cdw11;
    uint32_t cdw12;
    uint32_t cdw13;
    uint32_t cdw14;
    uint32_t cdw15;
    uint32_t timeout_ms;
    uint32_t result;
};

_Static_assert(sizeof(struct nvme_pt) == 72, "pt ABI");

#define NVME_IOCTL_ADMIN_CMD 0xC0484E41
#define NVME_IOCTL_IO_CMD 0xC0484E43

/* CEMU/CSD vendor opcodes (hw/femu/csd/csd.h). */
#define CSD_COMPUTE_LOAD 0xC5
#define CSD_COMPUTE_ACTIVATE 0xC8
#define CSD_ALLOC_FDM 0xB0
#define CSD_EXEC 0xE1
#define CSD_READ_AFDM 0xF2
#define CSD_WRITE_AFDM 0xF5
#define CSD_FDM_TYPE_HOST 0
/* csd_load_program_data switches on the internal CSF type enum
 * (NVME_CSD_CSF_TYPE_SHARED_LIB = 3); the CP-external 0xc3 value is not
 * translated on the CEMU load path. */
#define CSD_CSF_TYPE_SHARED_LIB 3

static int fd_dev = -1;

static int pt_admin(struct nvme_pt *cmd) {
    int rc = ioctl(fd_dev, NVME_IOCTL_ADMIN_CMD, cmd);
    if (rc < 0) {
        fprintf(stderr, "admin ioctl rc=%d errno=%d (%s) opcode=%#x\n", rc,
                errno, strerror(errno), cmd->opcode);
    }
    return rc;
}

static int pt_io(struct nvme_pt *cmd) {
    cmd->nsid = 1;
    return ioctl(fd_dev, NVME_IOCTL_IO_CMD, cmd);
}

static void pt_fill(struct nvme_pt *cmd, uint8_t opcode, uint64_t data_addr,
                    uint32_t data_len) {
    memset(cmd, 0, sizeof(*cmd));
    cmd->opcode = opcode;
    cmd->addr = data_addr;
    cmd->data_len = data_len;
    cmd->timeout_ms = 30000;
}

/* Page-aligned scratch for passthrough transfers. The kernel pins
 * the USER virtual address and builds PRPs itself, so data_addr is
 * simply the virtual address. */
#define ALIGN_UP(x, a) (((x) + (a) - 1) / (a) * (a))

static uint8_t *dma_buf(size_t len) {
    size_t pages = ALIGN_UP(len, 4096) / 4096 + 2;
    uint8_t *p = mmap(NULL, pages * 4096, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        perror("mmap");
        exit(2);
    }
    memset(p, 0, pages * 4096);
    return p;
}

/* Passthrough data "address": the user virtual address. */
static uint64_t dma_addr(const uint8_t *buf) {
    return (uint64_t)(uintptr_t)buf;
}

/* Descriptor writer: protocol.py wire layout — kind,dir,ndim,dtype
 * @0-3, addr@8, length@16, dims@24, page_bytes@56, flags@60. */
static void set_desc(uint8_t *d, int i, uint8_t kind, uint8_t dir,
                     uint8_t dtype, uint64_t addr, uint64_t length,
                     const uint32_t *dims, int ndim, uint32_t page_bytes,
                     uint16_t flags) {
    uint8_t *p = d + (size_t)i * 64;
    p[0] = kind;
    p[1] = dir;
    p[2] = (uint8_t)ndim;
    p[3] = dtype;
    memcpy(p + 8, &addr, 8);
    memcpy(p + 16, &length, 8);
    for (int j = 0; j < ndim; j++) {
        memcpy(p + 24 + 4 * j, &dims[j], 4);
    }
    memcpy(p + 56, &page_bytes, 4);
    memcpy(p + 60, &flags, 2);
}

/* Build the 13 SSD descriptors into `d` (832 bytes, zeroed here). */
static void build_descs(uint8_t *d) {
    memset(d, 0, 13 * 64);
    set_desc(d, 0, 0, 1, 2, EMB_TABLE_K_OFF, EMB_KV_LEN, EMB_D3, 3,
             (uint32_t)EMB_PAGE_BYTES, 1);
    set_desc(d, 1, 0, 1, 2, EMB_TABLE_V_OFF, EMB_KV_LEN, EMB_D3, 3,
             (uint32_t)EMB_PAGE_BYTES, 1);
    set_desc(d, 2, 2, 1, 2, EMB_OFF_APPK, EMB_APP_BYTES, EMB_D3, 3, 0, 0);
    set_desc(d, 3, 2, 1, 2, EMB_OFF_APPV, EMB_APP_BYTES, EMB_D3, 3, 0, 0);
    set_desc(d, 4, 2, 1, 2, EMB_OFF_Q, EMB_Q_BYTES, EMB_D2, 2, 0, 0);
    set_desc(d, 5, 2, 1, 6, EMB_OFF_POS, 4 * EMB_NHKVD, EMB_D1, 1, 0, 0);
    set_desc(d, 6, 2, 1, 5, EMB_OFF_MASK, EMB_MASK_BYTES, EMB_D2, 2, 0, 0);
    set_desc(d, 7, 1, 3, 2, 0, 0, EMB_D3, 3, 0, 0);
    set_desc(d, 8, 1, 3, 2, 0, 0, EMB_D3, 3, 0, 0);
    set_desc(d, 9, 1, 3, 2, 0, 0, EMB_D2, 2, 0, 0);
    set_desc(d, 10, 1, 3, 2, 0, 0, EMB_D2, 2, 0, 0);
    set_desc(d, 11, 1, 3, 2, 0, 0, EMB_D3, 3, 0, 0);
    set_desc(d, 12, 2, 2, 2, EMB_ADDR_OFINAL, EMB_OFINAL_BYTES, EMB_DO, 2, 0,
             0);
}

/* EXECUTE payload: one AFDM memory range (NvmeCsdMemoryRange, 32 B).
 * The 13 descriptors travel in the AFDM (see EMB_OFF_DESC). */
static void build_exec_payload(uint8_t *payload, uint32_t afdm_id,
                               uint64_t afdm_len) {
    memset(payload, 0, 32);
    uint32_t *r32 = (uint32_t *)payload;
    r32[0] = 0;                 /* nsid: AFDM namespace marker */
    r32[1] = (uint32_t)afdm_len;
    uint64_t *r64 = (uint64_t *)(payload + 8);
    r64[0] = afdm_id;
}

int main(int argc, char **argv) {
    const char *dev = argc > 1 ? argv[1] : "/dev/ng0n1";
    fd_dev = open(dev, O_RDWR);
    if (fd_dev < 0) {
        perror(dev);
        return 2;
    }
    struct nvme_pt cmd;
    int rc;

    fprintf(stderr, "guest uid=%d euid=%d\n", getuid(), geteuid());
    /* Sanity: standard admin IDENTIFY (CNS=0) must work. */
    {
        uint8_t *idbuf = dma_buf(4096);
        pt_fill(&cmd, 0x06, dma_addr(idbuf), 4096);
        cmd.cdw10 = 1; /* CNS 0, namespace 1 */
        rc = pt_admin(&cmd);
        fprintf(stderr, "IDENTIFY rc=%d errno=%d result=%#x\n", rc, errno,
                cmd.result);
        munmap(idbuf, 12288);
    }

    /* 1. PROGRAM LOAD: payload = "libsimtssd_fused.so\0simtssd_fused_main\0" */
    {
        uint8_t *buf = dma_buf(sizeof(EMB_PROGRAM_NAME));
        memcpy(buf, EMB_PROGRAM_NAME, sizeof(EMB_PROGRAM_NAME));
        pt_fill(&cmd, CSD_COMPUTE_LOAD, dma_addr(buf),
                sizeof(EMB_PROGRAM_NAME));
        /* cdw10 = pind | ptype<<16 | sel:1<<24; cdw11 = psize;
         * cdw14 = numb (this chunk); cdw15 = loff. */
        /* cdw10 = pind | ptype<<16; sel bit (24) = 0: initial load */
        cmd.cdw10 = 1 | (CSD_CSF_TYPE_SHARED_LIB << 16);
        /* psize includes BOTH NULs: csd_parse_program requires
         * path_len + symbol_len + 2 <= psize. */
        cmd.cdw11 = sizeof(EMB_PROGRAM_NAME);
        cmd.cdw14 = sizeof(EMB_PROGRAM_NAME);
        cmd.cdw15 = 0;
        rc = pt_admin(&cmd);
        if (rc || cmd.result) {
            fprintf(stderr, "PROGRAM LOAD failed rc=%d result=%#x\n", rc,
                    cmd.result);
            return 3;
        }
        printf("program loaded (pind=1)\n");
        munmap(buf, 8192);
    }

    /* 2. ACTIVATE sel=1 */
    {
        pt_fill(&cmd, CSD_COMPUTE_ACTIVATE, 0, 0);
        cmd.cdw10 = 1 | (1u << 16); /* pind=1, sel=1 */
        rc = pt_admin(&cmd);
        if (rc || cmd.result) {
            fprintf(stderr, "ACTIVATE failed rc=%d result=%#x\n", rc,
                    cmd.result);
            return 3;
        }
        printf("program activated\n");
    }

    /* 3. ALLOC_FDM: one host-FDM pool holding everything. */
    uint32_t afdm_id = 0;
    {
        pt_fill(&cmd, CSD_ALLOC_FDM, 0, 0);
        cmd.cdw10 = (uint32_t)(EMB_AFDM_SIZE & 0xFFFFFFFFu);
        cmd.cdw11 = (uint32_t)((uint64_t)EMB_AFDM_SIZE >> 32);
        cmd.cdw12 = CSD_FDM_TYPE_HOST;
        rc = pt_io(&cmd);
        if (rc || cmd.result == 0xFFFFFFFFu) {
            fprintf(stderr, "ALLOC_FDM failed rc=%d result=%#x\n", rc,
                    cmd.result);
            return 3;
        }
        afdm_id = cmd.result;
        printf("afdm id=%u\n", afdm_id);
    }

    /* 4. WRITE_AFDM: KV blob + tables + appends + Q + mask + positions
     * in one transfer at AFDM offset 0. */
    {
        uint8_t *buf = dma_buf(EMB_WRITE_LEN);
        memcpy(buf, EMB_WRITE_DATA, EMB_WRITE_LEN);
        build_descs(buf + EMB_OFF_DESC);
        pt_fill(&cmd, CSD_WRITE_AFDM, dma_addr(buf), EMB_WRITE_LEN);
        cmd.cdw10 = 0; /* offset lo */
        cmd.cdw11 = 0; /* offset hi */
        cmd.cdw12 = EMB_WRITE_LEN;
        cmd.cdw13 = 0;
        cmd.cdw14 = afdm_id;
        rc = pt_io(&cmd);
        if (rc || cmd.result != EMB_WRITE_LEN) {
            fprintf(stderr, "WRITE_AFDM failed rc=%d result=%#x\n", rc,
                    cmd.result);
            return 3;
        }
        printf("afdm populated (%u bytes)\n", EMB_WRITE_LEN);
        munmap(buf, ALIGN_UP(EMB_WRITE_LEN, 4096) + 8192);
    }

    /* 5. EXECUTE: one AFDM range + 13 descriptors; cparam2 = scale. */
    {
        uint8_t *payload = dma_buf(32);
        build_exec_payload(payload, afdm_id, EMB_AFDM_SIZE);
        pt_fill(&cmd, CSD_EXEC, dma_addr(payload), 32);
        cmd.cdw2 = 1; /* pind=1, rsid=0 */
        cmd.cdw3 = 1; /* numr: one AFDM range */
        /* dlen (cdw4) auto-derives to numr*32; the descriptors live in
         * the AFDM at EMB_OFF_DESC (cparam2). */
        cmd.cdw10 = 0; /* cparam1 = 0 (KV MRS index) */
        cmd.cdw11 = 0;
        cmd.cdw12 = (uint32_t)(EMB_OFF_DESC & 0xFFFFFFFFu);
        cmd.cdw13 = 0;
        rc = pt_io(&cmd);
        if (rc || cmd.result) {
            fprintf(stderr, "EXEC failed rc=%d result=%#x\n", rc,
                    cmd.result);
            return 3;
        }
        printf("execute done\n");
        munmap(payload, 8192);
    }

    /* 6. READ_AFDM O_final and verify. */
    {
        uint8_t *buf = dma_buf(EMB_OFINAL_BYTES);
        pt_fill(&cmd, CSD_READ_AFDM, dma_addr(buf), EMB_OFINAL_BYTES);
        cmd.cdw10 = (uint32_t)(EMB_ADDR_OFINAL & 0xFFFFFFFFu);
        cmd.cdw11 = (uint32_t)((uint64_t)EMB_ADDR_OFINAL >> 32);
        cmd.cdw12 = EMB_OFINAL_BYTES;
        cmd.cdw13 = 0;
        cmd.cdw14 = afdm_id;
        rc = pt_io(&cmd);
        if (rc || cmd.result) {
            fprintf(stderr, "READ_AFDM failed rc=%d result=%#x\n", rc,
                    cmd.result);
            return 3;
        }
        const float *got = (const float *)buf;
        float max_err = 0.0f;
        for (int i = 0; i < EMB_OFINAL_FLOATS; i++) {
            float err = got[i] - EMB_EXPECTED[i];
            if (err < 0) {
                err = -err;
            }
            if (err > max_err) {
                max_err = err;
            }
        }
        printf("max_err=%g\n", max_err);
        if (max_err > 1e-3f) {
            fprintf(stderr, "VERIFY FAILED\n");
            return 4;
        }
        printf("E2E VERIFY OK\n");
        munmap(buf, ALIGN_UP(EMB_OFINAL_BYTES, 4096) + 8192);
    }
    return 0;
}
