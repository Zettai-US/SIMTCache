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
 * Static build. The Linux passthrough ioctl pins user buffers and
 * constructs PRPs. --slm uses a registered CP MRS over an SLM namespace.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifndef SIMTSSD_EMBED_HEADER
#define SIMTSSD_EMBED_HEADER "simtssd_embed.h"
#endif
#include SIMTSSD_EMBED_HEADER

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
static int fd_cp = -1;
static uint32_t io_nsid = 1;

static int pt_admin(struct nvme_pt* cmd) {
  int rc = ioctl(fd_dev, NVME_IOCTL_ADMIN_CMD, cmd);
  if (rc < 0) {
    fprintf(stderr, "admin ioctl rc=%d errno=%d (%s) opcode=%#x\n", rc, errno,
            strerror(errno), cmd->opcode);
  }
  return rc;
}

static int pt_io(struct nvme_pt* cmd) {
  cmd->nsid = io_nsid;
  return ioctl(io_nsid == 3 ? fd_cp : fd_dev, NVME_IOCTL_IO_CMD, cmd);
}

static void pt_fill(struct nvme_pt* cmd, uint8_t opcode, uint64_t data_addr,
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

static uint8_t* dma_buf(size_t len) {
  size_t pages = ALIGN_UP(len, 4096) / 4096 + 2;
  uint8_t* p = mmap(NULL, pages * 4096, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) {
    perror("mmap");
    exit(2);
  }
  memset(p, 0, pages * 4096);
  return p;
}

/* Passthrough data "address": the user virtual address. */
static uint64_t dma_addr(const uint8_t* buf) {
  return (uint64_t)(uintptr_t)buf;
}

/* Descriptor writer: protocol.py wire layout — kind,dir,ndim,dtype
 * @0-3, addr@8, length@16, dims@24, page_bytes@56, flags@60. */
static void set_desc(uint8_t* d, int i, uint8_t kind, uint8_t dir,
                     uint8_t dtype, uint64_t addr, uint64_t length,
                     const uint32_t* dims, int ndim, uint32_t page_bytes,
                     uint16_t flags) {
  uint8_t* p = d + (size_t)i * 64;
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
static void build_descs(uint8_t* d) {
  memset(d, 0, 13 * 64);
  set_desc(d, 0, 0, 1, 2, EMB_TABLE_K_OFF, EMB_KV_LEN, EMB_D3, 3,
           (uint32_t)EMB_PAGE_BYTES, 1);
  set_desc(d, 1, 0, 1, 2, EMB_TABLE_V_OFF, EMB_KV_LEN, EMB_D3, 3,
           (uint32_t)EMB_PAGE_BYTES, 1);
  set_desc(d, 2, 2, 1, 2, EMB_OFF_APPK, EMB_APP_BYTES, EMB_DO, 3, 0, 0);
  set_desc(d, 3, 2, 1, 2, EMB_OFF_APPV, EMB_APP_BYTES, EMB_DO, 3, 0, 0);
  set_desc(d, 4, 2, 1, 2, EMB_OFF_Q, EMB_Q_BYTES, EMB_DO, 3, 0, 0);
  set_desc(d, 5, 2, 1, 6, EMB_OFF_POS, 4 * EMB_NHKVD, EMB_D1, 1, 0, 0);
  set_desc(d, 6, 2, 1, 5, EMB_OFF_MASK, EMB_MASK_BYTES, EMB_D2, 2, 0, 0);
  set_desc(d, 7, 1, 3, 2, 0, 0, EMB_D3, 3, 0, 0);
  set_desc(d, 8, 1, 3, 2, 0, 0, EMB_D3, 3, 0, 0);
  set_desc(d, 9, 1, 3, 2, 0, 0, EMB_D2, 2, 0, 0);
  set_desc(d, 10, 1, 3, 2, 0, 0, EMB_D2, 2, 0, 0);
  set_desc(d, 11, 1, 3, 2, 0, 0, EMB_D3, 3, 0, 0);
  set_desc(d, 12, 2, 2, 2, EMB_ADDR_OFINAL, EMB_OFINAL_BYTES, EMB_DO, 3, 0, 0);
}

/* EXECUTE payload: one AFDM memory range (NvmeCsdMemoryRange, 32 B).
 * The 13 descriptors travel in the AFDM (see EMB_OFF_DESC). */
static void build_exec_payload(uint8_t* payload, uint32_t afdm_id,
                               uint64_t afdm_len) {
  memset(payload, 0, 32);
  uint32_t* r32 = (uint32_t*)payload;
  r32[0] = 0; /* nsid: AFDM namespace marker */
  r32[1] = (uint32_t)afdm_len;
  uint64_t* r64 = (uint64_t*)(payload + 8);
  r64[0] = afdm_id;
}

static uint32_t parse_count(const char* value) {
  char* end;
  errno = 0;
  unsigned long result = strtoul(value, &end, 10);
  if (errno || !*value || *end || result > UINT32_MAX) {
    fprintf(stderr, "invalid count: %s\n", value);
    exit(2);
  }
  return (uint32_t)result;
}

static uint64_t now_ns(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts)) {
    perror("clock_gettime");
    exit(2);
  }
  return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

/* KV is resident. Time host operand/descriptor writes, CP Execute, and the
 * output read separately; verification and console output stay outside timing.
 * Chunking matches the Python device's conservative 4 KiB SLM transfers. */
static int benchmark(uint32_t pind, uint32_t rsid, uint32_t iterations,
                     uint32_t warmup, uint32_t mrs_bytes) {
  uint64_t* samples = calloc((size_t)iterations * 3, sizeof(*samples));
  uint8_t* input = dma_buf(EMB_WRITE_LEN);
  uint8_t* output = dma_buf(EMB_OFINAL_BYTES);
  if (!samples) return 3;
  memcpy(input, EMB_WRITE_DATA, EMB_WRITE_LEN);
  build_descs(input + EMB_OFF_DESC);
  for (uint32_t i = 0; i < warmup + iterations; i++) {
    struct nvme_pt cmd;
    uint64_t start = now_ns();
    io_nsid = 2;
    for (uint32_t off = 2 * EMB_KV_LEN; off < EMB_WRITE_LEN; off += 4096) {
      uint32_t len = EMB_WRITE_LEN - off;
      if (len > 4096) len = 4096;
      pt_fill(&cmd, 0x05, dma_addr(input + off), len);
      cmd.cdw10 = off;
      cmd.cdw12 = len;
      if (pt_io(&cmd)) return 3;
    }
    /* Clear output just like Python staging does. Repeating identical inputs
     * must still exercise FEMU's changed-byte commit on every iteration. */
    memset(output, 0, EMB_OFINAL_BYTES);
    for (uint32_t off = 0; off < EMB_OFINAL_BYTES; off += 4096) {
      uint32_t len = EMB_OFINAL_BYTES - off;
      if (len > 4096) len = 4096;
      pt_fill(&cmd, 0x05, dma_addr(output + off), len);
      cmd.cdw10 = EMB_ADDR_OFINAL + off;
      cmd.cdw12 = len;
      if (pt_io(&cmd)) return 3;
    }
    uint64_t written = now_ns();
    pt_fill(&cmd, 0x01, 0, 0);
    io_nsid = 3;
    cmd.cdw2 = pind | (rsid << 16);
    cmd.cdw12 = EMB_OFF_DESC;
    if (pt_io(&cmd) || cmd.result) return 3;
    uint64_t executed = now_ns();
    pt_fill(&cmd, 0x02, dma_addr(output), EMB_OFINAL_BYTES);
    io_nsid = 2;
    cmd.cdw10 = EMB_ADDR_OFINAL;
    cmd.cdw12 = EMB_OFINAL_BYTES;
    if (pt_io(&cmd)) return 3;
    uint64_t read = now_ns();
    for (int j = 0; j < EMB_OFINAL_FLOATS; j++) {
      float expected, got;
      memcpy(&expected, EMB_EXPECTED + j * 4, 4);
      memcpy(&got, output + j * 4, 4);
      if (!isfinite(got) || fabsf(got - expected) > 1e-3f) {
        fprintf(stderr, "benchmark verification failed at iteration %u\n", i);
        return 4;
      }
    }
    if (i >= warmup) {
      size_t index = (size_t)(i - warmup) * 3;
      samples[index] = written - start;
      samples[index + 1] = executed - written;
      samples[index + 2] = read - executed;
    }
  }
  printf(
      "BENCH_META {\"page_tokens\":16,\"heads\":%u,\"head_dim\":%u,"
      "\"context\":%u,\"queries\":%u,\"recomputed\":%u,"
      "\"mrs_bytes\":%u,\"kv_bytes\":%u,\"staging_bytes\":%u,"
      "\"output_bytes\":%u,\"warmup\":%u}\n",
      EMB_HEADS, EMB_D, EMB_NCTX, EMB_QROWS - EMB_NHKVD, EMB_NHKVD, mrs_bytes,
      2 * EMB_KV_LEN, EMB_WRITE_LEN - 2 * EMB_KV_LEN + EMB_OFINAL_BYTES,
      EMB_OFINAL_BYTES, warmup);
  for (uint32_t i = 0; i < iterations; i++) {
    printf("BENCH_SAMPLE [%llu,%llu,%llu]\n",
           (unsigned long long)samples[3 * i],
           (unsigned long long)samples[3 * i + 1],
           (unsigned long long)samples[3 * i + 2]);
  }
  free(samples);
  munmap(input, ALIGN_UP(EMB_WRITE_LEN, 4096) + 8192);
  munmap(output, ALIGN_UP(EMB_OFINAL_BYTES, 4096) + 8192);
  return 0;
}

int main(int argc, char** argv) {
  const char* dev = argc > 1 ? argv[1] : "/dev/ng0n1";
  int slm = argc > 2 && strcmp(argv[2], "--slm") == 0;
  uint32_t iterations = 0, warmup = 0, mrs_bytes = EMB_AFDM_SIZE;
  if (slm && argc > 4) {
    if (argc != 8 || strcmp(argv[4], "--bench")) return 2;
    iterations = parse_count(argv[5]);
    warmup = parse_count(argv[6]);
    uint32_t requested = parse_count(argv[7]);
    if (requested) mrs_bytes = requested;
    if (!iterations || iterations > 100000 || warmup > 100000 ||
        mrs_bytes < EMB_AFDM_SIZE || mrs_bytes > 16 * 1024 * 1024 ||
        mrs_bytes % 4)
      return 2;
  }
  uint32_t slm_nsid = 2, cp_nsid = 3;
  uint32_t pind = slm ? 2 : 1;
  io_nsid = slm ? slm_nsid : 1;
  fd_dev = open(dev, O_RDWR);
  if (fd_dev < 0) {
    perror(dev);
    return 2;
  }
  if (argc > 2 && strcmp(argv[2], "--nsid") == 0) {
    int nsid = ioctl(fd_dev, 0x4e40);
    if (nsid < 0) {
      perror("NVME_IOCTL_ID");
      return 2;
    }
    printf("%d\n", nsid);
    close(fd_dev);
    return 0;
  }
  if (slm) {
    const char* cp_dev = argc > 3 ? argv[3] : "/dev/ng0n3";
    fd_cp = open(cp_dev, O_RDWR);
    if (fd_cp < 0) {
      perror(cp_dev);
      return 2;
    }
  }
  struct nvme_pt cmd;
  int rc;

  fprintf(stderr, "guest uid=%d euid=%d\n", getuid(), geteuid());
  /* Sanity: standard admin IDENTIFY (CNS=0) must work. */
  {
    uint8_t* idbuf = dma_buf(4096);
    pt_fill(&cmd, 0x06, dma_addr(idbuf), 4096);
    cmd.cdw10 = 1; /* CNS 1: controller */
    rc = pt_admin(&cmd);
    fprintf(stderr, "IDENTIFY rc=%d errno=%d result=%#x\n", rc, errno,
            cmd.result);
    munmap(idbuf, 12288);
  }

  /* 1. PROGRAM LOAD: payload = "libsimtssd_fused.so\0simtssd_fused_main\0" */
  {
    uint8_t* buf = dma_buf(sizeof(EMB_PROGRAM_NAME));
    memcpy(buf, EMB_PROGRAM_NAME, sizeof(EMB_PROGRAM_NAME));
    pt_fill(
        &cmd, (slm ? 0x85 : CSD_COMPUTE_LOAD), dma_addr(buf),
        slm ? ALIGN_UP(sizeof(EMB_PROGRAM_NAME), 4) : sizeof(EMB_PROGRAM_NAME));
    /* cdw10 = pind | ptype<<16 | sel:1<<24; cdw11 = psize;
     * cdw14 = numb (this chunk); cdw15 = loff. */
    /* cdw10 = pind | ptype<<16; sel bit (24) = 0: initial load */
    cmd.nsid = slm ? cp_nsid : 0;
    cmd.cdw10 = pind | ((slm ? 0xc3 : CSD_CSF_TYPE_SHARED_LIB) << 16);
    /* psize includes BOTH NULs: csd_parse_program requires
     * path_len + symbol_len + 2 <= psize. */
    cmd.cdw11 = sizeof(EMB_PROGRAM_NAME);
    cmd.cdw14 = cmd.data_len;
    cmd.cdw15 = 0;
    rc = pt_admin(&cmd);
    if (rc || cmd.result) {
      fprintf(stderr, "PROGRAM LOAD failed rc=%d result=%#x\n", rc, cmd.result);
      return 3;
    }
    printf("program loaded (pind=%u)\n", pind);
    munmap(buf, ALIGN_UP(sizeof(EMB_PROGRAM_NAME), 4096) + 8192);
  }

  /* 2. ACTIVATE sel=1 */
  {
    pt_fill(&cmd, slm ? 0x88 : CSD_COMPUTE_ACTIVATE, 0, 0);
    cmd.nsid = slm ? cp_nsid : 0;
    cmd.cdw10 = pind | (1u << 16); /* pind=1, sel=1 */
    rc = pt_admin(&cmd);
    if (rc || cmd.result) {
      fprintf(stderr, "ACTIVATE failed rc=%d result=%#x\n", rc, cmd.result);
      return 3;
    }
    printf("program activated\n");
  }

  /* 3. ALLOC_FDM: one host-FDM pool holding everything. */
  uint32_t afdm_id = 0;
  if (!slm) {
    pt_fill(&cmd, CSD_ALLOC_FDM, 0, 0);
    cmd.cdw10 = (uint32_t)(EMB_AFDM_SIZE & 0xFFFFFFFFu);
    cmd.cdw11 = (uint32_t)((uint64_t)EMB_AFDM_SIZE >> 32);
    cmd.cdw12 = CSD_FDM_TYPE_HOST;
    rc = pt_io(&cmd);
    if (rc || cmd.result == 0xFFFFFFFFu) {
      fprintf(stderr, "ALLOC_FDM failed rc=%d result=%#x\n", rc, cmd.result);
      return 3;
    }
    afdm_id = cmd.result;
    printf("afdm id=%u\n", afdm_id);
  }

  /* 4. WRITE_AFDM: KV blob + tables + appends + Q + mask + positions
   * in one transfer at AFDM offset 0. */
  {
    uint8_t* buf = dma_buf(EMB_WRITE_LEN);
    memcpy(buf, EMB_WRITE_DATA, EMB_WRITE_LEN);
    build_descs(buf + EMB_OFF_DESC);
    for (uint32_t off = 0; off < EMB_WRITE_LEN; off += 4096) {
      uint32_t len = EMB_WRITE_LEN - off;
      if (len > 4096) len = 4096;
      pt_fill(&cmd, (slm ? 0x05 : CSD_WRITE_AFDM), dma_addr(buf + off), len);
      cmd.cdw10 = off;
      cmd.cdw12 = len;
      cmd.cdw14 = afdm_id;
      rc = pt_io(&cmd);
      if (rc || (!slm && cmd.result != len)) {
        fprintf(stderr, "WRITE_AFDM failed rc=%d result=%#x\n", rc, cmd.result);
        return 3;
      }
    }
    printf("%s populated (%u bytes)\n", slm ? "slm" : "afdm", EMB_WRITE_LEN);
    munmap(buf, ALIGN_UP(EMB_WRITE_LEN, 4096) + 8192);
  }

  /* CP uses a registered MRS: Linux passthrough cannot populate DLEN
   * in reserved command dword 4 for an inline CP descriptor list. */
  uint32_t rsid = 0;
  if (slm) {
    uint8_t* payload = dma_buf(32);
    build_exec_payload(payload, 0, mrs_bytes);
    memcpy(payload, &slm_nsid, sizeof(slm_nsid));
    pt_fill(&cmd, 0x89, dma_addr(payload), 32);
    cmd.nsid = cp_nsid;
    cmd.cdw11 = 1;
    rc = pt_admin(&cmd);
    if (rc || !cmd.result) {
      fprintf(stderr, "CREATE MRS failed rc=%d result=%#x\n", rc, cmd.result);
      return 3;
    }
    rsid = cmd.result;
    munmap(payload, 12288);
  }

  /* 5. EXECUTE: cparam2 is the descriptor offset in the MRS. */
  {
    uint8_t* payload = dma_buf(32);
    build_exec_payload(payload, afdm_id, EMB_AFDM_SIZE);
    if (slm) {
      uint32_t nsid = slm_nsid;
      memcpy(payload, &nsid, 4);
    }
    pt_fill(&cmd, slm ? 0x01 : CSD_EXEC, slm ? 0 : dma_addr(payload),
            slm ? 0 : 32);
    io_nsid = slm ? cp_nsid : 1;
    cmd.cdw2 = pind | (rsid << 16);
    cmd.cdw3 = slm ? 0 : 1;
    /* dlen (cdw4) auto-derives to numr*32; the descriptors live in
     * the AFDM at EMB_OFF_DESC (cparam2). */
    cmd.cdw10 = 0; /* cparam1 = 0 (KV MRS index) */
    cmd.cdw11 = 0;
    cmd.cdw12 = (uint32_t)(EMB_OFF_DESC & 0xFFFFFFFFu);
    cmd.cdw13 = 0;
    rc = pt_io(&cmd);
    if (rc || cmd.result) {
      fprintf(stderr, "EXEC failed rc=%d result=%#x\n", rc, cmd.result);
      return 3;
    }
    printf("execute done\n");
    munmap(payload, 12288);
  }

  /* 6. READ_AFDM O_final and verify. */
  {
    uint8_t* buf = dma_buf(EMB_OFINAL_BYTES);
    pt_fill(&cmd, (slm ? 0x02 : CSD_READ_AFDM), dma_addr(buf),
            EMB_OFINAL_BYTES);
    cmd.cdw10 = (uint32_t)(EMB_ADDR_OFINAL & 0xFFFFFFFFu);
    cmd.cdw11 = (uint32_t)((uint64_t)EMB_ADDR_OFINAL >> 32);
    cmd.cdw12 = EMB_OFINAL_BYTES;
    cmd.cdw13 = 0;
    cmd.cdw14 = afdm_id;
    io_nsid = slm ? slm_nsid : 1;
    rc = pt_io(&cmd);
    if (rc || (!slm && cmd.result != EMB_OFINAL_BYTES)) {
      fprintf(stderr, "READ_AFDM failed rc=%d result=%#x\n", rc, cmd.result);
      return 3;
    }
    const float* got = (const float*)buf;
    float max_err = 0.0f;
    for (int i = 0; i < EMB_OFINAL_FLOATS; i++) {
      float expected;
      memcpy(&expected, EMB_EXPECTED + i * sizeof(float), sizeof(float));
      if (!isfinite(got[i])) {
        fprintf(stderr, "VERIFY FAILED: non-finite output at %d\n", i);
        return 4;
      }
      float err = got[i] - expected;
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
    printf("E2E VERIFY OK (%s)\n", slm ? "SLM/CP" : "AFDM");
    munmap(buf, ALIGN_UP(EMB_OFINAL_BYTES, 4096) + 8192);
  }
  if (slm) {
    if (iterations && benchmark(pind, rsid, iterations, warmup, mrs_bytes))
      return 4;
    pt_fill(&cmd, 0x89, 0, 0);
    cmd.nsid = cp_nsid;
    cmd.cdw10 = 1 | (rsid << 16);
    if (pt_admin(&cmd)) return 3;
    pt_fill(&cmd, 0x85, 0, 0);
    cmd.nsid = cp_nsid;
    cmd.cdw10 = pind | (1u << 24);
    if (pt_admin(&cmd)) return 3;
    close(fd_cp);
  } else {
    pt_fill(&cmd, 0xc0, 0, 0);
    cmd.cdw10 = afdm_id;
    if (pt_io(&cmd)) return 3;
  }
  close(fd_dev);
  return 0;
}
