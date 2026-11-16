#!/usr/bin/env bash
# Boot an isolated FEMU guest and verify AFDM plus SLM/CP attention.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${FEMU_QEMU:?Set FEMU_QEMU to the CSD-capable qemu-system-x86_64}"
: "${SIMTSSD_CUDA_LIBRARY:?Set SIMTSSD_CUDA_LIBRARY to hetGPU libnvcuda.so}"
: "${KERNEL:?Set KERNEL to a bootable host kernel with matching modules}"
release=${KERNEL_RELEASE:-$(basename -- "$KERNEL" | sed 's/^vmlinuz-//')}
log_dir=${LOG_DIR:-"$root/build/vm-logs"}
mkdir -p "$log_dir"
log_dir=$(realpath "$log_dir")
make -C "$root" all guest
guest_binary=${GUEST_BINARY:-"$root/build/guest_test"}
server_binary=${GPU_SERVER_BINARY:-"$root/build/gpu_server"}
bench_iterations=${BENCH_ITERATIONS:-0}
bench_warmup=${BENCH_WARMUP:-20}
bench_mrs_bytes=${BENCH_MRS_BYTES:-0}
for count in "$bench_iterations" "$bench_warmup" "$bench_mrs_bytes"; do
    [[ "$count" =~ ^[0-9]+$ ]] || { echo 'Benchmark counts must be integers' >&2; exit 1; }
done
work=$(mktemp -d /tmp/simtssd-vm.XXXXXX)
server_pid=
cleanup() {
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    rm -rf "$work"
}
trap cleanup EXIT
export SIMTSSD_GPU_SOCK="$work/gpu.sock"
"$server_binary" >"$log_dir/gpu-server.log" 2>&1 &
server_pid=$!
for ((i=0; i<1200; i++)); do
    [[ -S "$SIMTSSD_GPU_SOCK" ]] && break
    if ! kill -0 "$server_pid" 2>/dev/null; then
        cat "$log_dir/gpu-server.log" >&2
        exit 1
    fi
    sleep 0.1
done
[[ -S "$SIMTSSD_GPU_SOCK" ]] || { echo 'Compute server startup timed out' >&2; exit 1; }
mkdir -p "$work/initrd"/{bin,dev,proc,sys,modules}
cp "${BUSYBOX:-/usr/bin/busybox}" "$work/initrd/bin/busybox"
# The initramfs must be independent of host dynamic libraries.
if ldd "$work/initrd/bin/busybox" 2>&1 | grep -q '=>'; then
    echo 'BUSYBOX must point to a statically linked busybox' >&2
    exit 1
fi
ln -s busybox "$work/initrd/bin/sh"
cp "$guest_binary" "$work/initrd/bin/guest_test"
printf '%s %s %s\n' "$bench_iterations" "$bench_warmup" "$bench_mrs_bytes" > "$work/initrd/bench-config"
modprobe --show-depends -S "$release" nvme > "$work/deps"
i=0
while read -r kind module rest; do
    [[ "$kind" == insmod ]] || continue
    target=$(printf '%s/initrd/modules/%02d.ko' "$work" "$i")
    case "$module" in
        *.zst) zstd -qdc "$module" > "$target" ;;
        *.xz) xz -dc "$module" > "$target" ;;
        *.gz) gzip -dc "$module" > "$target" ;;
        *) cp "$module" "$target" ;;
    esac
    i=$((i+1))
done < "$work/deps"
cat > "$work/initrd/init" <<'INIT'
#!/bin/sh
/bin/busybox --install -s /bin
mount -t devtmpfs devtmpfs /dev
mount -t proc proc /proc
mount -t sysfs sysfs /sys
for module in /modules/*.ko; do
    insmod "$module" || { echo 'SIMTSSD VM FAIL: module'; poweroff -f; }
done
for i in $(seq 1 30); do
    [ -c /dev/ng0n3 ] && break
    sleep 1
done
# Generic node numbering follows discovery order, not namespace IDs.
afdm= slm= cp=
for node in /dev/ng0n*; do
    case "$(/bin/guest_test "$node" --nsid)" in
        1) afdm=$node ;;
        2) slm=$node ;;
        3) cp=$node ;;
    esac
done
read -r iterations warmup mrs_bytes < /bench-config
if [ "$iterations" -gt 0 ]; then
    set -- --bench "$iterations" "$warmup" "$mrs_bytes"
else
    set --
fi
if [ -n "$afdm" ] && [ -n "$slm" ] && [ -n "$cp" ] &&
   /bin/guest_test "$afdm" && /bin/guest_test "$slm" --slm "$cp" "$@"; then
    echo 'SIMTSSD VM PASS: AFDM and SLM/CP'
else
    echo 'SIMTSSD VM FAIL: attention'
fi
poweroff -f
INIT
chmod +x "$work/initrd/init"
(cd "$work/initrd" && find . -print0 | cpio --null -o --format=newc --quiet | gzip -1) > "$work/initrd.gz"
# No disks or network: this VM only sees disposable emulated memory.
timeout --kill-after=5 180 "$FEMU_QEMU" \
    -enable-kvm -cpu host -m 2G -smp 2 \
    -kernel "$KERNEL" -initrd "$work/initrd.gz" \
    -append 'console=ttyS0 rdinit=/init panic=-1' \
    -device "femu,mode=csd,devsz_mb=128,fdm_size=16,csd_slm_size=16,csd_cp=on,csd_program_dir=$root/build" \
    -nodefaults -nographic -serial stdio -monitor none -no-reboot \
    > "$log_dir/guest.log" 2>&1
if ! grep -q 'SIMTSSD VM PASS: AFDM and SLM/CP' "$log_dir/guest.log"; then
    tail -60 "$log_dir/guest.log" >&2
    exit 1
fi
grep -E 'max_err=|E2E VERIFY OK|SIMTSSD VM PASS' "$log_dir/guest.log"
printf 'Logs: %s\n' "$log_dir"
