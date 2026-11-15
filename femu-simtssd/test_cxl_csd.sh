#!/bin/bash
# CXL CSD: boot with SLM memory namespace + CP compute namespace
echo "=== CXL CSD boot: csd_slm_size=16 + csd_cp=on ==="
{
    sleep 6
    echo 'mount -t devtmpfs none /dev'
    sleep 1
    echo 'modprobe nvme'
    sleep 3
    echo 'ls /dev/nvme* /dev/ng*'
    sleep 2
    echo 'nvme list 2>/dev/null || cat /sys/class/nvme/nvme*/dev 2>/dev/null'
    sleep 2
    echo 'cat /sys/class/nvme/nvme*/subsys*/model'
    sleep 2
    echo 'poweroff -f'
} | timeout 120 /root/femu/build/qemu-system-x86_64 \
    -enable-kvm -cpu host -m 4G -smp 4 \
    -kernel /boot/vmlinuz-7.0.0-43-generic \
    -initrd /root/femu-vm/initrd.mini \
    -append "console=ttyS0 rdinit=/init panic=-1" \
    -device femu,mode=csd,devsz_mb=128,fdm_size=16,csd_slm_size=16,csd_cp=on,csd_program_dir=/root/femu/programs \
    -nographic -no-reboot 2>&1 | grep -E "CSD|nvme nvme|/dev/nvme|/dev/ng|SLM|cxl|namespace|initialized" | head -10
