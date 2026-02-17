#!/bin/bash
set -e

# Determine available CPU cores
# Priority: 1) XATLAS_NUM_THREADS env, 2) cgroup limit, 3) nproc
if [ -z "$XATLAS_NUM_THREADS" ]; then
    # Try to read cgroup v2 limit
    if [ -f /sys/fs/cgroup/cpu.max ]; then
        QUOTA=$(cat /sys/fs/cgroup/cpu.max | awk '{print $1}')
        PERIOD=$(cat /sys/fs/cgroup/cpu.max | awk '{print $2}')
        if [ "$QUOTA" != "max" ] && [ "$PERIOD" != "0" ]; then
            XATLAS_NUM_THREADS=$((QUOTA / PERIOD))
        fi
    fi

    # Try cgroup v1 if v2 not available
    if [ -z "$XATLAS_NUM_THREADS" ] && [ -f /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
        QUOTA=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
        PERIOD=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
        if [ "$QUOTA" != "-1" ] && [ "$PERIOD" != "0" ]; then
            XATLAS_NUM_THREADS=$((QUOTA / PERIOD))
        fi
    fi

    # Fallback to nproc
    if [ -z "$XATLAS_NUM_THREADS" ] || [ "$XATLAS_NUM_THREADS" -le 0 ]; then
        XATLAS_NUM_THREADS=$(nproc)
    fi
fi

export XATLAS_NUM_THREADS
echo "XATLAS_NUM_THREADS set to: $XATLAS_NUM_THREADS"

exec python serve.py --port "${PORT:-10006}"
