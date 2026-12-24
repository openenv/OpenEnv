"""Host-side sampling of a local Harbor oracle container (Linux cgroup v2)."""

import asyncio
import json
import subprocess
import time
from pathlib import Path


class OracleMonitor:
    """Sample the writable layer independently of the cheaper cgroup reads."""

    def __init__(self, docker, container_id):
        self.docker = docker
        self.container_id = container_id
        self.stop = asyncio.Event()
        self.workers = []
        self.usage = {}
        self.previous = None
        self.last_disk = None
        self.root = None

    def _disk(self):
        raw = self.docker(
            "inspect",
            "--type",
            "container",
            "--size",
            "--format",
            "{{.State.Pid}} {{.SizeRw}} {{json .Mounts}}",
            self.container_id,
        )
        pid, size, mounts = raw.split(maxsplit=2)
        if self.last_disk is None:
            self.pid = int(pid)
            if any(m["RW"] for m in json.loads(mounts)):
                self.usage["unsupported"] = (
                    "writable mounts outside the container layer"
                )
        elif int(pid) != self.pid:
            raise ValueError("container restarted")
        if int(size) < 0:
            self.usage["unsupported"] = "Docker writable layer size unavailable"
            return
        now = time.monotonic()
        if self.last_disk is not None:
            self.usage["max_disk_interval_s"] = max(
                self.usage.get("max_disk_interval_s", 0), now - self.last_disk
            )
        self.last_disk = now
        self.usage["disk_bytes"] = max(self.usage.get("disk_bytes", 0), int(size))
        self.usage["disk_samples"] = self.usage.get("disk_samples", 0) + 1

    def _cgroup(self):
        group = Path("/proc", str(self.pid), "cgroup").read_text().strip()
        if (
            not group.startswith("0::/")
            or self.container_id not in group
            or ".." in group.split("/")
        ):
            self.usage["unsupported"] = "requires a local cgroup v2 container"
            return
        base = Path("/sys/fs/cgroup")
        self.root = base / group[4:].lstrip("/")
        # A parent slice can impose a smaller quota than Docker requested.
        for path in (self.root, *self.root.parents):
            if path == base:
                break
            quota, period = (path / "cpu.max").read_text().split()
            memory = (path / "memory.max").read_text().strip()
            if quota != "max":
                self.usage["cpu_limit"] = min(
                    self.usage.get("cpu_limit", float("inf")), int(quota) / int(period)
                )
            if memory != "max":
                self.usage["memory_limit_bytes"] = min(
                    self.usage.get("memory_limit_bytes", float("inf")), int(memory)
                )
        if not (self.root / "memory.peak").is_file():
            self.usage["unsupported"] = "memory.peak unavailable on this host"

    def _counters(self):
        if self.root is None:
            return
        cpu = dict(
            line.split() for line in (self.root / "cpu.stat").read_text().splitlines()
        )
        used = int(cpu["usage_usec"])
        now = time.monotonic()
        if self.previous is not None:
            last, baseline = self.previous
            interval = now - last
            cores = (used - baseline) / (1_000_000 * interval)
            self.usage["cpu"] = max(self.usage.get("cpu", 0), cores)
            self.usage["max_cpu_interval_s"] = max(
                self.usage.get("max_cpu_interval_s", 0), interval
            )
        self.previous = now, used
        peak = self.root / "memory.peak"
        if peak.is_file():
            self.usage["memory_bytes"] = int(peak.read_text())
        # shmem includes anonymous mappings. It cannot prove disk consumption.
        stat = dict(
            line.split()
            for line in (self.root / "memory.stat").read_text().splitlines()
        )
        self.usage["shmem_bytes"] = max(
            self.usage.get("shmem_bytes", 0), int(stat["shmem"])
        )

    async def _read(self, sample):
        try:
            await asyncio.to_thread(sample)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            self.usage["error"] = type(exc).__name__

    async def _poll(self, sample):
        while not self.stop.is_set():
            try:
                await asyncio.wait_for(self.stop.wait(), timeout=0.25)
            except asyncio.TimeoutError:
                await self._read(sample)
        await self._read(sample)

    async def start(self):
        await self._read(self._disk)
        if "error" not in self.usage:
            await self._read(self._cgroup)
            await self._read(self._counters)
            self.workers = [
                asyncio.create_task(self._poll(fn))
                for fn in (self._counters, self._disk)
            ]
        self.started = time.monotonic()

    async def close(self):
        self.stop.set()
        await asyncio.shield(asyncio.gather(*self.workers))

    async def finish(self):
        elapsed = time.monotonic() - self.started
        await self.close()
        self.usage["elapsed_s"] = elapsed
        return self.usage
