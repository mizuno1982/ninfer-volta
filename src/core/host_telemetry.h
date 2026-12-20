#pragma once

#include <cstdint>
#include <optional>

namespace ninfer {

// One reading of the machine the server runs on, for GET /metrics. Memory is the same
// cgroup-aware budget the Engine plans with (host_memory.h): the total this process may use and
// what it has left, so a container with a memory limit reports its budget. CPU is the
// whole-machine busy share between two consecutive readings, which needs a previous sample: the
// first reading leaves it empty. Fields the platform cannot read stay empty rather than zero.
struct HostReading {
    std::optional<std::uint64_t> memory_total_bytes;
    std::optional<std::uint64_t> memory_used_bytes;
    std::optional<double> cpu_utilization_percent;
};

// Reads the host memory budget and the machine CPU busy share since the previous call. Safe to
// call from any thread; calls a second or two apart give the CPU share of that window.
[[nodiscard]] HostReading read_host_telemetry() noexcept;

} // namespace ninfer