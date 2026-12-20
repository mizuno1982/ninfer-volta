#include "core/host_telemetry.h"

#include "core/host_memory.h"

#include <fstream>
#include <mutex>
#include <sstream>

namespace ninfer {
namespace {

#if defined(__linux__)
// The whole-machine CPU tick counts of /proc/stat's first "cpu" line. guest and guest_nice are
// children of user and nice and stay out; steal counts as idle, with no runnable work for us.
struct CpuTicks {
    std::uint64_t user = 0;
    std::uint64_t nice = 0;
    std::uint64_t system = 0;
    std::uint64_t idle = 0;
};

bool read_cpu_ticks(CpuTicks& out) {
    std::ifstream file("/proc/stat");
    std::string line;
    if (!std::getline(file, line)) { return false; }
    std::istringstream in(line);
    std::string label;
    if (!(in >> label) || label != "cpu") { return false; }
    std::uint64_t user = 0, nice = 0, system = 0, idle = 0, iowait = 0, irq = 0, softirq = 0,
                 steal = 0;
    if (!(in >> user >> nice >> system >> idle >> iowait >> irq >> softirq >> steal)) { return false; }
    out.user   = user;
    out.nice   = nice;
    out.system = system;
    out.idle   = idle + iowait + steal;
    return true;
}

// The busy share of the window since the previous call, 0..100. Empty on the first call, when
// /proc/stat is unreadable, or when the window is empty.
std::optional<double> cpu_busy_percent_since_last() {
    static std::mutex mutex;
    static bool have_previous = false;
    static CpuTicks previous{};
    CpuTicks now{};
    if (!read_cpu_ticks(now)) { return std::nullopt; }
    const std::lock_guard lock(mutex);
    if (!have_previous) {
        have_previous = true;
        previous      = now;
        return std::nullopt;
    }
    const std::uint64_t busy_delta =
        (now.user - previous.user) + (now.nice - previous.nice) + (now.system - previous.system);
    const std::uint64_t idle_delta = now.idle - previous.idle;
    const std::uint64_t total      = busy_delta + idle_delta;
    previous                      = now;
    if (total == 0) { return std::nullopt; }
    return 100.0 * static_cast<double>(busy_delta) / static_cast<double>(total);
}
#endif

} // namespace

HostReading read_host_telemetry() noexcept {
    HostReading reading;
    reading.memory_total_bytes = total_host_memory_bytes();
    const std::optional<std::uint64_t> available = available_host_memory_bytes();
    if (reading.memory_total_bytes && available) {
        reading.memory_used_bytes = *reading.memory_total_bytes - *available;
    }
#if defined(__linux__)
    reading.cpu_utilization_percent = cpu_busy_percent_since_last();
#endif
    return reading;
}

} // namespace ninfer