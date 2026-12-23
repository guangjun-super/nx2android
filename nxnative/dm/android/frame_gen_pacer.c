// Android port, frame generation: the pacing decision of Lichii's FrameGenPacer
// (src/video_core/renderer_vulkan/present/frame_gen_pacer.cpp). The constants,
// smoothing, burst and hitch rules, probe backoff and output credit follow that
// file; times are passed in instead of read, so a host test can drive it.
#include "frame_gen_pacer.h"

#include <math.h>
#include <string.h>

enum {
    MINIMUM_BASE_RATE = 10,
    BURST_CADENCE_RATIO_MS = 3000, // 3.0
    BURST_TARGET_RATIO_PCT = 200,  // 2.0
    PROBE_THROUGHPUT_TOLERANCE_PCT = 95,
    PROBE_BASE_COLLAPSE_RATIO_PCT = 70,
    PROBE_MARGINAL_GAIN_PCT = 115,
    TARGET_SATISFIED_RATIO_PCT = 95,
    UNLOADED_BASE_RETENTION_PCT = 75,
    MAX_PROBE_FAILURES = 4,
};
static const float INTERVAL_SMOOTHING = 0.25f;
static const uint64_t STABILIZATION_DURATION_NS = 1000000000ull;
static const uint64_t PROBE_DURATION_NS = 1000000000ull;
static const uint64_t DEFICIT_DURATION_NS = 1000000000ull;
static const uint64_t PROBE_STEP_DELAY_NS = 250000000ull;
static const float CREDIT_EPSILON = 1.0e-4f;

static uint64_t probe_backoff(unsigned failures) {
    switch (failures) {
    case 1: return 5000000000ull;
    case 2: return 15000000000ull;
    case 3: return 30000000000ull;
    default: return 60000000000ull;
    }
}

static float seconds(uint64_t ns) { return (float)ns * 1.0e-9f; }

void fg_pacer_reset(fg_pacer *p) { memset(p, 0, sizeof *p); }

float fg_pacer_smoothed_interval(const fg_pacer *p) { return p->smoothed_interval; }

size_t fg_generations_without_waiting(size_t planned, size_t free_frames) {
    return planned < (free_frames > 0 ? free_frames - 1 : 0) ? planned
                                                              : (free_frames > 0 ? free_frames - 1 : 0);
}

// The game's own interval is what a wait for a present frame does not count
// against: at 2x on a 60 Hz display the renderer waits 6-11 ms a frame, and
// counting that wait kept the game at 42 FPS instead of 60 (Lichii, Ocarina of
// Time; issue #1772 in Lichii's history).
static float planning_interval(float interval_seconds, float blocked_seconds,
                               uint64_t guest_interval_ns) {
    const float guest_interval = seconds(guest_interval_ns);
    if (guest_interval <= 0.0f || blocked_seconds <= 0.0f) return interval_seconds;
    const float unblocked = interval_seconds - (blocked_seconds < interval_seconds ? blocked_seconds : interval_seconds);
    const float capped = guest_interval < interval_seconds ? guest_interval : interval_seconds;
    return unblocked > capped ? unblocked : capped;
}

static void defer_evaluations(fg_pacer *p, uint64_t amount) {
    if (p->has_stable_until) p->stable_until += amount;
    if (p->has_probe_until) p->probe_until += amount;
    if (p->has_next_probe) p->next_probe += amount;
    p->has_deficit_since = 0;
}

static void stabilize(fg_pacer *p, uint64_t now) {
    p->has_stable_until = 1;
    p->stable_until = now + STABILIZATION_DURATION_NS;
    p->has_probe_until = 0;
    p->has_deficit_since = 0;
    p->smoothed_interval = 0.0f;
    p->planning_interval = 0.0f;
    p->output_credit = 0.0f;
}

static void update_limit(fg_pacer *p, uint64_t now, float base_rate,
                         float target_rate, size_t ceiling) {
    if (p->limit > ceiling) p->limit = ceiling;
    if (p->has_probe_until) {
        if (now < p->probe_until) return;
        p->has_probe_until = 0;
        p->output_credit = 0.0f;
        const float previous_output = fminf(target_rate, p->probe_base_rate * (float)(p->probe_previous_limit + 1));
        const float current_output = fminf(target_rate, base_rate * (float)(p->limit + 1));
        const int throughput_regressed = current_output < previous_output * (PROBE_THROUGHPUT_TOLERANCE_PCT / 100.0f);
        const int collapsed = base_rate < p->probe_base_rate * (PROBE_BASE_COLLAPSE_RATIO_PCT / 100.0f) &&
                              current_output < previous_output * (PROBE_MARGINAL_GAIN_PCT / 100.0f);
        const int emulation_slowed = p->unloaded_base_rate > 0.0f &&
                                     base_rate < p->unloaded_base_rate * (UNLOADED_BASE_RETENTION_PCT / 100.0f);
        if (throughput_regressed || collapsed || emulation_slowed) {
            p->limit = p->probe_previous_limit;
            if (p->probe_failures < MAX_PROBE_FAILURES) p->probe_failures++;
            p->has_next_probe = 1;
            p->next_probe = now + probe_backoff(p->probe_failures);
            p->has_deficit_since = 0;
            return;
        }
        p->probe_failures = 0;
        p->has_next_probe = 1;
        p->next_probe = now + PROBE_STEP_DELAY_NS;
    }
    if (base_rate * (float)(p->limit + 1) >= target_rate * (TARGET_SATISFIED_RATIO_PCT / 100.0f) ||
        p->limit >= ceiling) {
        p->has_deficit_since = 0;
        return;
    }
    if (!p->has_deficit_since) {
        p->has_deficit_since = 1;
        p->deficit_since = now;
        return;
    }
    if (now - p->deficit_since < DEFICIT_DURATION_NS) return;
    if (p->has_next_probe && now < p->next_probe) return;
    p->probe_previous_limit = p->limit;
    p->probe_base_rate = base_rate;
    p->limit++;
    p->has_probe_until = 1;
    p->probe_until = now + PROBE_DURATION_NS;
    p->has_deficit_since = 0;
    p->output_credit = 0.0f;
}

fg_plan fg_pacer_plan(fg_pacer *p, uint64_t now_ns, size_t capacity,
                      uint64_t blocked_ns, uint64_t guest_interval_ns,
                      size_t multiplier_generations, float target_rate) {
    fg_plan none = {0, 0};
    const size_t max_generations = target_rate > 0.0f ? FG_MAX_GENERATIONS : multiplier_generations;
    const size_t ceiling = capacity < max_generations ? capacity : max_generations;
    if (ceiling == 0) {
        fg_pacer_reset(p);
        return none;
    }
    const size_t previous_generations = p->issued_generations;
    p->issued_generations = 0;
    if (!p->has_last_frame) {
        p->has_last_frame = 1;
        p->last_frame = now_ns;
        return none;
    }
    const uint64_t interval_ns = now_ns - p->last_frame;
    const float interval_seconds = seconds(interval_ns);
    p->last_frame = now_ns;
    if (interval_seconds <= 0.0f) {
        stabilize(p, now_ns);
        return none;
    }
    if (p->smoothed_interval > 0.0f) {
        float burst_threshold = (BURST_CADENCE_RATIO_MS / 1000.0f) / p->smoothed_interval;
        if (target_rate > 0.0f) {
            const float target = target_rate * (BURST_TARGET_RATIO_PCT / 100.0f);
            if (target > burst_threshold) burst_threshold = target;
        }
        if (1.0f / interval_seconds > burst_threshold) {
            defer_evaluations(p, interval_ns);
            p->output_credit = 0.0f;
            return none;
        }
    }
    if (interval_seconds > 1.0f / (float)MINIMUM_BASE_RATE) {
        stabilize(p, now_ns);
        return none;
    }
    p->smoothed_interval = p->smoothed_interval > 0.0f
                               ? p->smoothed_interval + (interval_seconds - p->smoothed_interval) * INTERVAL_SMOOTHING
                               : interval_seconds;
    const float blocked_seconds = seconds(blocked_ns);
    const float planned = planning_interval(interval_seconds, blocked_seconds, guest_interval_ns);
    p->planning_interval = p->planning_interval > 0.0f
                               ? p->planning_interval + (planned - p->planning_interval) * INTERVAL_SMOOTHING
                               : planned;
    if (previous_generations == 0) {
        const float measured = 1.0f / p->smoothed_interval;
        p->unloaded_base_rate = p->unloaded_base_rate > 0.0f
                                    ? p->unloaded_base_rate + (measured - p->unloaded_base_rate) * INTERVAL_SMOOTHING
                                    : measured;
    }
    if (p->has_stable_until) {
        if (now_ns < p->stable_until) {
            p->plan_frames++;
            p->plan_interval += interval_seconds;
            p->plan_blocked += blocked_seconds;
            return none;
        }
        p->has_stable_until = 0;
    }
    if (target_rate == 0.0f) {
        p->limit = multiplier_generations < ceiling ? multiplier_generations : ceiling;
        p->output_credit = 0.0f;
        p->issued_generations = p->limit;
        p->plan_frames++;
        p->plan_generations += (unsigned)p->limit;
        p->plan_interval += interval_seconds;
        p->plan_blocked += blocked_seconds;
        return (fg_plan){p->limit, p->limit > 0};
    }
    update_limit(p, now_ns, 1.0f / p->planning_interval, target_rate, ceiling);
    const size_t allowed = p->limit < ceiling ? p->limit : ceiling;
    const float desired_outputs = p->planning_interval * target_rate;
    if (allowed == 0 || desired_outputs <= 1.0f) {
        p->output_credit = 0.0f;
        p->plan_frames++;
        p->plan_interval += interval_seconds;
        p->plan_blocked += blocked_seconds;
        return none;
    }
    p->output_credit += desired_outputs;
    size_t outputs = (size_t)floorf(p->output_credit + CREDIT_EPSILON);
    if (outputs < 1) outputs = 1;
    size_t generations = outputs - 1;
    if (generations > allowed) generations = allowed;
    p->output_credit -= (float)(generations + 1);
    if (p->output_credit < 0.0f) p->output_credit = 0.0f;
    else if (generations == allowed && p->output_credit >= 1.0f) p->output_credit = fmodf(p->output_credit, 1.0f);
    p->issued_generations = generations;
    p->plan_frames++;
    p->plan_generations += (unsigned)generations;
    p->plan_interval += interval_seconds;
    p->plan_blocked += blocked_seconds;
    return (fg_plan){generations, 1};
}

