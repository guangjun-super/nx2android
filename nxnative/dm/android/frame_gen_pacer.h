// Android port, frame generation: the pacing decision of Lichii's FrameGenPacer
// (src/video_core/renderer_vulkan/present/frame_gen_pacer.cpp), without Vulkan or
// settings so the host tests can run it. Times are CLOCK_MONOTONIC nanoseconds.
//
// A game frame can ask for a few generated frames. The pacer smooths the time
// between game frames, skips generations after hitches and below 10 FPS, and
// with a target rate starts with one generation and adds more while the game's
// own rate still fits the target. The caller removes the generations the display
// cannot take with fg_generations_without_waiting.
#pragma once

#include <stddef.h>
#include <stdint.h>

#define FG_MAX_GENERATIONS 3   // at most the 4x multiplier Lichii has

typedef struct {
    size_t generations;
    int warm;                  // the plan was made from a measured interval
} fg_plan;

typedef struct fg_pacer {
    int has_last_frame;
    uint64_t last_frame;
    int has_stable_until;
    int has_probe_until;
    int has_next_probe;
    int has_deficit_since;
    uint64_t stable_until, probe_until, next_probe, deficit_since;
    float smoothed_interval;   // seconds
    float planning_interval;   // seconds, blocking wait left out
    unsigned plan_frames;
    unsigned plan_generations;
    float plan_interval, plan_blocked;
    float output_credit;
    float probe_base_rate, unloaded_base_rate;
    size_t issued_generations;
    size_t probe_previous_limit;
    size_t limit;
    unsigned probe_failures;
} fg_pacer;

void fg_pacer_reset(fg_pacer *p);

// What the display can take of one game interval: one real frame plus the
// generations. free_frames is the output slots the interval has (display
// refreshes), so none are generated when the display holds every frame already.
size_t fg_generations_without_waiting(size_t planned, size_t free_frames);

// capacity: most extra frames this session can hold (FG_MAX_GENERATIONS).
// multiplier_generations: multiplier - 1, the fixed count when target_rate is 0.
// target_rate: 0 = the multiplier, otherwise the output FPS to head towards.
// guest_interval_ns: the game's requested frame interval (its period), 0 if
// unknown; blocked_ns: the time the caller waited for the display since the
// last call, left out of the planning interval as Lichii leaves out the wait
// for a present frame.
fg_plan fg_pacer_plan(fg_pacer *p, uint64_t now_ns, size_t capacity,
                      uint64_t blocked_ns, uint64_t guest_interval_ns,
                      size_t multiplier_generations, float target_rate);

float fg_pacer_smoothed_interval(const fg_pacer *p);

