// Android port, frame generation: LSFG frame generation and Lichii's optical-flow
// interpolation, run on the presenting thread between game frames. The game's
// frame is copied into the chain, the chain makes the requested generated
// frames from the last two, and the presenter shows generated frames then the
// real one. Disabled unless env.txt sets DM_FG=1 (see settings.tsv).
#pragma once

#include "frame_gen_pacer.h"
#include "gfx_vk.h"

typedef struct {
    int active;                  // the chain ran; current and generated are valid
    int generations;             // generated frames this game frame (0..FG_MAX_GENERATIONS)
    vkimg_t *current;            // the real frame, copied into the chain
    vkimg_t *generated[FG_MAX_GENERATIONS];
} fg_prepared;

// Records the copies and frame-generation dispatches for this game frame in
// one submission, and returns the images to present. The source image has been
// read when it returns, so the game may draw into it again. now_ns is
// CLOCK_MONOTONIC, period and guest_interval_ns are the game's frame period
// (seconds, 0 unknown), blocked_ns the present wait since the last game frame,
// refresh_ns the display's refresh period (0 unknown). Returns 1 when active.
int fg_prepare(vkimg_t *source, uint64_t now_ns, double period, uint64_t blocked_ns,
               uint64_t guest_interval_ns, uint64_t refresh_ns, fg_prepared *out);

// The smoothed time between game frames in seconds, or 0 while unknown.
double fg_frame_interval(void);

// Frees the chain's GPU resources (the app exits, or the device is lost).
void fg_shutdown(void);
