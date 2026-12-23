"""The frame-generation pacer (nxnative/dm/android/frame_gen_pacer.c), ported from Lichii's
FrameGenPacer, without Vulkan: fixed multiplier, display budget, hitches and target rate."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'nxnative/dm/android/frame_gen_pacer.c'
HEADER = ROOT / 'nxnative/dm/android/frame_gen_pacer.h'

HARNESS = r'''
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "frame_gen_pacer.h"

static fg_plan plan(fg_pacer *p, uint64_t t, uint64_t guest, size_t mult, float rate) {
    return fg_pacer_plan(p, t, FG_MAX_GENERATIONS, 0, guest, mult, rate);
}

static void fixed_multiplier(void) {
    fg_pacer p; fg_pacer_reset(&p);
    uint64_t t = 0;
    fg_plan g = plan(&p, t += 16666667, 16666667, 1, 0.0f);   // first frame: no interval yet
    assert(g.generations == 0);
    g = plan(&p, t += 16666667, 16666667, 1, 0.0f);
    assert(g.generations == 1 && g.warm);
    assert(fg_generations_without_waiting(g.generations, 1) == 0);      // 60 Hz display: no room
    assert(fg_generations_without_waiting(g.generations, 2) == 1);      // 120 Hz display: one room
    // a 33 ms game frame on a 120 Hz display has room for three generations
    g = plan(&p, t += 33333334, 33333334, 3, 0.0f);
    assert(g.generations == 3);
    assert(fg_generations_without_waiting(3, 4) == 3);
    assert(fg_generations_without_waiting(3, 3) == 2);
    assert(fg_generations_without_waiting(0, 4) == 0);
    assert(fg_generations_without_waiting(5, 0) == 0);
}

static void hitch_and_low_rate(void) {
    fg_pacer p; fg_pacer_reset(&p);
    uint64_t t = 0;
    plan(&p, t += 16666667, 16666667, 1, 0.0f);
    plan(&p, t += 16666667, 16666667, 1, 0.0f);
    // a 150 ms hitch (below 10 FPS) stabilizes for a second
    fg_plan g = plan(&p, t += 150000000, 16666667, 1, 0.0f);
    assert(g.generations == 0 && !g.warm);
    for (int i = 1; i < 60; i++) {
        g = plan(&p, t += 16666667, 16666667, 1, 0.0f);
        assert(g.generations == 0 && !g.warm);
    }
    g = plan(&p, t += 16666667, 16666667, 1, 0.0f);
    assert(g.generations == 1);   // after the second of grace: generating again
}

static void burst_skips(void) {
    fg_pacer p; fg_pacer_reset(&p);
    uint64_t t = 0;
    plan(&p, t += 16666667, 16666667, 1, 0.0f);
    plan(&p, t += 16666667, 16666667, 1, 0.0f);
    // a run of 4 ms frames (three times the smoothed rate) is a burst: generation waits
    for (int i = 0; i < 3; i++) {
        fg_plan g = plan(&p, t += 4000000, 16666667, 1, 0.0f);
        assert(g.generations == 0);
    }
}

static void target_rate(void) {
    fg_pacer p; fg_pacer_reset(&p);
    uint64_t t = 0;
    // 60 FPS game, 120 FPS target: the first second probes the limit, then one generation a frame
    plan(&p, t += 16666667, 16666667, 3, 120.0f);
    fg_plan g = plan(&p, t += 16666667, 16666667, 3, 120.0f);
    assert(g.generations == 0);   // the first output credit only covers the real frame
    int total = 0;
    for (int i = 0; i < 120; i++) {
        g = plan(&p, t += 16666667, 16666667, 3, 120.0f);
        total += (int)g.generations;
    }
    assert(total > 45 && total < 70);   // about 60 of the 120 frames, after the first second of probing
    // a 30 FPS target on a 60 FPS game generates nothing
    fg_pacer q; fg_pacer_reset(&q);
    t = 0;
    plan(&q, t += 16666667, 16666667, 3, 30.0f);
    for (int i = 0; i < 120; i++) {
        g = plan(&q, t += 16666667, 16666667, 3, 30.0f);
        assert(g.generations == 0);
    }
}

int main(void) {
    fixed_multiplier();
    hitch_and_low_rate();
    burst_skips();
    target_rate();
    puts("frame gen pacer ok");
    return 0;
}
'''


class FrameGenPacerTest(unittest.TestCase):
    def test_pacer_matches_the_reference_cases(self):
        cc = shutil.which('cc') or shutil.which('clang')
        if not cc:
            self.skipTest('a C compiler is required')
        self.assertTrue(SOURCE.is_file() and HEADER.is_file())
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'harness.c').write_text(HARNESS, encoding='utf-8')
            shutil.copy(SOURCE, d / SOURCE.name)
            shutil.copy(HEADER, d / HEADER.name)
            exe = d / ('harness.exe' if shutil.os.name == 'nt' else 'harness')
            build = subprocess.run([cc, '-std=c11', '-Wall', '-Wextra', '-I', str(d),
                                    str(d / 'harness.c'), str(d / SOURCE.name), '-lm', '-o', str(exe)],
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('frame gen pacer ok', run.stdout)


if __name__ == '__main__':
    unittest.main()
