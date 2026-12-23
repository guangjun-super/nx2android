"""The pause menu's frame-generation settings: settings.txt keeps plain lowercase keys, not DM_* names, and
the app writes the effective values to the host's DM_FG* env variables (the values gfx_framegen.c reads)."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csrc  # noqa: E402
import host_cc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'nxnative/dm/android/front_android.c'


class FrameGenMenuSettings(unittest.TestCase):
    def test_plain_settings_keys_and_actions(self):
        cc = shutil.which('cc') or shutil.which('clang')
        if not cc:
            self.skipTest('a C compiler is required')
        if not host_cc.posix():
            self.skipTest('a POSIX host C compiler with setenv is required')
        front = SOURCE.read_text(encoding='utf-8')
        # settings.txt's keys are plain lowercase words (overlay=, sr=, display=...); the DM_* names are env.txt/host switches.
        for line in ('sscanf(line, "framegen=%d"', 'sscanf(line, "fg_type=%d"',
                     'sscanf(line, "fg_mult=%d"', 'sscanf(line, "fg_target=%d"',
                     'sscanf(line, "fg_flow=%d"', '!strncmp(line, "fg_dll=", 7)'):
            self.assertIn(line, front)
        self.assertIn('fprintf(f, "framegen=%d\\nfg_type=%d\\nfg_mult=%d\\nfg_target=%d\\nfg_flow=%d\\n"', front)
        self.assertIn('if (g_fg_dll_seen) fprintf(f, "fg_dll=%s\\n"', front)
        self.assertNotIn('sscanf(line, "DM_FG', front)
        harness = r'''
#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static _Atomic int g_set_fg, g_set_fg_type, g_set_fg_mult = 2, g_set_fg_target, g_set_fg_flow = 75, g_fps_ver;
static char g_set_fg_dll[512];
static void dm_haptics_android_tap(void) {}
static void dm_overlay_redraw(void) {}
''' + csrc.function(front, 'static int fg_env_int(') + csrc.function(front, 'static void fg_set_env(') + csrc.function(front, 'static void fg_env_sync_all(') + csrc.function(front, 'static void menu_fg(') + csrc.function(front, 'static void menu_fg_type(') + csrc.function(front, 'static void menu_fg_mult(') + csrc.function(front, 'static void menu_fg_target(') + r'''
int main(void) {
    unsetenv("DM_FG"); unsetenv("DM_FG_TYPE"); unsetenv("DM_FG_MULT"); unsetenv("DM_FG_TARGET"); unsetenv("DM_FG_FLOW");
    assert(fg_env_int("DM_FG", 0) == 0 && fg_env_int("DM_FG_MULT", 2) == 2);
    setenv("DM_FG_MULT", "3", 1);
    assert(fg_env_int("DM_FG_MULT", 2) == 3);
    unsetenv("DM_FG_MULT");
    atomic_store(&g_set_fg, 1);
    snprintf(g_set_fg_dll, sizeof g_set_fg_dll, "%s", "/x/Lossless.dll");
    fg_env_sync_all();
    assert(!strcmp(getenv("DM_FG_DLL"), "/x/Lossless.dll"));
    assert(!strcmp(getenv("DM_FG"), "1") && !strcmp(getenv("DM_FG_TYPE"), "0"));
    assert(!strcmp(getenv("DM_FG_MULT"), "2") && !strcmp(getenv("DM_FG_TARGET"), "0") && !strcmp(getenv("DM_FG_FLOW"), "75"));
    int ver = atomic_load(&g_fps_ver);
    menu_fg(1);
    assert(atomic_load(&g_set_fg) == 1 && atomic_load(&g_fps_ver) == ver);   // no change, no redraw count
    menu_fg(0);
    assert(atomic_load(&g_set_fg) == 0 && !strcmp(getenv("DM_FG"), "0") && atomic_load(&g_fps_ver) == ++ver);
    menu_fg_type(1);
    assert(atomic_load(&g_set_fg_type) == 1 && !strcmp(getenv("DM_FG_TYPE"), "1") && atomic_load(&g_fps_ver) == ++ver);
    menu_fg_mult(9);
    assert(atomic_load(&g_set_fg_mult) == 4 && !strcmp(getenv("DM_FG_MULT"), "4") && atomic_load(&g_fps_ver) == ++ver);
    menu_fg_mult(1);
    assert(atomic_load(&g_set_fg_mult) == 2 && !strcmp(getenv("DM_FG_MULT"), "2") && atomic_load(&g_fps_ver) == ++ver);
    menu_fg_target(30);
    assert(atomic_load(&g_set_fg_target) == 30 && !strcmp(getenv("DM_FG_TARGET"), "30") && atomic_load(&g_fps_ver) == ++ver);
    menu_fg_target(-5);
    assert(atomic_load(&g_set_fg_target) == 0 && !strcmp(getenv("DM_FG_TARGET"), "0") && atomic_load(&g_fps_ver) == ++ver);
    menu_fg_target(300);
    assert(atomic_load(&g_set_fg_target) == 240 && !strcmp(getenv("DM_FG_TARGET"), "240") && atomic_load(&g_fps_ver) == ++ver);
    puts("frame gen menu ok");
    return 0;
}
'''
        with tempfile.TemporaryDirectory(prefix='nx2a_framegen_menu_') as tmp:
            tmp = Path(tmp)
            src, exe = tmp / 'check.c', tmp / 'check'
            src.write_text(harness, encoding='utf-8')
            build = subprocess.run([cc, '-std=gnu11', '-Wall', '-Wextra', '-Werror', str(src), '-lm', '-o', str(exe)],
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('frame gen menu ok', run.stdout)


if __name__ == '__main__':
    unittest.main()
