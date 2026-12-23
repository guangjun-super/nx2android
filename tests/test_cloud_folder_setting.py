"""The pause-menu Cloud folder value: its settings.txt line parsing and writing, through the real source lines."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csrc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class CloudFolderSetting(unittest.TestCase):
    def test_cloud_folder_line(self):
        cc = shutil.which('cc') or shutil.which('clang')
        if not cc:
            self.skipTest('a C compiler is required')
        front = csrc.read('nxnative/dm/android/front_android.c')
        start = front.index('        else if (!strncmp(line, "cloud_folder=", 13))')
        end = front.index('        else if (sscanf(line, "labels=%d"', start)
        branch = front[start:end]
        write = next(l.strip() for l in front.splitlines() if 'if (g_cloud_folder_seen) fprintf(f, "cloud_folder=' in l)
        code = r'''
#include <assert.h>
#include <stdio.h>
#include <string.h>
static char g_cloud_folder[512];
static int g_cloud_folder_seen;
static void parse(const char *input) {
    char line[600]; snprintf(line, sizeof line, "%s", input); if (0) {}
''' + branch + r'''
}
static void write_line(FILE *f) {
''' + '    ' + write + r'''
}
int main(int argc, char **argv) {
    assert(argc == 2);
    g_cloud_folder_seen = 0; g_cloud_folder[0] = 0;
    parse("cloud_folder=/sdcard/Documents/NX2A-Saves\n");
    assert(g_cloud_folder_seen == 1 && !strcmp(g_cloud_folder, "/sdcard/Documents/NX2A-Saves"));
    parse("cloud_folder=\r\n");
    assert(g_cloud_folder_seen == 1 && !g_cloud_folder[0]);
    parse("cloud_folder=/sdcard/A folder/with spaces\n");
    assert(!strcmp(g_cloud_folder, "/sdcard/A folder/with spaces"));
    g_cloud_folder_seen = 0; g_cloud_folder[0] = 0;
    parse("labels=1\n");
    assert(g_cloud_folder_seen == 0 && !g_cloud_folder[0]);
    char buf[700]; FILE *f = fopen(argv[1], "w+b"); assert(f);
    write_line(f); long n = ftell(f); assert(n == 0);   // no choice in the menu yet: env.txt's DM_SAVE_SYNC still counts
    g_cloud_folder_seen = 1; snprintf(g_cloud_folder, sizeof g_cloud_folder, "%s", "/sdcard/Documents/NX2A-Saves");
    write_line(f); fflush(f); long m = ftell(f); rewind(f);
    assert(fread(buf, 1, (size_t)m, f) == (size_t)m); buf[m] = 0; fclose(f);
    assert(!strcmp(buf, "cloud_folder=/sdcard/Documents/NX2A-Saves\n"));
    return 0;
}
'''
        with tempfile.TemporaryDirectory(prefix='nx2a_cloud_folder_') as tmp:
            src, exe = Path(tmp) / 'check.c', Path(tmp) / 'check'
            src.write_text(code, encoding='utf-8')
            r = subprocess.run([cc, '-std=gnu11', '-Wall', '-Wextra', '-Werror', str(src), '-o', str(exe)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            r = subprocess.run([str(exe), str(Path(tmp) / 'settings.txt')], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == '__main__':
    unittest.main()
