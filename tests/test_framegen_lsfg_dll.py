"""The LSFG Lossless.dll reader (nxnative/dm/android/gfx_lsfg_dll.c) on a synthetic PE:
RCDATA shaders at id + 98 (fp32) are found, adopted and renumbered; the fp16 set is reported missing."""
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'nxnative/dm/android/gfx_lsfg_dll.c'
HEADER = ROOT / 'nxnative/dm/android/gfx_lsfg_dll.h'
IDS = [255, 256] + list(range(280, 303))
FP32 = 98


def spirv_module(binding):
    """A minimal module: two binding decorations (in reverse order), then OpFunction."""
    words = [0x07230203, 0x00010000, 0, 10, 0]
    words += [((4 << 16) | 71), 1, 34, 0]          # OpDecorate id 1 DescriptorSet 0
    words += [((4 << 16) | 71), 1, 33, binding]    # OpDecorate id 1 Binding <binding>
    words += [((4 << 16) | 71), 2, 33, 0]          # another binding: renumbering order
    words += [((3 << 16) | 54), 0, 0]              # OpFunction: declarations end
    return struct.pack(f'<{len(words)}I', *words)


def make_pe():
    resource_ids = [i + FP32 for i in IDS]
    blobs = {i: spirv_module(i % 3) for i in resource_ids}
    # One section at RVA 0x1000 / file offset 0x200.
    res = bytearray()
    root_at = 0
    type_at = root_at + 16 + 8
    # reserve the root, then the type directory, then per-shader name/language dirs and leaves.
    name_dirs = {}
    pos = type_at + 16 + len(resource_ids) * 8
    for sid in resource_ids:
        name_dirs[sid] = pos
        pos += 16 + 8
    leaves = {}
    for sid in resource_ids:
        leaves[sid] = pos
        pos += 8
    blobs_at = pos
    offsets = {}
    p = blobs_at
    for sid in resource_ids:
        offsets[sid] = p
        p += len(blobs[sid])
    res.extend(b'\0' * p)
    # root: one id entry, RT_RCDATA, directory
    struct.pack_into('<HH', res, root_at + 12, 0, 1)
    struct.pack_into('<II', res, root_at + 16, 10, type_at | 0x80000000)
    # type directory: one entry per shader id, each a directory
    struct.pack_into('<HH', res, type_at + 12, 0, len(resource_ids))
    for k, sid in enumerate(resource_ids):
        struct.pack_into('<II', res, type_at + 16 + k * 8, sid, name_dirs[sid] | 0x80000000)
    for sid in resource_ids:
        nd = name_dirs[sid]
        struct.pack_into('<HH', res, nd + 12, 0, 1)
        struct.pack_into('<II', res, nd + 16, 1, leaves[sid])
        struct.pack_into('<II', res, leaves[sid], 0x1000 + offsets[sid], len(blobs[sid]))
        res[offsets[sid]:offsets[sid] + len(blobs[sid])] = blobs[sid]
    # file: DOS header, PE32+ headers, one section
    pe = 0x80
    opt_size = 0xF0
    size = 0x200 + len(res)
    data = bytearray(size)
    data[0:2] = b'MZ'
    struct.pack_into('<I', data, 0x3C, pe)
    data[pe:pe + 4] = b'PE\0\0'
    struct.pack_into('<HHIIIHH', data, pe + 4, 0x8664, 1, 0, 0, 0, opt_size, 0x2022)
    opt = pe + 24
    struct.pack_into('<H', data, opt, 0x20B)
    struct.pack_into('<II', data, opt + 112 + 2 * 8, 0x1000, len(res))   # resource data directory
    sec = pe + 24 + opt_size
    data[sec:sec + 8] = b'.rsrc\0\0\0'
    struct.pack_into('<IIIIIIHHI', data, sec + 8, len(res), 0x1000, len(res), 0x200, 0, 0, 0, 0, 0x40000040)
    data[0x200:0x200 + len(res)] = res
    return bytes(data)


HARNESS = r'''
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "gfx_lsfg_dll.h"
int main(int argc, char **argv) {
    fg_lsfg_shaders s;
    fg_lsfg_status st = fg_lsfg_load_dll(argv[1], 0, &s);
    assert(st == FG_LSFG_OK && s.count == 25);
    for (int i = 0; i < s.count; i++) {
        uint32_t n = 0;
        assert(fg_lsfg_shader_spirv(&s, s.modules[i].id, &n) && n >= 5);
    }
    // The synthetic module's bindings (target 1 binding 2, target 2 binding 0) are renumbered in order.
    uint32_t nw = 0;
    const uint32_t *sp = fg_lsfg_shader_spirv(&s, 255, &nw);
    assert(sp);
    int one = -1, two = -1;
    for (uint32_t k = 5; k + 3 < nw;) {
        const uint32_t w = sp[k], len = w >> 16, op = w & 0xffff;
        if (!len) break;
        if (op == 54) break;
        if (op == 71 && len >= 4 && sp[k + 2] == 33) {
            if (sp[k + 1] == 1) one = (int)sp[k + 3];
            if (sp[k + 1] == 2) two = (int)sp[k + 3];
        }
        k += len;
    }
    assert(one == 1 && two == 0);
    fg_lsfg_free_shaders(&s);
    st = fg_lsfg_load_dll(argv[1], 1, &s);
    assert(st == FG_LSFG_MISSING && s.count == 0);
    puts("lsfg dll ok");
    return 0;
}
'''


class FrameGenLsfgDllTest(unittest.TestCase):
    def test_parses_a_synthetic_lossless_dll(self):
        cc = shutil.which('cc') or shutil.which('clang')
        if not cc:
            self.skipTest('a C compiler is required')
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'Lossless.dll').write_bytes(make_pe())
            (d / 'harness.c').write_text(HARNESS, encoding='utf-8')
            shutil.copy(SOURCE, d / SOURCE.name)
            shutil.copy(HEADER, d / HEADER.name)
            exe = d / ('harness.exe' if shutil.os.name == 'nt' else 'harness')
            build = subprocess.run([cc, '-std=c11', '-Wall', '-Wextra', '-I', str(d),
                                    str(d / 'harness.c'), str(d / SOURCE.name), '-o', str(exe)],
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe), str(d / 'Lossless.dll')], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('lsfg dll ok', run.stdout)


if __name__ == '__main__':
    unittest.main()
