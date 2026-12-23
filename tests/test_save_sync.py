"""Cloud-save DMSYNC1 packing and folder sync, through the real host save_sync.c.

These run on a Mac with the host APIs save_sync.c uses (CommonCrypto, clonefile, renamex_np, xattr); the Android
host build compiles the same file with the NDK. The commands are small processes, one per game session, as the
host's sync state is once per process.
"""
import hashlib
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TITLE = '0100abc000000001'
TITLE_UP = TITLE.upper()
MAGIC = b'DMSYNC1\n'
END = b'DMSYNCE\n'
HEADER = 8 + 4 + 4 + 32 + 8 + 24 + 64


def dmsync(entries, title=TITLE_UP, device='PythonTest', saved=1700000000):
    """A DMSYNC1 archive built from the documented layout, not by the code under test."""
    body = b''
    sha = hashlib.sha256()
    for kind, path, guest, data, mtime in entries:
        h = struct.pack('<BBHHHQq', kind, 0, len(path.encode()), len(guest.encode()), 0, len(data), mtime)
        sha.update(h[:16] + path.encode() + guest.encode() + data)
        body += h + path.encode() + guest.encode() + data
    header = bytearray(HEADER)
    header[:8] = MAGIC
    struct.pack_into('<II', header, 8, 1, len(entries))
    header[16:48] = sha.hexdigest()[:32].encode()
    struct.pack_into('<q', header, 48, saved)
    t, d = title.upper().encode(), device.encode()
    header[56:56 + len(t)] = t
    header[80:80 + len(d)] = d
    return bytes(header) + body + END


def parse_dmsync(data):
    """Parse and verify the DMSYNC1 layout; returns (header fields, entries)."""
    assert data[:8] == MAGIC, data[:8]
    version, count = struct.unpack_from('<II', data, 8)
    assert version == 1
    hash_hex = data[16:48].decode()
    saved = struct.unpack_from('<q', data, 48)[0]
    title = data[56:80].split(b'\0', 1)[0].decode()
    device = data[80:144].split(b'\0', 1)[0].decode()
    pos, sha, entries = HEADER, hashlib.sha256(), []
    for _ in range(count):
        h = data[pos:pos + 24]
        pos += 24
        kind, _, pl, gl, _, size, mtime = struct.unpack('<BBHHHQq', h)
        path = data[pos:pos + pl]
        pos += pl
        guest = data[pos:pos + gl]
        pos += gl
        body = data[pos:pos + size]
        pos += size
        sha.update(h[:16] + path + guest + body)
        entries.append((kind, path, guest, body, mtime))
    assert data[pos:pos + 8] == END and pos + 8 == len(data), (data[pos:pos + 8], pos, len(data))
    assert sha.hexdigest()[:32] == hash_hex, (sha.hexdigest()[:32], hash_hex)
    return dict(version=version, count=count, hash=hash_hex, saved=saved, title=title, device=device), entries


def xattr_write(path, name, value):
    subprocess.run(['xattr', '-w', name, value, str(path)], check=True)


def xattr_read(path, name):
    return subprocess.run(['xattr', '-p', name, str(path)], check=True, capture_output=True, text=True).stdout.strip()


@unittest.skipUnless(sys.platform == 'darwin' and shutil.which('cc'), 'needs a Mac host compiler for the Apple system calls save_sync.c uses')
class SaveSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='nx2a-save-sync-test-')
        cls.addClassCleanup(cls.tmp.cleanup)
        exe = pathlib.Path(cls.tmp.name) / 'save_sync_cli'
        r = subprocess.run(
            ['cc', '-std=gnu11', '-O1', '-g', '-Wall', '-Wextra', '-Wno-unused-parameter', '-Wno-unused-function',
             '-Wno-unknown-attributes', '-I', str(ROOT / 'nxnative/dm/host'), str(ROOT / 'tests/save_sync_cli.c'),
             str(ROOT / 'nxnative/dm/host/save_sync.c'), '-pthread', '-o', str(exe)],
            capture_output=True, text=True, timeout=120)
        if r.returncode:
            raise AssertionError(f'cc failed:\n{r.stdout}\n{r.stderr}')
        cls.exe = exe

    def run_cli(self, *args, check=True):
        r = subprocess.run([str(self.exe), *map(str, args)], capture_output=True, text=True, timeout=60)
        if check and r.returncode:
            self.fail(f'{" ".join(map(str, args))}: exit {r.returncode}\n{r.stdout}\n{r.stderr}')
        return r

    @staticmethod
    def make_save(root, name, content, mtime):
        d = root / name
        (d / 'save' / 'sub').mkdir(parents=True, exist_ok=True)
        (d / 'save' / 'game.dat').write_text(content, encoding='utf-8')
        (d / 'save' / 'sub' / 'part.bin').write_bytes(b'\x00\x01part')
        (d / 'save_device').mkdir()
        (d / 'save_device' / 'device.bin').write_bytes(b'dev')
        for p in [d / 'save/game.dat', d / 'save/sub/part.bin', d / 'save_device/device.bin']:
            p.touch()   # let the packer see the parent folders even if the file is empty
        for p in [d / 'save/game.dat', d / 'save/sub/part.bin', d / 'save_device/device.bin']:
            os.utime(p, (mtime, mtime))
        return d

    def test_pack_read_and_format(self):
        t = pathlib.Path(self.tmp.name) / self.id().rsplit('.', 1)[-1]
        t.mkdir()
        save = self.make_save(t, 'A', 'alpha', 1000000000)
        xattr_write(save / 'save' / 'game.dat', 'org.d2rmobile.guest-name', 'Game.dat')
        bundle = t / 'save.dmsync'
        out = self.run_cli('pack', save / 'save', TITLE, bundle).stdout
        scans = [l for l in out.splitlines() if l.startswith('scan hash=')]
        packs = [l for l in out.splitlines() if l.startswith('pack hash=')]
        self.assertEqual(len(scans), 1, out)
        self.assertEqual(len(packs), 1, out)
        meta, entries = parse_dmsync(bundle.read_bytes())
        self.assertEqual(meta['title'], TITLE_UP)
        self.assertEqual(meta['count'], len(entries))
        self.assertTrue(meta['hash'])
        self.assertEqual(meta['hash'], scans[0].split()[1].split('=')[1])
        self.assertEqual(meta['hash'], packs[0].split()[1].split('=')[1])
        paths = [e[1].decode() for e in entries]
        self.assertIn('save/game.dat', paths)
        self.assertIn('save/sub/part.bin', paths)
        self.assertIn('save_device/device.bin', paths)
        self.assertIn('Game.dat', [e[2].decode() for e in entries])
        self.assertTrue(all(p.startswith(('save/', 'save_device/')) for p in paths))
        self.assertTrue(all(e[0] in (1, 2) for e in entries))   # the kinds NX2Apple's CloudSaveArchive accepts

        outdir = t / 'unpacked'
        self.run_cli('read', bundle, outdir)
        self.assertEqual((outdir / 'save' / 'game.dat').read_text(), 'alpha')
        self.assertEqual((outdir / 'save' / 'sub' / 'part.bin').read_bytes(), b'\x00\x01part')
        self.assertEqual((outdir / 'save_device' / 'device.bin').read_bytes(), b'dev')
        self.assertEqual(xattr_read(outdir / 'save' / 'game.dat', 'org.d2rmobile.guest-name'), 'Game.dat')

        data = bundle.read_bytes()
        for bad, name in [(data[:-1], 'cut'), (data + b'\0', 'extra'), (data[:200] + bytes([data[200] ^ 1]) + data[201:], 'flipped')]:
            p = t / f'{name}.dmsync'
            p.write_bytes(bad)
            r = self.run_cli('read', p, t / f'out-{name}', check=False)
            self.assertNotEqual(r.returncode, 0, name)
            self.assertIn('result=1', r.stdout, name)

    def test_reads_archive_built_from_the_documented_layout(self):
        t = pathlib.Path(self.tmp.name) / self.id().rsplit('.', 1)[-1]
        t.mkdir()
        bundle = t / 'python.dmsync'
        entries = [(1, 'save/sub', '', b'', 1700000000),
                   (2, 'save/sub/file.txt', 'File.txt', b'from python', 1700000000),
                   (2, 'save_device/device.dat', '', b'dev', 1700000000)]
        bundle.write_bytes(dmsync(entries))
        outdir = t / 'out'
        r = self.run_cli('read', bundle, outdir)
        self.assertIn('result=0', r.stdout)
        self.assertEqual((outdir / 'save' / 'sub' / 'file.txt').read_bytes(), b'from python')
        self.assertEqual((outdir / 'save_device' / 'device.dat').read_bytes(), b'dev')
        self.assertEqual(xattr_read(outdir / 'save' / 'sub' / 'file.txt', 'org.d2rmobile.guest-name'), 'File.txt')

    def test_cloud_send_pull_and_commit(self):
        t = pathlib.Path(self.tmp.name) / self.id().rsplit('.', 1)[-1]
        t.mkdir()
        cloud = t / 'cloud'
        cloud.mkdir()
        a, b = t / 'A', t / 'B'
        self.make_save(t, 'A', 'alpha', 1000000000)
        self.make_save(t, 'B', '', 1000000000)   # empty folders: B has no save yet
        (b / 'save' / 'game.dat').unlink()
        (b / 'save' / 'sub' / 'part.bin').unlink()
        (b / 'save_device' / 'device.bin').unlink()

        self.run_cli('session', a / 'save', cloud, TITLE, '-', '-', '-')
        cloud_file = cloud / TITLE_UP / 'save.dmsync'
        self.assertTrue(cloud_file.exists())
        meta, entries = parse_dmsync(cloud_file.read_bytes())
        self.assertEqual(meta['title'], TITLE_UP)
        self.assertIn(b'alpha', [e[3] for e in entries])

        self.run_cli('session', b / 'save', cloud, TITLE, '-', '-', '-')
        self.assertEqual((b / 'save' / 'game.dat').read_text(), 'alpha')
        self.assertEqual((b / 'save_device' / 'device.bin').read_bytes(), b'dev')

        self.run_cli('session', b / 'save', cloud, TITLE, '-', 'game.dat', 'bravo')
        self.assertIn(b'bravo', [e[3] for e in parse_dmsync(cloud_file.read_bytes())[1]])

    def test_conflict_choices_and_report(self):
        t = pathlib.Path(self.tmp.name) / self.id().rsplit('.', 1)[-1]
        t.mkdir()
        cloud = t / 'cloud'
        cloud.mkdir()
        a, b = t / 'A', t / 'B'
        self.make_save(t, 'A', 'a0', 1000000000)
        self.make_save(t, 'B', '', 1000000000)
        (b / 'save' / 'game.dat').unlink()
        (b / 'save' / 'sub' / 'part.bin').unlink()
        (b / 'save_device' / 'device.bin').unlink()
        cloud_file = cloud / TITLE_UP / 'save.dmsync'

        self.run_cli('session', a / 'save', cloud, TITLE, '-', '-', '-')
        self.run_cli('session', b / 'save', cloud, TITLE, '-', '-', '-')
        self.run_cli('session', b / 'save', cloud, TITLE, '-', 'game.dat', 'b1')

        (a / 'save' / 'game.dat').write_text('a2', encoding='utf-8')
        report = self.run_cli('report', a / 'save', cloud, TITLE, '1000').stdout
        self.assertIn('cloud=1', report)
        self.assertIn('conflict=1', report)
        cloud_hash = parse_dmsync(cloud_file.read_bytes())[0]['hash']

        self.run_cli('session', a / 'save', cloud, TITLE, 'ask', '-', '-')
        self.assertEqual((a / 'save' / 'game.dat').read_text(), 'a2')
        self.assertEqual(parse_dmsync(cloud_file.read_bytes())[0]['hash'], cloud_hash)

        self.run_cli('session', a / 'save', cloud, TITLE, 'cloud:' + cloud_hash, '-', '-')
        self.assertEqual((a / 'save' / 'game.dat').read_text(), 'b1')
        backups = a / 'save-backups'
        self.assertTrue(backups.is_dir())
        self.assertTrue(any(p.name.endswith(' local') for p in backups.iterdir()), list(backups.iterdir()))

    def test_decision_table(self):
        h = lambda ch: ch * 32
        cases = [
            (h('a'), '', h('a'), 1, 2, 0, 0, 0),
            (h('a'), h('a'), h('b'), 1, 2, 0, 1, 0),
            (h('b'), h('a'), h('a'), 1, 2, 0, 2, 0),
            (h('b'), h('a'), h('c'), 1, 2, 0, 1, 1),
            (h('b'), h('a'), h('c'), 2, 1, 0, 2, 1),
            (h('b'), h('a'), h('c'), 1, 2, 1, 3, 1),
        ]
        for local, base, remote, ls, rs, ask, way, both in cases:
            out = self.run_cli('decide', local, base, remote, ls, rs, ask).stdout
            self.assertIn(f'way={way} both={both}', out, (local, base, remote, ls, rs, ask, out))


if __name__ == '__main__':
    unittest.main()
