// Small command-line driver for dm/host/save_sync.c, used by tests/test_save_sync.py.
// It exercises the same functions the Android front end and host use, with an ordinary folder standing in for the synced folder.
#include "save_sync.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int fail(const char *what) {
    fprintf(stderr, "%s: %s\n", what, strerror(errno));
    return 1;
}

static int mkdirs(const char *path) {
    char p[4096];
    if (snprintf(p, sizeof p, "%s", path) >= (int)sizeof p) { errno = ENAMETOOLONG; return -1; }
    for (char *s = p + 1; *s; s++) if (*s == '/') { *s = 0; mkdir(p, 0755); *s = '/'; }
    return mkdir(p, 0755) && errno != EEXIST ? -1 : 0;
}

static int write_file(const char *path, const char *text) {
    char dir[4096]; if (snprintf(dir, sizeof dir, "%s", path) >= (int)sizeof dir) { errno = ENAMETOOLONG; return -1; }
    char *slash = strrchr(dir, '/'); if (slash) { *slash = 0; if (mkdirs(dir)) return -1; }
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    size_t n = strlen(text);
    int failed = fwrite(text, 1, n, f) != n;
    if (fclose(f)) failed = 1;
    if (failed) errno = EIO;
    return failed ? -1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s pack|read|session|report|decide ...\n", argv[0]); return 2; }
    if (!strcmp(argv[1], "pack")) {
        if (argc != 5) return 2;
        ss_meta m;
        if (ss_scan(argv[2], &m)) return fail("ss_scan");
        printf("scan hash=%s files=%d saved=%lld\n", m.hash, m.files, (long long)m.saved);
        if (ss_pack(argv[2], argv[3], argv[4], &m)) return fail("ss_pack");
        printf("pack hash=%s files=%d saved=%lld title=%s device=%s\n", m.hash, m.files, (long long)m.saved, m.title, m.device);
        return 0;
    }
    if (!strcmp(argv[1], "read")) {
        if (argc != 4) return 2;
        ss_meta m;
        int r = ss_read(argv[2], strcmp(argv[3], "-") ? argv[3] : NULL, &m);
        printf("read result=%d hash=%s files=%d saved=%lld title=%s device=%s\n", r, m.hash, m.files, (long long)m.saved, m.title, m.device);
        return r == SS_READ_OK ? 0 : 1;
    }
    if (!strcmp(argv[1], "session")) {
        // session <save> <cloud> <title> <choice|-> <write relative path|-> <content|-> [wait_ms]
        if (argc < 8 || argc > 9) return 2;
        setenv("DM_SAVE_SYNC", argv[3], 1);
        if (strcmp(argv[5], "-")) setenv("DM_SAVE_SYNC_CHOICE", argv[5], 1);
        else unsetenv("DM_SAVE_SYNC_CHOICE");
        int timeout = argc == 9 ? atoi(argv[8]) : 15000;
        int r = save_sync_mount(argv[2], argv[4]);
        printf("mount=%d\n", r);
        if (r != 0) return 1;
        int settled = save_sync_flush(timeout);
        printf("settle=%d\n", settled);
        if (strcmp(argv[6], "-")) {
            char p[4096];
            if (snprintf(p, sizeof p, "%s/%s", argv[2], argv[6]) >= (int)sizeof p) { errno = ENAMETOOLONG; return fail("write path"); }
            if (write_file(p, argv[7])) return fail("write save file");
            save_sync_committed();
        }
        int flushed = save_sync_flush(timeout);
        printf("flush=%d\n", flushed);
        return 0;
    }
    if (!strcmp(argv[1], "report")) {
        if (argc != 6) return 2;
        setenv("DM_SAVE_SYNC", argv[3], 1);
        char out[4096];
        int r = save_sync_report(argv[2], argv[4], NULL, atoi(argv[5]), out, sizeof out);
        printf("report result=%d %s\n", r, out);
        return r == 0 ? 0 : 1;
    }
    if (!strcmp(argv[1], "decide")) {
        if (argc != 8) return 2;
        int both = 0;
        ss_way w = ss_decide(argv[2], argv[3], argv[4], strtoll(argv[5], NULL, 10), strtoll(argv[6], NULL, 10), atoi(argv[7]), &both);
        printf("decide way=%d both=%d\n", (int)w, both);
        return 0;
    }
    fprintf(stderr, "unknown command: %s\n", argv[1]);
    return 2;
}
