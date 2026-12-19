/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Progress reporting: the caller's progress callback, and a
 *             MetaMonitor slot (https://github.com/YannChemin/MetaMonitor)
 *             written atomically (dot-prefixed temporary file, then
 *             rename), at most once per second, with the process id so a
 *             crash turns the bar red. Best effort: a missing spool never
 *             fails or slows the call.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "internal.h"
#include "json.h"

static int spool_dir(char *buf, size_t len)
{
    const char *e = getenv("METAMONITOR_SPOOL"), *x = getenv("XDG_RUNTIME_DIR");

    if (e && *e)
        snprintf(buf, len, "%s", e);
    else if (x && *x)
        snprintf(buf, len, "%s/metamonitor/slots", x);
    else
        snprintf(buf, len, "/run/user/%u/metamonitor/slots",
                 (unsigned)getuid());
    return 0;
}

/* Write one slot file (MetaMonitor JSON format). */
void mm_write(const char *slot, const char *name, double percent,
              const char *detail, const char *state)
{
    char dir[1024], tmp[1400], dst[1400];
    struct sbuf b;
    FILE *f;

    spool_dir(dir, sizeof(dir));
    if (mkdir(dir, 0700) && access(dir, W_OK))
        return;
    snprintf(tmp, sizeof(tmp), "%s/.%s.tmp", dir, slot);
    snprintf(dst, sizeof(dst), "%s/%s", dir, slot);
    sb_init(&b);
    sb_puts(&b, "{\"name\":");
    sb_jstr(&b, name, strlen(name));
    if (percent >= 0)
        sb_printf(&b, ",\"percent\":%.1f", percent);
    sb_puts(&b, ",\"detail\":");
    sb_jstr(&b, detail, strlen(detail));
    sb_printf(&b, ",\"state\":\"%s\",\"pid\":%d}\n", state, (int)getpid());
    if ((f = fopen(tmp, "w"))) {
        fputs(b.p, f);
        if (fclose(f) == 0)
            (void)rename(tmp, dst);
        else
            unlink(tmp);
    }
    sb_free(&b);
}

void prog_report(edcl_ctx *c, double fraction, const char *stage)
{
    double t;

    if (!c)
        return;
    if (c->progress)
        c->progress(c->user, fraction, stage);
    if (!c->metamonitor)
        return;
    t = now_seconds();
    if (t - c->mm_last < 1.0 && fraction < 1.0)
        return;
    c->mm_last = t;
    mm_write(c->mm_slot, "EarthDial (edcl)", 100.0 * fraction, stage,
             "running");
}

void prog_done(edcl_ctx *c, int ok, const char *detail)
{
    if (c && c->metamonitor)
        mm_write(c->mm_slot, "EarthDial (edcl)", ok ? 100.0 : -1.0, detail,
                 ok ? "done" : "failed");
}
