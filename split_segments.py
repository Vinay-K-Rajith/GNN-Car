"""Split the combined NGSIM release into the six original 15-minute segments.

Why this exists.  The published results so far cover ONE segment (US-101
07:50-08:05).  A reviewer's first question is whether the leakage penalty is a
property of vehicle trajectory prediction or an accident of that quarter hour.
Answering it needs the other five segments, and the only maintained source is
the combined dump on data.transportation.gov, which concatenates every site and
period into a single CSV.

Two things must be got right, and both are the reason this is a separate pass
rather than a flag on the preprocessor:

1.  Vehicle_ID and Frame_ID are unique only WITHIN a segment.  Concatenating
    segments silently fuses distinct vehicles that share an ID and places
    unrelated rows in the same frame.  Every segment therefore stays in its own
    file and its own scene corpus; nothing is ever pooled.

2.  The combined CSV has no period column.  It is recovered exactly rather than
    guessed: within one period, frames are a uniform 10 Hz clock, so
        t0 = Global_Time - 100 ms * Frame_ID
    is invariant across every row of that period and differs between periods
    (each period restarts Frame_ID at 1 from a different wall-clock origin).
    Grouping on t0 is therefore an exact partition, not a heuristic on time
    ranges -- it cannot mis-assign a row even where periods abut with no gap,
    which is the case for the three US-101 periods.

Output is whitespace-delimited, headerless, and in the canonical 18-column
order, i.e. byte-compatible with the original NGSIM per-period .txt files.  That
keeps preprocess_v3.py untouched, so the segment already published and the five
new ones go through one identical code path.
"""
import argparse, os, sys
import numpy as np
import pandas as pd

# canonical order of the per-period .txt release; preprocess_v3.COLUMNS
CANON = ['Vehicle_ID', 'Frame_ID', 'Total_Frames', 'Global_Time',
         'Local_X', 'Local_Y', 'Global_X', 'Global_Y',
         'v_Length', 'v_Width', 'v_Class', 'v_Vel', 'v_Acc',
         'Lane_ID', 'Preceding', 'Following', 'Space_Headway', 'Time_Headway']

# only the freeway sites carry the car-following geometry this benchmark models;
# Lankershim and Peachtree are signalised arterials with a different task.
KEEP_LOCATIONS = {'us-101', 'i-80'}


def main(src, outdir, chunk):
    os.makedirs(outdir, exist_ok=True)
    need = CANON + ['Location']

    print(f'[split] streaming {src} in {chunk:,}-row chunks', flush=True)
    parts = {}
    nrows = 0
    ren = None
    for k, df in enumerate(pd.read_csv(src, chunksize=chunk, low_memory=False)):
        if k == 0:
            # The combined release does not use the same capitalisation as the
            # per-period .txt documentation -- it ships 'v_length' where the
            # canonical name is 'v_Length'.  Match case-insensitively rather
            # than hard-coding either spelling, so a future re-release that
            # flips the case of some other column does not silently strand this
            # stage (and with it every cross-segment result) on a FATAL exit.
            lut = {c.lower(): c for c in df.columns}
            missing = [c for c in need if c.lower() not in lut]
            if missing:
                sys.exit(f'[split] FATAL: source is missing columns {missing}\n'
                         f'        columns present: {list(df.columns)}')
            ren = {lut[c.lower()]: c for c in need}
            renamed = [f'{v}<-{k2}' for k2, v in ren.items() if k2 != v]
            if renamed:
                print(f'[split] column case normalised: {renamed}', flush=True)
        nrows += len(df)
        df = df[list(ren.keys())].rename(columns=ren)
        df = df[df['Location'].astype(str).str.strip().str.lower().isin(KEEP_LOCATIONS)]
        if df.empty:
            continue
        loc = df['Location'].astype(str).str.strip().str.lower()
        # exact period key: constant within a period, distinct between periods
        t0 = df['Global_Time'].astype('int64') - 100 * df['Frame_ID'].astype('int64')
        for key, sub in df.groupby([loc, t0], sort=False):
            parts.setdefault(key, []).append(sub[CANON])
        if (k + 1) % 10 == 0:
            print(f'[split]   {nrows:,} rows read, {len(parts)} periods seen', flush=True)

    print(f'[split] {nrows:,} rows read; {len(parts)} (site, period) groups', flush=True)
    if not parts:
        sys.exit('[split] FATAL: no rows survived the Location filter')

    # name periods by site and chronological order, so filenames are stable and
    # self-describing regardless of the order chunks happened to arrive in
    rows = []
    for (loc, t0), frames in parts.items():
        df = pd.concat(frames, ignore_index=True)
        rows.append((loc, int(t0), df))
    rows.sort(key=lambda r: (r[0], r[1]))

    manifest = []
    seen = {}
    for loc, t0, df in rows:
        i = seen.get(loc, 0) + 1
        seen[loc] = i
        start = pd.to_datetime(t0 + 100, unit='ms')          # frame 1 wall clock
        name = f'{loc}_p{i}'
        path = os.path.join(outdir, f'{name}.txt')
        df = df.sort_values(['Vehicle_ID', 'Frame_ID'])
        # %g would round Global_Time (a 13-digit epoch) into uselessness
        df.to_csv(path, sep=' ', header=False, index=False, float_format='%.6f')
        mb = os.path.getsize(path) / 1e6
        line = (f'{name:12s} rows={len(df):>9,}  vehicles={df.Vehicle_ID.nunique():>6,}  '
                f'frames={df.Frame_ID.nunique():>6,}  start={start}  {mb:7.1f} MB')
        print('[split] ' + line, flush=True)
        manifest.append((name, path, len(df), int(df.Vehicle_ID.nunique()), str(start)))

    with open(os.path.join(outdir, 'MANIFEST.txt'), 'w', encoding='utf-8') as f:
        for m in manifest:
            f.write('\t'.join(str(x) for x in m) + '\n')

    n = len(manifest)
    if n != 6:
        print(f'[split] WARNING: expected 6 freeway periods, produced {n}. '
              f'Downstream stages will use whatever was produced.', flush=True)
    print(f'[split] wrote {n} segment files -> {outdir}', flush=True)
    print('[split] SPLIT DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--chunk', type=int, default=2_000_000)
    a = ap.parse_args()
    main(a.src, a.outdir, a.chunk)
