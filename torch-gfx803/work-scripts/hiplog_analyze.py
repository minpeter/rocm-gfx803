"""Read the HIP-runtime log of the paint logging probe (paint-probe5) against the kernel's fault lines, on one clock.

Rules (lead): kernel lines scoped to the probe's own pid; runtime lines scoped to the same pid; host-side enqueue lines
are not GPU dispatch or completion, so the nearest host line does not identify the faulting kernel; addresses are
compared exactly as printed (byte VA = page << 12); truncated or missing fields are reported as INCOMPLETE.

The log is streamed, never loaded whole. Output: every runtime line in [first fault - BEFORE s, last fault + AFTER s],
plus every runtime-logged allocation/free whose printed address range covers a fault VA, anywhere in the log.

  python3 hiplog_analyze.py <probe dir> <out.json> [BEFORE=3.0] [AFTER=0.5]
"""
import json
import os
import re
import sys
from typing import Any

LINE = re.compile(r'^:(\d):(.*?):\s*(\d+)\s*: (\d+) us: \[pid:(\d+) tid:\s*(0x[0-9a-f]+)\] (.*)$')
RANGE = re.compile(r'(?:ptr|obj|VM)\s*\[\s*(?:0x)?([0-9a-fA-F]+)\s*[-,]\s*(?:0x)?([0-9a-fA-F]+)\s*\]')
HEX = re.compile(r'0x[0-9a-fA-F]{6,}')


def faults(path, pid):
    out: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in open(path):
        m = re.search(r'^\[\s*([\d.]+)\].*GPU fault detected: \d+ (0x[0-9a-f]+) for process \S+ pid (\d+)', line)
        if m:
            cur = {'mono': float(m.group(1)), 'pid': int(m.group(3))}
            out.append(cur)
            continue
        m = re.search(r"VM fault \((0x[0-9a-f]+), vmid (\d+), pasid (\d+)\) at page (\d+), (\w+) from '(\w+)'", line)
        if m and cur is not None:
            cur.update(page=int(m.group(4)), va=int(m.group(4)) << 12, access=m.group(5), client=m.group(6))
    return [f for f in out if f['pid'] == pid and 'va' in f]


def main(probe, out, before='3.0', after='0.5'):
    report = json.load(open(os.path.join(probe, 'character', 'paint_boundary.json')))
    pid = report['process']['pid']
    flt = faults(os.path.join(probe, 'logs', 'kernel_faults_monotonic.txt'), pid)
    summary = json.load(open(os.path.join(probe, 'logs', 'hip_runtime.log.summary.json')))
    result: dict[str, Any] = {'pid': pid, 'faults': flt, 'log_summary': summary,
              'log_status': 'INCOMPLETE (truncated at the cap)' if summary.get('truncated') else 'complete up to EOF',
              'window': None, 'window_lines': [], 'covering_ranges': [], 'other_pid_lines': 0, 'unparsed_lines': 0,
              'lines': 0, 'first_us': None, 'last_us': None}
    if flt:
        lo = min(f['mono'] for f in flt) - float(before)
        hi = max(f['mono'] for f in flt) + float(after)
        result['window'] = [lo, hi]
    vas = [f['va'] for f in flt]
    with open(os.path.join(probe, 'logs', 'hip_runtime.log'), errors='replace') as f:
        for raw in f:
            result['lines'] += 1
            m = LINE.match(raw.rstrip('\n'))
            if not m:
                result['unparsed_lines'] += 1
                continue
            level, src, lineno, us, lpid, tid, msg = m.groups()
            if int(lpid) != pid:
                result['other_pid_lines'] += 1
                continue
            t = int(us) / 1e6
            result['first_us'] = result['first_us'] or int(us)
            result['last_us'] = int(us)
            for a, b in RANGE.findall(msg):
                a, b = int(a, 16), int(b, 16)
                for va in vas:
                    if a <= va < b:
                        result['covering_ranges'].append({'mono': t, 'tid': tid, 'va': hex(va), 'range': [hex(a), hex(b)],
                                                          'msg': msg[:300]})
            if result['window'] and result['window'][0] <= t <= result['window'][1]:
                if len(result['window_lines']) < 20000:
                    result['window_lines'].append({'mono': t, 'level': int(level), 'tid': tid, 'msg': msg[:400],
                                                   'hex': HEX.findall(msg)[:8]})
    if len(result['window_lines']) >= 20000:
        result['window_lines_status'] = 'INCOMPLETE (kept the first 20000 lines of the window)'
    with open(out, 'w') as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: result[k] for k in ('pid', 'log_status', 'window', 'lines', 'unparsed_lines', 'other_pid_lines')}))
    print('faults', [(round(x['mono'], 6), hex(x['va']), x['client']) for x in flt])
    print('window lines', len(result['window_lines']), 'covering ranges', len(result['covering_ranges']))
    for c in result['covering_ranges'][:20]:
        print('  cover', round(c['mono'], 6), c['va'], c['range'], c['msg'][:140])


if __name__ == '__main__':
    main(*sys.argv[1:])
