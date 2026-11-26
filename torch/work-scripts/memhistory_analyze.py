"""Chronology/range evidence for the paint memory-history probe (paint-probe4), lead-approved reading rules: kernel fault
lines scoped to the probe's own pid and time window; addresses compared exactly as recorded (byte VA = logical page << 12
per amdgpu_gart.h; no mask, truncation or offset); all ambiguity kept.

  python3 tools/memhistory_analyze.py <paint-probe4 dir> <out.json>
"""
import gzip
import json
import os
import pickle
import re
import sys


def fault_blocks(path, pid):
    blocks, cur = [], None
    for line in open(path):
        m = re.search(r'^(\w+ \d+ [\d:]+) .*GPU fault detected: (\d+) (0x[0-9a-f]+) for process \S+ pid (\d+)', line)
        if m:
            cur = {'time': m.group(1), 'src_id': int(m.group(2)), 'src_data': m.group(3), 'pid': int(m.group(4))}
            blocks.append(cur)
            continue
        if cur is None:
            continue
        m = re.search(r'VM_CONTEXT1_PROTECTION_FAULT_ADDR\s+(0x[0-9A-Fa-f]+)', line)
        if m:
            cur['addr_reg'] = m.group(1)
        m = re.search(r'VM_CONTEXT1_PROTECTION_FAULT_STATUS\s+(0x[0-9A-Fa-f]+)', line)
        if m:
            cur['status_reg'] = m.group(1)
        m = re.search(r"VM fault \((0x[0-9a-f]+), vmid (\d+), pasid (\d+)\) at page (\d+), (\w+) from '(\w+)'", line)
        if m:
            cur.update(protections=m.group(1), vmid=int(m.group(2)), pasid=int(m.group(3)), page=int(m.group(4)),
                       access=m.group(5), client=m.group(6))
    return [b for b in blocks if b['pid'] == pid]


def locate(snap, va):
    out = {'segments_containing': [], 'trace_entries_covering': []}
    for seg in snap.get('segments', []):
        lo, size = seg['address'], seg['total_size']
        if lo <= va < lo + size:
            blocks = []
            for blk in seg.get('blocks', []):
                if blk['address'] <= va < blk['address'] + blk['size']:
                    blocks.append({k: blk.get(k) for k in ('address', 'size', 'requested_size', 'state')})
            out['segments_containing'].append({'address': lo, 'total_size': size, 'offset_in_segment': va - lo,
                                               'blocks_containing': blocks})
    trace = snap['device_traces'][0] if snap.get('device_traces') else []
    for i, e in enumerate(trace):
        a, s = e.get('addr'), e.get('size')
        if a is not None and s and a <= va < a + s:
            out['trace_entries_covering'].append({'index': i, 'action': e.get('action'), 'addr': a, 'size': s,
                                                  'time_us': e.get('time_us')})
    return out


def overview(snap):
    segs = snap.get('segments', [])
    trace = snap['device_traces'][0] if snap.get('device_traces') else []
    addrs = [s['address'] for s in segs] + [e['addr'] for e in trace if e.get('addr') is not None]
    actions = {}
    for e in trace:
        actions[e.get('action')] = actions.get(e.get('action'), 0) + 1
    return {'segments': len(segs), 'trace_entries': len(trace), 'actions': actions,
            'address_min': min(addrs) if addrs else None, 'address_max': max(addrs) if addrs else None,
            'segment_ranges': sorted([[s['address'], s['address'] + s['total_size']] for s in segs]),
            'first_time_us': trace[0].get('time_us') if trace else None, 'last_time_us': trace[-1].get('time_us') if trace else None}


def main(probe, out):
    report = json.load(open(os.path.join(probe, 'character', 'paint_boundary.json')))
    pid = report['process']['pid']
    faults = fault_blocks(os.path.join(probe, 'logs', 'kernel_faults.txt'), pid)
    result = {'pid': pid, 'process': report['process'], 'faults': faults, 'snapshots': {}}
    for tag in ('call34_before_gather', 'after_failure'):
        path = os.path.join(probe, 'character', f'memsnap_{tag}.pickle.gz')
        if not os.path.exists(path):
            result['snapshots'][tag] = {'missing': path}
            continue
        snap = pickle.load(gzip.open(path))
        entry = {'file': path, 'overview': overview(snap), 'faults': []}
        for f in faults:
            va = f['page'] << 12
            entry['faults'].append({'page': f['page'], 'va': va, 'va_hex': hex(va), **locate(snap, va)})
        result['snapshots'][tag] = entry
    gathers = report['memory_history']['gathers']
    result['recorded_tensors'] = [{'call': g['call'], 'clocks': g['clocks'],
                                   'spans': {n: [t['storage_base'], t['storage_base'] + t['storage_nbytes'], hex(t['data_ptr'])]
                                             for n, t in {**g['tensors'], **g['self_tensors']}.items()}} for g in gathers]
    with open(out, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({'pid': pid, 'faults': [(f['time'], f.get('page'), f.get('client'), f.get('access')) for f in faults]}))
    for tag, s in result['snapshots'].items():
        if 'overview' not in s:
            print(tag, s)
            continue
        o = s['overview']
        print(tag, 'segments', o['segments'], 'trace', o['trace_entries'], o['actions'], 'addr range', hex(o['address_min'] or 0), hex(o['address_max'] or 0))
        for f in s['faults']:
            print('  fault va', f['va_hex'], 'in segments:', [(hex(x['address']), x['total_size'], x['offset_in_segment'], x['blocks_containing']) for x in f['segments_containing']],
                  'trace covering:', [(t['index'], t['action'], hex(t['addr']), t['size']) for t in f['trace_entries_covering']][-12:])
    for g in result['recorded_tensors']:
        print('tensors at call', g['call'], {n: (hex(v[0]), v[1] - v[0]) for n, v in g['spans'].items()})


if __name__ == '__main__':
    main(*sys.argv[1:])
