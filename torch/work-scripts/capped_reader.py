"""Read a FIFO to EOF, keep the first <cap> bytes in <out>, keep draining the rest (so the writer never blocks or gets
SIGPIPE), and write <out>.summary.json with the byte/line counts and whether the copy was truncated.

  python3 capped_reader.py <fifo> <out> <cap bytes>
"""
import json
import sys
import time


def main(fifo, out, cap):
    cap = int(cap)
    total = kept = lines = 0
    started = time.time()
    with open(fifo, 'rb') as src, open(out, 'wb') as dst:
        opened = time.time()
        for chunk in iter(lambda: src.read(1 << 20), b''):
            total += len(chunk)
            lines += chunk.count(b'\n')
            if kept < cap:
                part = chunk[:cap - kept]
                dst.write(part)
                kept += len(part)
    with open(out + '.summary.json', 'w') as f:
        json.dump({'fifo': fifo, 'out': out, 'cap_bytes': cap, 'total_bytes': total, 'kept_bytes': kept,
                   'total_lines': lines, 'truncated': total > kept, 'waited_for_writer_s': round(opened - started, 3),
                   'seconds': round(time.time() - started, 3)}, f, indent=2)


if __name__ == '__main__':
    main(*sys.argv[1:])
