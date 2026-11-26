"""Map halted-wave PCs from an umr dump (-O halt_waves,bits -wa) to offsets in the HIP code object.

Each wave dump carries PC and the current instruction dwords (INST_DW0/1). Every occurrence of those 8 bytes in the
code object's .text gives a candidate load base (PC - vaddr); the base most waves agree on is the real one. Prints
the base, then per PC the enclosing kernel symbol and offset, and an llvm-objdump window around each PC.
Usage: python3 map_pcs.py <waves.txt> <code_object.co> [objdump]
"""
import collections
import re
import struct
import subprocess
import sys

waves, co = sys.argv[1], sys.argv[2]
objdump = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else '/opt/rocm/llvm/bin/llvm-objdump'
txt = open(waves).read()
pairs = []
for blk in re.split(r'\n(?=se\d+\.sh\d+\.cu\d+\.simd\d+\.wave\d+\n)', txt):
    lo = re.search(r'ixSQ_WAVE_PC_LO: ([0-9a-f]+)', blk)
    hi = re.search(r'ixSQ_WAVE_PC_HI: ([0-9a-f]+)', blk)
    d0 = re.search(r'ixSQ_WAVE_INST_DW0: ([0-9a-f]+)', blk)
    d1 = re.search(r'ixSQ_WAVE_INST_DW1: ([0-9a-f]+)', blk)
    if lo and hi and d0 and d1:
        pairs.append(((int(hi.group(1), 16) << 32) | int(lo.group(1), 16), int(d0.group(1), 16), int(d1.group(1), 16)))
data = open(co, 'rb').read()
# ELF64: find .text section
shoff, = struct.unpack_from('<Q', data, 0x28)
shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x3A)
secs = [struct.unpack_from('<IIQQQQIIQQ', data, shoff + i * shentsize) for i in range(shnum)]
strtab = secs[shstrndx]
name = lambda off: data[strtab[4] + off:data.index(b'\0', strtab[4] + off)].decode()
text = next(s for s in secs if name(s[0]) == '.text')
t_addr, t_off, t_size = text[3], text[4], text[5]
tb = data[t_off:t_off + t_size]
votes = collections.Counter()
for pc, d0, d1 in pairs:
    pat = struct.pack('<II', d0, d1)
    for m in re.finditer(re.escape(pat), tb):
        if m.start() % 4 == 0:
            votes[pc - (t_addr + m.start())] += 1
    pat4 = struct.pack('<I', d0)  # 4-byte instructions: DW1 is the next instruction, may not match; vote weaker
base, n = votes.most_common(1)[0]
print(f'load base 0x{base:x} ({n}/{len(pairs)} waves agree); runner-up {votes.most_common(2)[1:] }')
# symbols
syms = []
for s in secs:
    if s[1] == 2:  # SYMTAB
        st = secs[s[6]]
        for i in range(s[5] // 24):
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from('<IBBHQQ', data, s[4] + i * 24)
            if st_size and (st_info & 0xf) == 2:
                nm = data[st[4] + st_name:data.index(b'\0', st[4] + st_name)].decode()
                syms.append((st_value, st_size, nm))
pcs = collections.Counter(pc for pc, _, _ in pairs)
for pc, c in pcs.most_common():
    va = pc - base
    sym = next(((v, sz, nm) for v, sz, nm in syms if v <= va < v + sz), None)
    print(f'pc 0x{pc:x} x{c}: vaddr 0x{va:x} ' + (f'{sym[2]}+0x{va - sym[0]:x}' if sym else '(no symbol)'))
if '--dis' in sys.argv:
    for pc, c in pcs.most_common(3):
        va = pc - base
        out = subprocess.run([objdump, '-d', '--no-show-raw-insn', f'--start-address=0x{va - 0x60:x}',
                              f'--stop-address=0x{va + 0x20:x}', co], capture_output=True, text=True).stdout
        print(f'--- around 0x{va:x}\n' + '\n'.join(l for l in out.splitlines() if l.strip().startswith(('0', '1'))
                                                   or ':' in l[:20])[-2000:])
