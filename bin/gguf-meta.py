import struct,sys
f=open(sys.argv[1],"rb")
def rd(fmt): s=struct.calcsize(fmt); return struct.unpack("<"+fmt,f.read(s))
f.read(4); ver,=rd("I"); nt,=rd("Q"); nkv,=rd("Q")
def rstr(): n,=rd("Q"); return f.read(n).decode(errors="replace")
T={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
def rval(t):
    if t==8: return rstr()
    if t==9:
        et,=rd("I"); n,=rd("Q"); return [rval(et) for _ in range(n)]
    return rd(T[t])[0]
for _ in range(nkv):
    k=rstr(); t,=rd("I"); v=rval(t)
    if k.startswith("tokenizer") : continue
    print(k, v if not isinstance(v,list) else (v[:40], len(v)))
