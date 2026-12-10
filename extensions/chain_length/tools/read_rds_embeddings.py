"""Minimal streaming reader for an R .rds file (XDR, version 3), stdlib + numpy.

Extracts text-level embeddings saved by text::textEmbed() into a .npy matrix,
skipping the (large) token-level part. Usage:
  python3 read_rds_embeddings.py participant_embeddings.rds out_prefix
"""
import gzip, struct, sys
import numpy as np

class R:
    def __init__(self, f, keep):
        self.f = f; self.refs = []; self.keep = keep; self.path = []
    def i(self):
        return struct.unpack('>i', self.f.read(4))[0]
    def length(self):
        n = self.i()
        if n == -1:
            a, b = self.i(), self.i(); n = (a << 32) + b
        return n
    def item(self):
        flags = self.i(); t = flags & 0xFF
        has_attr = flags & (1 << 9); has_tag = flags & (1 << 10)
        if t == 254: return None
        if t in (253, 242, 241, 251, 252, 247): return None
        if t == 255:
            k = flags >> 8
            if k == 0: k = self.i()
            return self.refs[k - 1]
        if t == 1:
            s = self.item(); self.refs.append(('sym', s)); return ('sym', s)
        if t == 4:
            ph = {'env': True}; self.refs.append(ph)
            self.i(); self.item(); self.item(); self.item(); self.item(); return ph
        if t in (2, 3, 5, 6, 17):
            out = []
            while True:
                attr = self.item() if has_attr else None
                tag = self.item() if has_tag else None
                car = self.item(); out.append((tag[1] if isinstance(tag, tuple) else tag, car))
                flags = self.i(); t2 = flags & 0xFF
                has_attr = flags & (1 << 9); has_tag = flags & (1 << 10)
                if t2 == 254: return ('pairlist', out)
                if t2 not in (2, 3, 5, 6, 17):
                    raise ValueError(f'unexpected cdr type {t2}')
        if t == 9:
            n = self.i()
            return None if n == -1 else self.f.read(n).decode('utf-8', 'replace')
        if t in (10, 13):
            n = self.length(); data = self.f.read(4 * n); v = ('int', n)
            if self.keep(self.path): v = np.frombuffer(data, '>i4').astype(np.int64)
        elif t == 14:
            n = self.length(); data = self.f.read(8 * n); v = ('real', n)
            if self.keep(self.path): v = np.frombuffer(data, '>f8').astype(np.float64)
        elif t == 15:
            n = self.length(); self.f.read(16 * n); v = ('cplx', n)
        elif t == 16:
            n = self.length(); v = [self.item() for _ in range(n)]
            if not self.keep(self.path): v = ('str', n, v[:3])
        elif t in (19, 20):
            n = self.length(); v = []
            for k in range(n):
                self.path.append(k); v.append(self.item()); self.path.pop()
        elif t == 238:
            info = self.item(); state = self.item(); attr = self.item(); return ('altrep', state)
        elif t == 25:
            v = ('s4',)
        else:
            raise ValueError(f'unsupported SEXP type {t}')
        if has_attr:
            a = self.item()
            return ('obj', v, dict(a[1]) if isinstance(a, tuple) and a[0] == 'pairlist' else a)
        return v

if __name__ == '__main__':
    src, prefix = sys.argv[1], sys.argv[2]
    f = gzip.open(src, 'rb')
    assert f.read(2) == b'X\n'
    r = R(f, keep=lambda p: len(p) > 0 and p[0] != 0)   # skip top element 0 (tokens)
    r.i(); r.i(); r.i(); n = r.i(); f.read(n)               # header + native encoding
    top = r.item()
    names = top[2].get('names') if top[0] == 'obj' else None
    print('top-level names:', names)
    for k, el in enumerate(top[1]):
        print(k, type(el), (el[0] if isinstance(el, tuple) else len(el)))
    texts = top[1][names.index('texts')] if names and 'texts' in names else top[1][1]
    if isinstance(texts, tuple) and texts[0] == 'obj': texts = texts[1]
    tib = texts[0]
    cols, attrs = tib[1], tib[2]
    print('texts tibble columns:', len(cols), 'first names:', attrs.get('names')[:3])
    mats = [c for c in cols if isinstance(c, np.ndarray) and c.dtype == np.float64]
    M = np.column_stack(mats)
    print('embedding matrix', M.shape)
    np.save(prefix + '_text_embeddings.npy', M.astype(np.float32))
