"""Cross-check generated DVB-S2 tables against independent parity-check
matrices in alist format (e.g. AFF3CT's conf/dec/LDPC/DVB-S2/*.alist).
Usage: python3 -I tools/check_dvb_vs_alist.py <src/dvb_tables.c> <alist>..."""
import re, sys

def load_codes(path):
    s = open(path).read()
    codes = re.findall(r'\{(\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+), \{', s)
    rowoff = [int(x) for x in re.findall(r'\d+', s.split('dvb_row_off[')[1].split('};')[0])[1:]]
    addr = [int(x) for x in re.findall(r'\d+', s.split('dvb_addr[')[1].split('};')[0])[1:]]
    return [tuple(map(int, c)) for c in codes], rowoff, addr

def h_columns(code, rowoff, addr):
    std, frame, num, den, N, K, q, r0 = code[:8]
    M = N - K
    cols = []
    for i in range(K):
        g, m = divmod(i, 360)
        cols.append(sorted((a + m * q) % M for a in addr[rowoff[r0 + g]:rowoff[r0 + g + 1]]))
    for c in range(M):
        cols.append(sorted([c, c + 1]) if c + 1 < M else [c])
    return cols

def load_alist(path):
    """alist; column lists either padded with zeros to the maximum degree or
    not (decided from the file length)."""
    t = [int(x) for x in open(path).read().split()]
    n, m, cmax, rmax = t[0], t[1], t[2], t[3]
    p = 4
    cdeg = t[p:p + n]; p += n
    rdeg = t[p:p + m]; p += m
    padded = len(t) >= p + n * cmax + m * rmax
    cols = []
    for j in range(n):
        cols.append(sorted(x - 1 for x in t[p:p + cdeg[j]] if x > 0))
        p += cmax if padded else cdeg[j]
    return n, m, cols

if __name__ == '__main__':
    codes, rowoff, addr = load_codes(sys.argv[1])
    fails = 0
    for path in sys.argv[2:]:
        n, m, acols = load_alist(path)
        cand = [c for c in codes if c[0] == 1 and c[4] == n and c[4] - c[5] == m]
        assert len(cand) == 1, path
        ours = h_columns(cand[0], rowoff, addr)
        same = ours == acols
        if not same:
            # allow a different but consistent parity column order
            same = sorted(map(tuple, ours)) == sorted(map(tuple, acols))
        print('%-28s rate %d/%d: %s' % (path.split('/')[-1], cand[0][2], cand[0][3],
                                        'identical H' if ours == acols else 'same columns, reordered' if same else 'DIFFERENT'))
        fails += not same
    sys.exit(fails != 0)
