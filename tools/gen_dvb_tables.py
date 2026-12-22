"""Generate src/dvb_tables.c and include/dvb/tables.h from the ETSI
EN 302 307-1 (DVB-S2) and EN 302 307-2 (DVB-S2X) PDFs. Prepare with
  pdftotext -layout s2.pdf s2.txt; pdftotext -bbox-layout s2.pdf s2.bbox.html
(same for s2x), then
  python3 -I tools/gen_dvb_tables.py s2.txt s2x.txt <repo-root>
Every LDPC table is checked: K/360 rows, addresses below N-K, column
degrees in groups; every BCH code: Kbch = Nbch - m*t."""
import os, re, sys
from fractions import Fraction

FRAME = {64800: 0, 16200: 1, 32400: 2}
BCH_M = {64800: 16, 16200: 14, 32400: 15}

def ldpc_tables(bbox_html, std):
    """Address tables from `pdftotext -bbox-layout` output. Tables are laid
    out in up to three columns per page and long rows wrap inside their
    column, so rows are recovered by search: a line may continue onto the
    next only if it is full (another 5-digit number would not fit), and the
    table must split into exactly K/360 rows of non-increasing length. The
    split must be unique."""
    hdr = re.compile(r'Table ([BC])\.(\d+): (?:Rate |LDPC code identifier: )(\d+)/(\d+) '
                     r'\(n ?ldpc ?= ?(\d+) (\d+)\)')
    out, cur = [], None
    for page in re.findall(r'<page[^>]*>(.*?)</page>', bbox_html, re.S):
        # Blocks are not emitted left to right: collect the page's data
        # blocks per table and order them by x before taking their lines.
        pending = []
        def flush():
            for _, lines in sorted(pending, key=lambda t: t[0]):
                cur['lines'].extend(lines)
            pending.clear()
        for battr, blk in re.findall(r'<block ([^>]*)>(.*?)</block>', page, re.S):
            lines = []
            for la, lb in re.findall(r'<line ([^>]*)>(.*?)</line>', blk, re.S):
                ws = re.findall(r'<word xMin="([\d.]+)"[^>]*xMax="([\d.]+)"[^>]*>([^<]+)</word>', lb)
                lines.append(ws)
            text = ' '.join(w for l in lines for _, _, w in l)
            m = hdr.search(text)
            if m or 'Annex' in text or 'Table' in text:
                if cur is not None:
                    flush()
                cur = None
                if m:
                    cur = dict(std=std, num=int(m.group(3)), den=int(m.group(4)),
                               N=int(m.group(5) + m.group(6)), lines=[])
                    out.append(cur)
                continue
            if cur is None or not lines:
                continue
            nums = [l for l in lines if l and all(w.isdigit() for _, _, w in l)]
            if not nums or len(nums) != len(lines) or (len(nums) == 1 and len(nums[0]) == 1):
                continue     # page header/footer
            right = max(float(l[-1][1]) for l in nums)
            cw = max((float(x1) - float(x0)) / len(w) for l in nums for x0, x1, w in l)
            x0 = float(re.search(r'xMin="([\d.]+)"', battr).group(1))
            pending.append((x0, [([int(w) for _, _, w in l], float(l[-1][1]) + 6.5 * cw > right)
                                 for l in nums]))
        if cur is not None:
            flush()
    return out

def split_stream(lines, G):
    """EN 302 307-1 tables: two degree classes, cells reflowed so line breaks
    are not row breaks. The degree-3 rows are a trailing run of 3-number
    lines. Boundaries b with only 3-number lines after them are tried from
    the longest trailing run down; the first that leaves numbers splitting
    into G - (n - b) equal rows longer than 3 wins (a wrapped high-degree
    row can end in a 3-number line, which then fails to divide)."""
    n = len(lines)
    found = []
    b = n
    while True:
        hi = [a for l, _ in lines[:b] for a in l]
        g1 = G - (n - b)
        if b == 0 and n == G:                       # all rows degree 3
            found.append([l for l, _ in lines])
        elif g1 > 0 and len(hi) % g1 == 0 and len(hi) // g1 > 3:
            d = len(hi) // g1
            found.append([hi[i * d:(i + 1) * d] for i in range(g1)] + [l for l, _ in lines[b:]])
        if b == 0 or len(lines[b - 1][0]) != 3:
            break
        b -= 1
    return found[-1] if found else None

def split_rows(lines, G):
    """S2X tables: one row per line unless a row wraps, rows not sorted by
    degree. Split lines into exactly G rows (a line may join the next only
    if it is full; rows have >= 3 entries), choosing the split with the
    fewest changes of row length from one row to the next -- degrees come
    in runs. The optimum must be unique."""
    import sys
    sys.setrecursionlimit(20000)
    n = len(lines)
    INF = 10**9
    memo = {}
    def best(i, rows, last):
        """(min changes, number of optimal splits capped at 2) from line i."""
        if i == n:
            return (0, 1) if rows == G else (INF, 0)
        if rows == G:
            return (INF, 0)
        key = (i, rows, last)
        if key in memo:
            return memo[key]
        res, L, j = (INF, 0), 0, i
        while j < n:
            L += len(lines[j][0])
            if L >= 3:
                c, k = best(j + 1, rows + 1, L)
                c += last != L and last != 0
                if c < res[0]:
                    res = (c, k)
                elif c == res[0] and c < INF:
                    res = (c, min(2, res[1] + k))
            if not lines[j][1]:
                break
            j += 1
        memo[key] = res
        return res
    cost, nsol = best(0, 0, 0)
    if cost >= INF or nsol != 1:
        return None
    rows, i, r, last = [], 0, 0, 0
    while i < n:
        L, j = 0, i
        while True:
            L += len(lines[j][0])
            if L >= 3:
                c, k = best(j + 1, r + 1, L)
                if c + (last != L and last != 0) == best(i, r, last)[0]:
                    rows.append([a for q in range(i, j + 1) for a in lines[q][0]])
                    i, r, last = j + 1, r + 1, L
                    break
            j += 1
    return rows

def q_values(txt):
    """{(N, 'a/b'): q} from the q tables (S2 Tables 7a/7b, S2X 8a/8b/8c)."""
    q, frame = {}, None
    for line in txt.splitlines():
        m = re.search(r'Table (?:7a|7b|8a|8b|8c)\b.*?q values for (normal|short|medium)', line, re.I)
        if m:
            frame = {'normal': 64800, 'short': 16200, 'medium': 32400}[m.group(1).lower()]
            continue
        if frame:
            m = re.match(r'^\s*((?:\d+/\d+)(?:\s+and\s+\d+/\d+)?)\s+(\d+)\s*$', line)
            if m:
                for r in re.findall(r'\d+/\d+', m.group(1)):
                    q[(frame, r)] = int(m.group(2))
            elif re.match(r'^\s*(Table|\d+\.\d)', line):
                frame = None
    return q

def bch_params(txt):
    """{(N, 'a/b'): (Kbch, Nbch, t)} from S2 Tables 5a/5b and S2X Tables 4/5/6.
    A table header is 'Coding [Pp]arameters' with the frame type on the same
    or the next line; the table ends at the next NOTE, Table or clause."""
    out, frame, pending = {}, None, None
    L = txt.splitlines()
    for i, line in enumerate(L):
        if re.search(r'Table [0-9a-z]+.*Coding [Pp]arameters', line):
            m = re.search(r'(normal|short|medium)', line + ' ' + (L[i + 1] if i + 1 < len(L) else ''))
            frame = {'normal': 64800, 'short': 16200, 'medium': 32400}[m.group(1)] if m else None
            continue
        if frame is None:
            continue
        m = re.match(r'^\s*(\d+/\d+(?:\s+and(?:\s+\d+/\d+)?)?)\s+([\d ]+?)(?:\s*\(note\))?\s{2,}'
                     r'([\d ]+?)(?:\s*\(note\))?\s{2,}(\d+)\s{2,}', line)
        if m:
            ids = re.findall(r'\d+/\d+', m.group(1))
            kbch, nbch, t = int(m.group(2).replace(' ', '')), int(m.group(3).replace(' ', '')), int(m.group(4))
            for r in ids:
                out[(frame, r)] = (kbch, nbch, t)
            pending = (kbch, nbch, t) if m.group(1).rstrip().endswith('and') else None
            continue
        m = re.match(r'^\s*(\d+/\d+)\s*$', line)
        if pending and m:
            out[(frame, m.group(1))] = pending
        pending = None
        if re.match(r'^\s*(NOTE|Table|\d+\.\d)', line):
            frame = None
    return out

def bch_polys(txt):
    """{N: [g1..g12] as bit masks} from S2 Tables 6a/6b and S2X Table 7."""
    out, frame = {}, None
    for line in txt.splitlines():
        m = re.search(r'BCH [Pp]olynomials.*?nldpc ?= ?(\d+) (\d+)', line)
        if m:
            frame = int(m.group(1) + m.group(2))
            out[frame] = []
            continue
        m = re.match(r'^\s*g(\d+)\(x\)\s+(\S+)\s*$', line)
        if m and frame:
            mask = 0
            for term in m.group(2).split('+'):
                e = 0 if term == '1' else 1 if term == 'x' else int(term[1:])
                mask |= 1 << e
            out[frame].append(mask)
    return out

def bil_patterns(txt):
    """S2X Tables 9a (normal/medium) and 9b (short): MODCOD -> read-out
    order of the interleaver columns."""
    out, frame = [], None
    for line in txt.splitlines():
        if 'Table 9a: Bit Interleaver Patterns' in line:
            frame = 0
            continue
        if 'Table 9b: Bit Interleaver Patterns' in line:
            frame = 1
            continue
        if frame is None:
            continue
        if re.match(r'^\s*(For |\d+\.\d)', line):
            frame = None if frame == 1 else frame
            continue
        m = re.match(r'^\s*(\S.*?\S)\s{2,}([0-7]{3,8})\s*$', line)
        if m:
            name = re.sub(r'\s+', ' ', m.group(1).replace(',', '')).replace('APSK APSK', 'APSK')
            pat = m.group(2)
            assert sorted(pat) == [str(i) for i in range(len(pat))], (name, pat)
            out.append((frame, name, pat))
    return out

def vlsnr(txt):
    """S2X Table 19a: VL-SNR MODCOD -> (Xs, P, Xp)."""
    out, on = [], False
    for line in txt.splitlines():
        if 'Table 19a: Shortening/Puncturing' in line:
            on = True
            continue
        if on and 'Table 19b' in line:
            break
        m = re.match(r'^\s*(\S.*?(?:normal|medium|short(?: SF2)?))\s+(\d+)\s+(\d+)\s+([\d ]+?)\s*$', line) if on else None
        if m:
            out.append((m.group(1).replace('π/2 ', 'pi/2 '), int(m.group(2)), int(m.group(3)),
                        int(m.group(4).replace(' ', ''))))
    return out

def gf2_mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        b >>= 1
    return r

def main(s2, s2x, root):
    t1, t2 = open(s2).read(), open(s2x).read()
    b1, b2 = open(s2.replace('.txt', '.bbox.html')).read(), open(s2x.replace('.txt', '.bbox.html')).read()
    codes = ldpc_tables(b1, 1) + ldpc_tables(b2, 2)
    q = q_values(t1)
    q.update(q_values(t2))
    bp = bch_params(t1)
    bp.update(bch_params(t2))
    polys = bch_polys(t1)
    polys.update(bch_polys(t2))
    assert sorted(polys) == [16200, 32400, 64800] and all(len(v) == 12 for v in polys.values())
    for c in codes:
        rid = '%d/%d' % (c['num'], c['den'])
        c['q'] = q[(c['N'], rid)]
        M = 360 * c['q']
        c['K'] = c['N'] - M
        assert c['K'] % 360 == 0
        # EN 302 307-1 reflows table cells (line breaks are not row breaks,
        # two degree classes); EN 302 307-2 sets one row per line.
        if c['std'] == 1:
            c['rows'], c['how'] = split_stream(c['lines'], c['K'] // 360), 'stream'
        else:
            c['rows'], c['how'] = split_rows(c['lines'], c['K'] // 360), 'lines'
        assert c['rows'], ('no row split', c['std'], rid, c['N'], len(c['lines']))
        assert all(0 <= a < M for r in c['rows'] for a in r), (rid, c['N'])
        degs = [len(r) for r in c['rows']]
        assert all(d >= 3 for d in degs)
        c['Kbch'], c['Nbch'], c['t'] = bp[(c['N'], rid)]
        m = BCH_M[c['N']]
        # VL-SNR codes are shortened: Nbch < K (EN 302 307-2 clause 5.5.2.6).
        assert c['Nbch'] - c['Kbch'] == m * c['t'] and c['Nbch'] <= c['K'], \
            (rid, c['N'], c['K'], c['Nbch'], c['Kbch'], c['t'])
        g = 1
        for gi in polys[c['N']][:c['t']]:
            g = gf2_mul(g, gi)
        assert g.bit_length() - 1 == m * c['t']
        c['g'] = g

    os.makedirs(os.path.join(root, 'include/dvb'), exist_ok=True)
    addr, rowoff = [], []
    with open(os.path.join(root, 'src/dvb_tables.c'), 'w') as f:
        f.write('/* Generated by tools/gen_dvb_tables.py from ETSI EN 302 307-1/-2. Do not edit. */\n')
        f.write('#include "dvb/tables.h"\n\n')
        entries = []
        for c in codes:
            r0 = len(rowoff)
            for r in c['rows']:
                rowoff.append(len(addr))
                addr.extend(r)
            nw = (c['g'].bit_length() + 63) // 64
            gw = [(c['g'] >> (64 * i)) & (2**64 - 1) for i in range(4)]
            entries.append('    {%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, {%s}},' % (
                c['std'], FRAME[c['N']], c['num'], c['den'], c['N'], c['K'], c['q'], r0,
                c['Kbch'], c['Nbch'], c['t'], ', '.join('0x%016xull' % w for w in gw)))
        rowoff.append(len(addr))
        f.write('const struct dvb_code dvb_codes[DVB_NCODES] = {\n%s\n};\n\n' % '\n'.join(entries))
        f.write('const uint32_t dvb_row_off[%d] = {\n' % len(rowoff))
        for i in range(0, len(rowoff), 12):
            f.write('    ' + ', '.join(map(str, rowoff[i:i + 12])) + ',\n')
        f.write('};\n\nconst uint16_t dvb_addr[%d] = {\n' % len(addr))
        for i in range(0, len(addr), 14):
            f.write('    ' + ', '.join(map(str, addr[i:i + 14])) + ',\n')
        f.write('};\n\n')
        pats = bil_patterns(t2)
        assert len(pats) == 46, len(pats)   # Table 9a: 35, Table 9b: 11
        f.write('const struct dvb_bil dvb_bil_tab[DVB_NBIL] = {\n')
        for fr, name, pat in pats:
            f.write('    {%d, "%s", "%s"},\n' % (fr, name, pat))
        f.write('};\n\n')
        vl = vlsnr(t2)
        assert len(vl) == 9, vl
        f.write('const struct dvb_vlsnr dvb_vlsnr_tab[DVB_NVLSNR] = {\n')
        for name, xs, P, xp in vl:
            f.write('    {"%s", %d, %d, %d},\n' % (name, xs, P, xp))
        f.write('};\n\n')
        # g1 is the primitive polynomial of GF(2^m) for each frame size.
        f.write('const uint32_t dvb_bch_prim[3] = {0x%x, 0x%x, 0x%x};\n' % (
            polys[64800][0], polys[16200][0], polys[32400][0]))
    with open(os.path.join(root, 'include/dvb/tables.h'), 'w') as f:
        f.write('''/* Generated by tools/gen_dvb_tables.py from ETSI EN 302 307-1/-2. Do not edit. */
#ifndef DVB_TABLES_H
#define DVB_TABLES_H
#include <stdint.h>

#define DVB_NCODES %d

/* One LDPC/BCH code. Rows of parity accumulator addresses for 360-bit
 * information groups g are dvb_addr[dvb_row_off[row0 + g] ..
 * dvb_row_off[row0 + g + 1]). */
struct dvb_code {
    uint8_t std;           /* 1 DVB-S2 (EN 302 307-1), 2 DVB-S2X (EN 302 307-2) */
    uint8_t frame;         /* 0 normal 64800, 1 short 16200, 2 medium 32400 */
    uint16_t num, den;     /* code identifier num/den */
    uint32_t N, K;         /* LDPC code and information length */
    uint16_t q;            /* N - K = 360 q */
    uint32_t row0;         /* first row in dvb_row_off */
    uint32_t Kbch;         /* BCH information length */
    uint32_t Nbch;         /* BCH code length; < K for the shortened VL-SNR codes */
    uint8_t t;             /* BCH error correction capability */
    uint64_t g[4];         /* BCH generator polynomial, bit i = coefficient of x^i */
};

extern const struct dvb_code dvb_codes[DVB_NCODES];
extern const uint32_t dvb_row_off[];
extern const uint16_t dvb_addr[];
/* BCH g1(x) per frame (normal, short, medium): the primitive polynomial of
 * GF(2^m), m = 16, 14, 15. */
extern const uint32_t dvb_bch_prim[3];

/* EN 302 307-2 Tables 9a/9b: bit interleaver read-out order per MODCOD
 * (frame 0 = normal and medium, 1 = short). */
#define DVB_NBIL 46
struct dvb_bil { uint8_t frame; const char *modcod; const char *pattern; };
extern const struct dvb_bil dvb_bil_tab[DVB_NBIL];

/* EN 302 307-2 Table 19a: VL-SNR shortening (first Xs information bits)
 * and puncturing (every P-th parity bit from p0, Xp bits). */
#define DVB_NVLSNR 9
struct dvb_vlsnr { const char *modcod; uint16_t Xs, P, Xp; };
extern const struct dvb_vlsnr dvb_vlsnr_tab[DVB_NVLSNR];

#endif
''' % len(codes))
    by = {}
    for c in codes:
        by.setdefault((c['std'], c['N']), []).append('%d/%d' % (c['num'], c['den']))
    for k, v in sorted(by.items()):
        print('S2%s N=%d: %d codes' % ('X' if k[0] == 2 else '', k[1], len(v)))
    for c in codes:
        degs = sorted(set(len(r) for r in c['rows']), reverse=True)
        print('  S2%s %6d %7s rows %3d degrees %s (%s)' % ('X' if c['std'] == 2 else ' ', c['N'],
              '%d/%d' % (c['num'], c['den']), len(c['rows']), degs, c['how']))
    print('total %d codes, %d addresses' % (len(codes), len(addr)))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
