"""Plain text of a 3GPP .docx with embedded equation images (WMF) replaced
by {their drawn text}. Usage: python3 -I tools/docx_text.py spec.docx > out.txt"""
import re, struct, sys, zipfile

def wmf_text(b):
    off = 18
    if len(b) >= 4 and struct.unpack('<I', b[:4])[0] == 0x9AC6CDD7:
        off = 40
    out = []
    while off + 6 <= len(b):
        size, fn = struct.unpack('<IH', b[off:off + 6])
        if size == 0:
            break
        rec = b[off + 6:off + size * 2]
        if fn == 0x0A32 and len(rec) >= 8:      # META_EXTTEXTOUT
            n, opt = struct.unpack('<hH', rec[4:8])
            p = 8 + (8 if opt & 6 else 0)
            out.append(rec[p:p + n].decode('cp1252', 'replace'))
        elif fn == 0x0521 and len(rec) >= 2:    # META_TEXTOUT
            n = struct.unpack('<h', rec[:2])[0]
            out.append(rec[2:2 + n].decode('cp1252', 'replace'))
        off += size * 2
    return ''.join(out)

def main(path):
    z = zipfile.ZipFile(path)
    rels = z.read('word/_rels/document.xml.rels').decode()
    tgt = dict(re.findall(r'Id="([^"]+)"[^>]*Target="([^"]+)"', rels))
    tgt.update({k: v for v, k in re.findall(r'Target="([^"]+)"[^>]*Id="([^"]+)"', rels)})
    cache = {}
    def eq(rid):
        t = tgt.get(rid, '')
        if not t.endswith('.wmf'):
            return ''
        if t not in cache:
            try:
                cache[t] = wmf_text(z.read('word/' + t))
            except KeyError:
                cache[t] = ''
        return '{' + cache[t] + '}'
    x = z.read('word/document.xml').decode()
    for p in re.findall(r'<w:p[ >].*?</w:p>', x, re.S):
        parts = []
        for m in re.finditer(r'<(?:w|m):t[^>]*>([^<]*)<|<v:imagedata[^>]*r:id="([^"]+)"', p):
            parts.append(m.group(1) if m.group(1) is not None else eq(m.group(2)))
        print(''.join(parts))

if __name__ == '__main__':
    main(sys.argv[1])
