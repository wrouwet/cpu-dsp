"""Dump tables from a 3GPP .docx spec: index of tables with preceding caption,
or one table as rows of cell text."""
import sys, zipfile, re, json
import xml.etree.ElementTree as ET

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'

def text(el):
    return ''.join(t.text or '' for t in el.iter(W + 't')).strip()

def load(path):
    with zipfile.ZipFile(path) as z:
        body = ET.fromstring(z.read('word/document.xml')).find(W + 'body')
    out, caption = [], ''
    for el in body:
        if el.tag == W + 'p':
            t = text(el)
            if t.startswith('Table'):
                caption = t
        elif el.tag == W + 'tbl':
            rows = []
            for tr in el.iter(W + 'tr'):
                rows.append([text(tc) for tc in tr.findall(W + 'tc')])
            out.append((caption, rows))
            caption = ''
    return out

if __name__ == '__main__':
    tabs = load(sys.argv[1])
    if len(sys.argv) == 2:
        for i, (c, r) in enumerate(tabs):
            print(i, len(r), c[:90])
    else:
        json.dump(tabs[int(sys.argv[2])][1], sys.stdout)
