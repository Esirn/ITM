"""从交底书 Markdown 生成给代理人的 Word。依赖 python-docx 和 Pandoc 3。

在仓库根目录运行 python scripts/export_patent_disclosure.py。
字号、页边距、缩进、章节顺序取自参考交底书，不携带样稿的元数据。
"""
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Twips
from lxml import etree as ET

ROOT = Path(__file__).resolve().parents[1] / "paper/专利"
SOURCE = ROOT / "ITeM-专利交底书.md"
TABLES = [
    ("同一组生成器权重下不同佩戴集合的对照", [26, 21, 21, 15, 17]),
    ("头部安装点反馈的强度与平滑项对照", [40, 24, 19, 17]),
    ("双前臂采样中不同修正自由度的对照", [21, 12, 12, 14, 15, 15, 11]),
    ("生成时注入与末端修正的交叉对照", [25, 22, 23, 13, 17]),
    ("位置目标传递到旋转骨架的效果", [32, 21, 27, 20]),
    ("半强度末端反馈后不同旋转输出方式的对照", [24, 17, 15, 16, 13, 15]),
    ("安装点偏移与触发容差的对照", [21, 14, 14, 12, 12, 14, 13]),
    ("末端反馈输入采样率的影响", [19, 18, 15, 16, 16, 16]),
    ("WT901WiFi 设备的独立静置记录", [18, 14, 18, 15, 17, 18]),
]
FORMULA = re.compile(r"\$\$(.*?)\$\$|\$([^$]+)\$", re.S)


def equations(src):
    """同一次 Pandoc 调用将所有数学片段转为原生 Office Math。"""
    entries = [m[0] for m in FORMULA.finditer(src)]
    exe = shutil.which("pandoc")
    if not exe:
        import pypandoc
        exe = pypandoc.get_pandoc_path()
    with TemporaryDirectory() as folder:
        f = Path(folder) / "equations.docx"
        subprocess.run([exe, "-f", "markdown", "-t", "docx", "--fail-if-warnings", "-o", f],
                       input="\n\n".join(entries), text=True, check=True)
        with ZipFile(f) as z:
            formulas = ET.fromstring(z.read("word/document.xml")).findall(".//" + qn("m:oMath"))
    if len(entries) != len(formulas):
        raise ValueError("请核对未转换的数学公式")
    return iter(zip(entries, formulas))


def el(tag, **attrs):
    node = OxmlElement("w:" + tag)
    for k, v in attrs.items():
        node.set(qn("w:" + k), str(v))
    return node


def text(p, value, size, bold=False):
    run = p.add_run(value)
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def fill(p, line, size, math, bold=False):
    for j, span in enumerate(line.split("**")):
        start = 0
        for m in FORMULA.finditer(span):
            text(p, span[start:m.start()], size, bold or j % 2 == 1)
            raw, eq = next(math)
            assert raw == m[0]
            p._p.append(eq)
            start = m.end()
        if start < len(span):
            text(p, span[start:], size, bold or j % 2 == 1)


def format_par(p, align=Align.JUSTIFY, leading=20, indent=24, before=0, after=0,
               follow=False, together=False):
    p.alignment = align
    f = p.paragraph_format
    f.space_before = Pt(before)
    f.space_after = Pt(after)
    f.line_spacing = Pt(leading) if leading else 1.0
    f.first_line_indent = Pt(indent)
    f.keep_with_next = follow
    f.keep_together = together
    f.widow_control = True
    p._p.get_or_add_pPr().insert(0, el("snapToGrid", val=0))


def table(document, part, n, math):
    title, widths = TABLES[n-1]
    caption = document.add_paragraph()
    format_par(caption, Align.CENTER, 17, 0, 5, 3, True)
    text(caption, f"表 {n}  {title}", 10.5)
    rows = [[s.strip() for s in row.strip('|').split('|')] for row in part.splitlines()
            if row.startswith('|') and '---' not in row]
    assert all(len(row) == len(widths) for row in rows)
    tab = document.add_table(rows=0, cols=len(widths))
    tab.autofit = False
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    edges = el("tblBorders")
    for pos in ("top", "bottom", "left", "right", "insideH", "insideV"):
        edges.append(el(pos, val="single" if pos in ("top", "bottom") else "nil", sz=9, color="000000"))
    tab._tbl.tblPr.append(edges)
    margins = el("tblCellMar")
    for k in ("left", "right", "top", "bottom"):
        margins.append(el(k, w=38 if k in ("left", "right") else 40, type="dxa"))
    tab._tbl.tblPr.append(margins)
    for col, w in zip(tab.columns, widths):
        col.width = Twips(round(w * 82.5))
    for i, values in enumerate(rows):
        row = tab.add_row()
        pr = row._tr.get_or_add_trPr()
        pr.append(el("cantSplit"))
        if not i:
            pr.append(el("tblHeader"))
        for j, (cell, w, value) in enumerate(zip(row.cells, widths, values)):
            cell.width = Twips(round(w * 82.5))
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if not i:
                borders = el("tcBorders")
                borders.append(el("bottom", val="single", sz=5, color="000000"))
                cell._tc.get_or_add_tcPr().append(borders)
            cp = cell.paragraphs[0]
            format_par(cp, Align.CENTER, 14 if '$' not in value else None, 0,
                       follow=i < len(rows)-1, together=True)
            value = value.replace("（m/s²）", "\n(m/s²)").replace("（m/s³）", "\n(m/s³)")
            value = value.replace('（°）', '\n(°)').replace('（cm）','\n(cm)').replace('↓','')
            fill(cp, value, 9 if len(widths)>5 else 10, math, not i)


def build():
    src = SOURCE.read_text().split("### 课题组内部复核索引")[0]
    title = re.search(r"\*\*发明名称\*\*　(.+)", src)[1]
    field = re.search(r"\*\*技术领域\*\*　(.+)", src)[1]
    src = src[src.index("## 一、"):].replace("## 一、解决的技术问题\n", "## 一、解决的技术问题\n\n"+field+"\n")
    src = re.sub(r"(?<!!)\[[^\]]+\]\([^)]+\)", "", src)
    math = equations(src)
    doc = Document()
    sec = doc.sections[0]
    for key, value in dict(page_width=11906, page_height=16838, left_margin=1800,
                           right_margin=1800, top_margin=1440, bottom_margin=1440,
                           header_distance=851, footer_distance=992).items():
        setattr(sec, key, Twips(value))
    doc.core_properties.title = title
    doc.core_properties.author = "ITeM"
    doc.core_properties.subject = "专利技术交底书"
    doc.core_properties.comments = ""
    norm = doc.styles["Normal"]
    norm.font.name = "Times New Roman"
    norm.font.size = Pt(12)
    norm._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    p = doc.add_paragraph()
    format_par(p, Align.CENTER, 22, 0, 0, 15, True, True)
    text(p, title.replace("三维人体", "\n三维人体"), 14, True)
    section = ntables = nfig = 0
    for part in re.split(r"\n\n+|\n(?=\d+\. )", src.strip()):
        part = part.strip()
        if not part:
            continue
        if part.startswith('|'):
            ntables += 1
            table(doc, part, ntables, math)
            continue
        p = doc.add_paragraph()
        if part.startswith("## "):
            section += 1
            format_par(p, Align.LEFT, 23, 0, 7, 3, True, True)
            p._p.pPr.append(el("outlineLvl",val=0))
            text(p, part.split("、", 1)[1], 14, True)
        elif part.startswith("### "):
            format_par(p, Align.LEFT, 21, 0, 6, 3, True, True)
            p._p.pPr.append(el("outlineLvl", val=1))
            text(p, part[4:], 12, True)
        elif part.startswith("!["):
            nfig += 1
            path = ROOT / re.search(r"\]\(([^)]+)\)",part)[1]
            assert path.name.startswith(f"图{nfig}-")
            format_par(p, Align.CENTER, None, 0, 6, 1, True, True)
            shape = p.add_run().add_picture(str(path),width=Pt(408))
            shape._inline.docPr.set("descr",part[2:part.index("]")])
        elif part.startswith("**图 "):
            head, detail = part[2:].split("**",1)
            format_par(p, Align.CENTER, 17, 0, 0, 3, bool(detail.strip()), True)
            text(p, head.rstrip("。"), 10.5)
            if detail.strip():
                p = doc.add_paragraph()
                format_par(p, leading=16, indent=21, after=4)
                fill(p,detail.strip(),10.5,math)
        elif part.startswith("$$"):
            format_par(p, Align.CENTER, None, 0, 4, 4, True, True)
            fill(p,part,12,math)
        elif section == 8:
            format_par(p, Align.LEFT, 18, -24, 0, 2, together=True)
            p.paragraph_format.left_indent = Pt(24)
            text(p,part,12)
        else:
            numbered = re.match(r"^(\d+)\. ",part)
            if numbered:
                part = re.sub(r"^(\d+)\. ", r"（\1）", part)
            if re.match(r"^\*\*\d+\. ", part):
                lead, part = part[2:].split("**",1)
                format_par(p,Align.LEFT,20,0,7,2,True,True)
                text(p,lead.rstrip("。"),12,True)
                p = doc.add_paragraph()
                part = part.strip()
            format_par(p,leading=18 if section in (2,3,4) else 20,
                       before=4 if part.startswith("**") else 0)
            fill(p,part,12,math)
    assert (section,nfig,ntables) == (8,8,len(TABLES)) and next(math,None) is None
    doc.save(SOURCE.with_suffix(".docx"))


if __name__ == "__main__":
    build()
