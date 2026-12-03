"""Compose a French research manuscript from existing measurements; never train."""
from pathlib import Path
import hashlib
import html
import json
import os
import re

from PIL import Image as PILImage
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
REPORT = ROOT / 'report'
RUN = ROOT / 'runs/unet_gpu_warmstart100'
REPORT.mkdir(exist_ok=True)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


results = read(OUT / 'results.json')
selected = read(OUT / 'selection.json')
manifest = read(OUT / 'split_manifest.json')
gpu = read(RUN / 'result.json')
audit = read(ROOT / 'audit/overfitting_audit.json')
strata = read(OUT / 'error_strata.json')
paired = read(OUT / 'paired_differences.json')
assert gpu['status'] == 'COMPLETED'
assert gpu['additional_epochs_completed'] == 100
assert hashlib.sha256((RUN / 'best_weights.pt').read_bytes()).hexdigest() == gpu['best_weights_sha256']
unet = next(r for r in results if r['algorithm'] == 'U-Net')
unetpp = next(r for r in results if r['algorithm'] == 'U-Net++')
pair = next(r for r in paired if r['comparator'] == 'U-Net++')

styles = getSampleStyleSheet()
styles.add(ParagraphStyle('Article', fontName='Times-Roman', fontSize=10.3,
                         leading=13.1, alignment=TA_JUSTIFY, spaceAfter=7))
styles.add(ParagraphStyle('ArticleTitle', fontName='Times-Bold', fontSize=19,
                         leading=22, alignment=TA_CENTER, spaceAfter=11))
styles.add(ParagraphStyle('Sub', fontName='Times-Italic', fontSize=10,
                         leading=13, alignment=TA_CENTER, spaceAfter=8))
styles.add(ParagraphStyle('Section', fontName='Times-Bold', fontSize=12.2,
                         leading=15, spaceBefore=8, spaceAfter=7, keepWithNext=True))
styles.add(ParagraphStyle('Subsection', fontName='Times-Bold', fontSize=10.7,
                         leading=13, spaceBefore=5, spaceAfter=5, keepWithNext=True))
styles.add(ParagraphStyle('Caption', fontName='Times-Roman', fontSize=9,
                         leading=11.2, spaceAfter=8))
styles.add(ParagraphStyle('CaptionTop', parent=styles['Caption'], keepWithNext=1))  # table captions stay with their table
styles.add(ParagraphStyle('Cell',fontName='Times-Roman', fontSize=9.1, leading=11.2))
styles.add(ParagraphStyle('Equation', fontName='Times-Italic', fontSize=10.1,
                         leading=13, alignment=TA_CENTER, spaceAfter=7))
story, source = [], []


def text(value, style='Article'):
    value = value.replace('W&B', 'W&amp;B')
    story.append(Paragraph(value, styles[style]))
    plain = re.sub('<[^>]+>', '', value).replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
    prefix = '## ' if style == 'Section' else '### ' if style == 'Subsection' else ''
    source.append(prefix + plain + '\n')


def table(caption, data, widths):
    text(caption, 'CaptionTop')
    cells =[[Paragraph(html.escape(str(c)), styles['Cell']) for c in row] for row in data]
    obj = Table(cells, colWidths=widths, repeatRows=1, hAlign='CENTER')
    obj.setStyle(TableStyle([
        ('LINEABOVE', (0, 0), (-1, 0), .8, colors.black),
        ('LINEBELOW', (0, 0), (-1, 0), .5, colors.black),
        ('LINEBELOW', (0, -1), (-1, -1), .8, colors.black),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eeeeee')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.extend([obj, Spacer(1, 8)])
    for index, row in enumerate(data):
        source.append('| ' + ' | '.join(str(c) for c in row) + ' |')
        if index == 0:
            source.append('| ' + ' | '.join('---' for _ in row) + ' |')
    source.append('')


def figure(path, caption, max_height=210, width=490):
    with PILImage.open(path) as im:
        iw, ih = im.size
    scale = min(width / iw, max_height / ih)
    story.extend([Image(str(path), width=iw * scale, height=ih * scale), Spacer(1, 4)])
    text(caption, 'Caption')
    relative = Path(os.path.relpath(path, REPORT)).as_posix()
    source.append(f'![{caption}]({relative})\n')


def newpage():
    story.append(PageBreak())
    source.append('\n<!-- saut de page -->\n')


