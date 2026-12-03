"""Build an attributed workshop PDF from the same review.json as the HTML reader.

Usage: python scripts/build_workshop_pdf.py ntire2024
Requires reportlab and DejaVu TrueType fonts (or --font-dir).
"""
from pathlib import Path
import argparse
import html
import json
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
    TableStyle, KeepTogether,
)

ROOT = Path(__file__).resolve().parents[1]


def build(slug, font_dir):
    base = ROOT / 'content/workshops' / slug
    data = json.loads((base / 'review.json').read_text())
    for name, file in [('Review', 'DejaVuSans.ttf'),
                       ('Review-Bold', 'DejaVuSans-Bold.ttf'),
                       ('Review-Italic', 'DejaVuSans-Oblique.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(font_dir / file)))
    pdfmetrics.registerFontFamily('Review', normal='Review', bold='Review-Bold',
                                  italic='Review-Italic', boldItalic='Review-Bold')
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle('BodyVI', fontName='Review', fontSize=9,
                             leading=13.4, spaceAfter=7, alignment=TA_LEFT))
    styles.add(ParagraphStyle('H1VI', parent=styles['BodyVI'], fontName='Review-Bold',
                             fontSize=21, leading=27, spaceAfter=12, keepWithNext=True))
    styles.add(ParagraphStyle('H2VI', parent=styles['BodyVI'], fontName='Review-Bold',
                             fontSize=12, leading=17, spaceBefore=11,
                             spaceAfter=7, keepWithNext=True))
    styles.add(ParagraphStyle('SmallVI', parent=styles['BodyVI'], fontSize=7.7,
                             leading=11, textColor=colors.HexColor('#465267')))
    styles.add(ParagraphStyle('CellVI', parent=styles['BodyVI'], fontSize=7.6,
                             leading=10.6, spaceAfter=0))
    styles.add(ParagraphStyle('KickerVI', parent=styles['SmallVI'],
                             fontName='Review-Bold', textColor=colors.HexColor('#8B4D2D')))
    width = A4[0] - 88

    def markup(value):
        text = html.escape(str(value), quote=False)
        for tag in ['b', '/b', 'i', '/i', 'br', 'br/']:
            text = text.replace('&lt;' + tag + '&gt;', '<' + tag + '>')
        text = re.sub(r'\[([A-Z][A-Z0-9-]*)\]', lambda m:
                      '<a href="' + html.escape(data['sources'][m[1]][1], quote=True)
                      + '" color="#8B4D2D">[' + m[1] + ']</a>'
                      if m[1] in data['sources'] else m[0], text)
        return text

    def p(value, style='BodyVI'):
        return Paragraph(markup(value), styles[style])

    def table(rows):
        n = len(rows[0])
        # All cells wrap, including long method names and source markers.
        fractions = {2: [.27, .73], 3: [.30, .35, .35],
                     4: [.19, .24, .29, .28]}.get(n, [1 / n] * n)
        cells = [[p(c, 'CellVI') for c in row] for row in rows]
        t = LongTable(cells, colWidths=[width * f for f in fractions],
                      repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#EAF0F6')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1),
             [colors.white, colors.HexColor('#F7F9FC')]),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 7),
            ('RIGHTPADDING', (0, 0), (-1, -1), 7),
            ('TOPPADDING', (0, 0), (-1, -1), 7),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
            ('LINEBELOW', (0, 0), (-1, 0), .5, colors.HexColor('#BCC8D5')),
        ]))
        return [t, Spacer(1, 9)]

    def figure(path, caption):
        img = Image(str(base / path))
        ratio = min(width / img.imageWidth, 220 / img.imageHeight)
        img.drawWidth = img.imageWidth * ratio
        img.drawHeight = img.imageHeight * ratio
        return KeepTogether([Spacer(1, 6), img, Spacer(1, 5),
                             p(caption, 'SmallVI'), Spacer(1, 7)])

    def generic(page):
        flow = [p(page.get('tag', 'GHI CHÚ'), 'KickerVI'),
                p(page['title'], 'H1VI')]
        if page.get('sub'):
            flow.append(p(page['sub']))
        for kind, value, *rest in page['items']:
            if kind == 'table':
                flow += table(value)
            elif kind == 'fig':
                flow.append(figure(value, rest[0]))
            else:
                flow.append(p(value, 'H2VI' if kind == 'h' else 'BodyVI'))
        return flow

    flow = [p('ARCHITECTURE REVIEW / OLYMPIC AI', 'KickerVI'),
            p(data['name'], 'H1VI'), p(data['subtitle']),
            p(' | '.join(data['stats']), 'SmallVI'),
            p('Đối chiếu nguồn: ' + data['review_date'] + '. Bản PDF và website '
              'dùng chung review.json. Điểm official và đề xuất thực hành chưa '
              'chạy được ghi riêng.'),
            p('Hình trích từ paper gốc, thuộc các tác giả được ghi dưới hình. '
              'Các reference [KEY] có thể bấm để mở nguồn.'),
            p('Mục đọc sâu', 'H2VI')]
    for i, topic in enumerate(data['topics'], 1):
        flow.append(p(f'{i:02d}. {topic["title"]}'))
    flow += [p('Phạm vi: bản đồ 17 nhóm challenge và 8 review chọn lọc; '
               'các nhóm chưa đọc sâu được đánh dấu rõ.'), PageBreak()]
    for page in data['intro']:
        flow += generic(page) + [PageBreak()]
    for topic in data['topics']:
        flow += [p(topic['tag'], 'KickerVI'), p(topic['title'], 'H1VI'),
                 p(topic['meta'], 'SmallVI'), p('Input / Output', 'H2VI'),
                 p(topic['io']), p('Motivation', 'H2VI'), p(topic['why'])]
        flow += table(topic['evidence_table'])
        flow += [p(topic['left_label'], 'H2VI'), p(topic['left']),
                 p(topic['right_label'], 'H2VI'), p(topic['right'])]
        if topic.get('figure'):
            flow.append(figure(topic['figure'], topic['caption']))
        for path, caption in topic.get('figures', []):
            flow.append(figure(path, caption))
        flow += [p('Điều đáng học', 'H2VI'), p(topic['lesson']),
                 p('Giới hạn bằng chứng', 'H2VI'), p(topic['evidence_note'], 'SmallVI'),
                 p(topic['lab_title'], 'H2VI'),
                 p('A0-A2: đề xuất thực hành, chưa có kết quả tự train.', 'SmallVI')]
        flow += table([['Khối', 'Dữ liệu / model / loss']] + topic['spec'])
        for heading, text in topic['steps']:
            flow += [p(heading, 'H2VI'), p(text)]
        flow.append(p('Failure modes cần đo', 'H2VI'))
        flow += [p('• ' + text) for text in topic['fail']]
        flow += [p(topic['budget']), p(topic['note'], 'SmallVI'), PageBreak()]
    for page in data.get('extra', []):
        flow += generic(page) + [PageBreak()]
    flow += [p('Nguồn tham khảo', 'H1VI')]
    for key, (title, url) in data['sources'].items():
        flow.append(p(f'[{key}] {title}'))
        # Break long URLs for readable, clickable references.
        label = html.escape(url).replace('/', '/<wbr/>').replace('_', '_<wbr/>')
        flow.append(Paragraph('<a href="' + html.escape(url, quote=True) + '">'
                              + label.replace('<wbr/>', '\u200b') + '</a>', styles['SmallVI']))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor('#D4DDE7'))
        canvas.line(44, 36, A4[0] - 44, 36)
        canvas.setFont('Review', 7)
        canvas.setFillColor(colors.HexColor('#465267'))
        canvas.drawString(44, 23, data['name'] + ' | Nguyễn Minh Quân | ' + data['review_date'])
        canvas.drawRightString(A4[0] - 44, 23, str(doc.page))
        canvas.restoreState()

    dest = base / data['filename']
    doc = SimpleDocTemplate(str(dest), pagesize=A4, leftMargin=44, rightMargin=44,
                            topMargin=42, bottomMargin=49, title=data['name'],
                            author='Architecture Review - Nguyễn Minh Quân')
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    print(dest.relative_to(ROOT))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slug', nargs='?', default='ntire2024')
    parser.add_argument('--font-dir', type=Path,
                        default=Path('/usr/share/fonts/truetype/dejavu'))
    args = parser.parse_args()
    build(args.slug, args.font_dir)
