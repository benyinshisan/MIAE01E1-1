"""Render the English Markdown report as a paginated PDF.

Requires reportlab and Pillow. Font locations may be supplied explicitly.
Author: 陈博文 2260031814.
"""
import argparse
import html
import re
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.pagesizes import A4


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('docs/course-report.md'))
    parser.add_argument('--out',type=Path,default=Path('docs/deliverables/MIAE01-DQN-report.pdf'))
    parser.add_argument('--font-dir',type=Path,required=True,help='Directory containing arial.ttf, arialbd.ttf and simsun.ttc')
    args=parser.parse_args()
    raw=args.source.read_text(encoding='utf-8')
    if 'inserted from the completed' in raw:
        raise RuntimeError('Formal evidence must be inserted before exporting the report')
    for name,filename in [('Body','arial.ttf'),('BodyBold','arialbd.ttf'),('CJK','simsun.ttc')]:
        pdfmetrics.registerFont(TTFont(name,str(args.font_dir/filename)))
    pdfmetrics.registerFontFamily('Body',normal='Body',bold='BodyBold',italic='Body',boldItalic='BodyBold')
    styles=getSampleStyleSheet()
    for style in styles.byName.values():
        style.fontName='Body'
    styles.add(ParagraphStyle('ReportBody',fontName='Body',fontSize=10.2,leading=14.2,
                              spaceAfter=8,splitLongWords=True))
    styles.add(ParagraphStyle('Cell',parent=styles['ReportBody'],fontSize=8.5,leading=11,spaceAfter=0))
    styles.add(ParagraphStyle('Caption',parent=styles['ReportBody'],fontSize=9,leading=12,textColor=colors.HexColor('#46515b')))
    styles.add(ParagraphStyle('TableCaption',parent=styles['Caption'],keepWithNext=True))
    styles['Title'].fontName='BodyBold'; styles['Title'].fontSize=23; styles['Title'].leading=28
    for key,size in [('Heading1',15),('Heading2',12.3)]:
        styles[key].fontName='BodyBold';styles[key].fontSize=size;styles[key].leading=size+4
        styles[key].spaceBefore=12; styles[key].spaceAfter=7; styles[key].keepWithNext=True
    def rich(text):
        text=html.escape(text)
        text=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',lambda m:f'<a href="{m[2]}" color="#176d9b">{m[1]}</a>',text)
        text=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',text)
        text=re.sub(r'`([^`]+)`',r'\1',text)
        text=re.sub(r'([\u3400-\u9fff]+)',r'<font name="CJK">\1</font>',text)
        return text
    width=A4[0]-88
    story=[];lines=raw.splitlines();i=0
    while i<len(lines):
        line=lines[i].strip();i+=1
        if not line or line.startswith('<!--'): continue
        if line.startswith('!['):
            match=re.match(r'!\[(.*?)\]\((.*?)\)',line)
            path=args.source.parent/match[2]
            iw,ih=ImageReader(str(path)).getSize()
            draw_width=min(width,iw);draw_height=draw_width*ih/iw
            if draw_height>290:draw_width*=290/draw_height;draw_height=290
            story.extend([KeepTogether([Image(str(path),width=draw_width,height=draw_height),Paragraph(rich(match[1]),styles['Caption'])]),Spacer(1,8)])
        elif line.startswith('|'):
            rows=[line]
            while i<len(lines) and lines[i].strip().startswith('|'):
                rows.append(lines[i].strip());i+=1
            values=[[x.strip() for x in row.strip('|').split('|')] for row in rows if not re.fullmatch(r'[| :\-]+',row)]
            n=len(values[0]); fractions=([.27,.22,.51] if n==3 else [.28]+[.72/(n-1)]*(n-1))
            if n==2:fractions=[.32,.68]
            cells=[[Paragraph(('<b>'+rich(v)+'</b>') if index==0 else rich(v),styles['Cell']) for v in row] for index,row in enumerate(values)]
            table=Table(cells,colWidths=[width*f for f in fractions],repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7eef3')),
                ('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#516575')),
                ('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#d6dfe4')),
                ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
            story.extend([table,Spacer(1,10)])
        elif line.startswith('**Table '):story.append(Paragraph(rich(line),styles['TableCaption']))
        elif line.startswith('# '):story.append(Paragraph(rich(line[2:]),styles['Title']))
        elif line.startswith('## '):story.append(Paragraph(rich(line[3:]),styles['Heading1']))
        elif line.startswith('### '):story.append(Paragraph(rich(line[4:]),styles['Heading2']))
        else:
            paragraph=[line]
            while i<len(lines) and lines[i].strip() and not lines[i].lstrip().startswith(('#','|','![','<!--')):
                paragraph.append(lines[i].strip());i+=1
            story.append(Paragraph(rich(' '.join(paragraph)),styles['ReportBody']))
    def page(canvas,doc):
        canvas.saveState();canvas.setFont('Body',8);canvas.setFillColor(colors.HexColor('#566674'))
        canvas.drawString(44,24,'MIAE01 | DQN reproduction and adversarial play')
        canvas.drawRightString(A4[0]-44,24,str(doc.page))
        canvas.restoreState()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(args.out),pagesize=A4,rightMargin=44,leftMargin=44,topMargin=40,bottomMargin=42,
        title='DQN on Pong: Reproduction, Training Budget and Adversarial Play',author='陈博文 2260031814; 沈坤龙 2260031685; 黄俊皓 2260032112')
    doc.build(story,onFirstPage=page,onLaterPages=page)
    print(args.out)


if __name__=='__main__':main()
