from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
import sys
p=Path(sys.argv[1]);d=Document(p)
for sec in d.sections:
 sec.page_width=Inches(8.5);sec.page_height=Inches(11);sec.top_margin=sec.bottom_margin=Inches(.83);sec.left_margin=sec.right_margin=Inches(.82)
 footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
for st in d.styles:
 if st.type in (1,2):
  st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
  if st.name not in ('Title','Subtitle'):st.font.size=Pt(11)
for n,size in [('Title',17),('Heading 1',14),('Heading 2',12),('Heading 3',11)]:
 st=next(s for s in d.styles if s.style_id==n.replace(" ",""));st.font.size=Pt(size);st.font.bold=True
 st.paragraph_format.keep_with_next=True
 st.paragraph_format.space_before=Pt(9 if n!='Title' else 0);st.paragraph_format.space_after=Pt(5)
for n in ('Normal','Body Text','First Paragraph'):
 try:
  st=d.styles[n];st.paragraph_format.space_after=Pt(5);st.paragraph_format.line_spacing=1.08
 except KeyError:pass
for para in d.paragraphs:
 if para.style.name=='Title':para.alignment=WD_ALIGN_PARAGRAPH.CENTER
 # figures and captions: image keeps following caption
 if para._p.xpath('.//w:drawing'):para.paragraph_format.keep_with_next=True
for table in d.tables:
 table.alignment=WD_TABLE_ALIGNMENT.CENTER;table.autofit=False
 count=len(table.columns)
 widths=[1.65]+[(6.86-1.65)/(count-1)]*(count-1) if count==8 else [2.0,2.43,2.43]
 for i,w in enumerate(widths):table.columns[i].width=Inches(w)
 for ri,row in enumerate(table.rows):
  row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
  if ri==0:row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
  for i,cell in enumerate(row.cells):
   cell.width=Inches(widths[i]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   for para in cell.paragraphs:
    para.alignment=WD_ALIGN_PARAGRAPH.LEFT if i==0 else WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_after=Pt(2);para.paragraph_format.space_before=Pt(2)
    for run in para.runs:run.font.size=Pt(9);run.bold=(ri==0)
d.save(p)
