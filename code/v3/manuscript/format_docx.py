from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
import sys
d=Document(sys.argv[1])
for s in d.sections:
 s.page_width=Inches(8.27);s.page_height=Inches(11.69)
 s.top_margin=Inches(.78);s.bottom_margin=Inches(.78);s.left_margin=Inches(.84);s.right_margin=Inches(.84)
for st in d.styles:
 if st.type != 1: continue
 if st.name in ['Normal','Body Text','First Paragraph','Title','Author','Caption','Image Caption','Table Caption','Bibliography','Heading 1','Heading 2']:
  st.font.name='Times New Roman';st.font.size=Pt(11);st.font.color.rgb=RGBColor(0,0,0)
  pf=st.paragraph_format;pf.space_after=Pt(6);pf.line_spacing=1.13
  if st.name=='Title':
   st.font.name='Arial';st.font.size=Pt(20);st.font.bold=True;pf.space_after=Pt(10)
  elif st.name.startswith('Heading'):
   st.font.name='Arial';st.font.size=Pt(14 if st.name=='Heading 1' else 11);st.font.bold=True;pf.space_before=Pt(12);pf.space_after=Pt(5);pf.keep_with_next=True
  elif st.name in ['Caption','Image Caption','Table Caption']:
   st.font.size=Pt(9.5);st.font.italic=False;pf.space_after=Pt(7);pf.line_spacing=1.05;pf.keep_with_next=False
  elif st.name=='Author': pf.space_after=Pt(4)
for p in d.paragraphs:
 if p.style.name=='Title': p.alignment=WD_ALIGN_PARAGRAPH.CENTER
 if p._p.xpath('.//w:drawing'):
  p.paragraph_format.keep_with_next=True;p.alignment=WD_ALIGN_PARAGRAPH.CENTER
 if p.style.name in ['Image Caption','Table Caption']: p.paragraph_format.keep_together=True
for table in d.tables:
 for i,row in enumerate(table.rows):
  pr=row._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
  if i==0: pr.append(OxmlElement('w:tblHeader'))
  for c in row.cells:
   for p in c.paragraphs:
    p.paragraph_format.keep_with_next=True
    p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3);p.paragraph_format.line_spacing=1.0
    for r in p.runs: r.font.name='Arial';r.font.size=Pt(9);r.bold=(i==0)
for shape in d.inline_shapes:
 ratio=shape.height/shape.width;shape.width=Inches(6.45);shape.height=int(shape.width*ratio)
d.save(sys.argv[1])
