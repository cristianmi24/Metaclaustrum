"""Generate matching Word and LaTeX sources from the canonical Markdown."""
from pathlib import Path
import subprocess,re,sys
base=Path(__file__).resolve().parents[1];m=base/'manuscript';stem='Metaclaustrum_V5_NMI'
for extension in ['tex','docx']:
 args=['pandoc',stem+'.md','-f','markdown','-t','latex' if extension=='tex' else 'docx','-o',stem+'.'+extension]
 if extension=='tex':args+=['-s','--variable','geometry:margin=0.72in']
 subprocess.run(args,cwd=m,check=True)
p=m/(stem+'.tex');s=p.read_text().replace('.png}', '.pdf}')
s=s.replace('\\usepackage{graphicx}','\\usepackage{graphicx}\n\\usepackage{caption}\n\\captionsetup{labelformat=empty,font=small}')
s=re.sub(r'https://[^\s}]+',lambda a:r'\url{'+a.group(0).rstrip('.')+'}'+('.' if a.group(0).endswith('.') else ''),s)
s=s.replace('(revision\na36c739020e01763fe789b4b85e2df55d6180012)', '(revision\\newline\na36c739020e01763fe789b4b85e2df55d6180012)')
s=s.replace('\\begin{figure}','\\begin{figure}[!htbp]');p.write_text(s)
subprocess.run([sys.executable,str(base/'audit/format_docx.py'),str(m/(stem+'.docx'))],check=True)
