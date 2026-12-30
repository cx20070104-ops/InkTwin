"""Generate non-personal documents locally. Requires ml/fonts.py, Pillow, reportlab, python-docx."""
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from docx import Document
from docx.shared import Inches
root=Path(__file__).resolve().parents[1]/'.local'
out=root/'qa'
out.mkdir(exist_ok=True)
rows=['春天的风从哪里来','我在纸上写下今天','山水之间日月星光']
for name in ('j7','j2','yo','xiao','j8'):
    img=Image.new('RGB',(1120,456),'white')
    draw=ImageDraw.Draw(img)
    f=ImageFont.truetype(str(root/'fonts'/(name+'.ttf')),100)
    for y,row in enumerate(rows):
        for x,ch in enumerate(row):
            draw.text((100+x*129,87+y*141),ch,font=f,anchor='mm',fill='#172758')
    img.save(out/(name+'.png'))
personal=['春风吹过山间小路','白云映在碧水中央','午后阳光穿透树叶','我用蓝笔记录今天','窗外飞鸟掠向远方','星月相伴静夜安宁']
assert len(set(''.join(personal)))==48
img=Image.new('RGB',(1120,880),'white')
draw=ImageDraw.Draw(img)
f=ImageFont.truetype(str(root/'fonts'/'j7.ttf'),100)
for y,row in enumerate(personal):
    for x,ch in enumerate(row):
        draw.text((100+x*129,87+y*141),ch,font=f,anchor='mm',fill='#172758')
img.save(out/'personal.png')
out.joinpath('personal.txt').write_text('\n'.join(personal),encoding='utf8')
img=Image.new('RGB',(920,390),'white')
d=ImageDraw.Draw(img)
for x in [30,350,670]:
    d.rectangle((x,124,x+206,246),outline='black',width=6)
for x in [235,555]:
    d.line((x,185,x+110,185),fill='black',width=6)
    d.polygon([(x+110,185),(x+88,166),(x+88,205)],fill='black')
f=ImageFont.truetype(str(root/'fonts'/'wen.ttf'),54)
for x,label in enumerate(['输入','处理','输出']):d.text((135+x*320,185),label,font=f,anchor='mm',fill='black')
img.save(out/'figure.png')
title='系统示意图'
text='从输入到输出，数据会经过处理。'
doc=Document()
doc.add_heading(title,0)
doc.add_paragraph(text)
doc.add_picture(str(out/'figure.png'),width=Inches(4))
doc.add_paragraph('一个简单的示意图。')
doc.save(out/'note.docx')
pdfmetrics.registerFont(TTFont('Xiao',str(root/'fonts'/'j2.ttf')))
g=canvas.Canvas(str(out/'note.pdf'))
g.setFont('Xiao',18)
g.drawString(72,741,title)
g.drawString(72,680,text)
g.drawImage(str(out/'figure.png'),72,470,width=350,height=148)
g.showPage()
g.setFont('Xiao',18)
g.drawString(72,730,'第二页的正文内容。')
g.save()
g=canvas.Canvas(str(out/'scan.pdf'))
g.drawImage(str(out/'j7.png'),45,460,width=495,height=202)
g.save()
(out/'note.txt').write_text((text+'\n')*70)
