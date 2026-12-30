"""Render glyphs on normalized support. Evaluation fonts never enter pretraining."""
from pathlib import Path
from fonts import root, urls
import numpy as np
from PIL import ImageFont, Image, ImageDraw
from fontTools.ttLib import TTFont
import concurrent.futures
def prepare(name):
    path=root/f'{name}.ttf'
    font=ImageFont.truetype(str(path),88)
    cmap=TTFont(path).getBestCmap()
    pool=''.join(chr(k) for k in range(0x4e00,0xa000) if k in cmap)
    chars=np.random.default_rng(703).choice(list(pool),min(len(pool),3400),replace=False)
    data=[]
    for c in chars:
        glyph=Image.new('L',(128,128))
        ImageDraw.Draw(glyph).text((64,64),c,255,font=font,anchor='mm')
        box=glyph.getbbox()
        if not box: continue
        im=glyph.crop(box)
        factor=36/max(im.size)
        im=im.resize(tuple(max(1,round(factor*v)) for v in im.size), Image.Resampling.LANCZOS)
        sheet=Image.new('L',(48,48))
        sheet.paste(im, ((48-im.width)//2,(48-im.height)//2))
        data.append(np.asarray(sheet))
    np.save(root/f'{name}.npy',np.stack(data))
    print(name,len(data),flush=True)
if __name__=='__main__':
    with concurrent.futures.ProcessPoolExecutor(3) as e: list(e.map(prepare,urls))
