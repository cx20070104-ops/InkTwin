"""Render identical sets of Han characters for support/query meta-training."""
import concurrent.futures
from pathlib import Path
from fontTools.ttLib import TTFont
from PIL import Image, ImageFont, ImageDraw
import numpy as np
from fonts import root

# The final three faces are excluded from training this model.
FACES = ('j2', 'j8', 'yo', 'xiao', 'j1', 'j3', 'j4', 'j5', 'wen', 'marker', 'j6', 'j7', 'j9')
BENCH = Path(__file__).with_name('characters.txt')
PATH = root / 'paired'
PATH.mkdir(exist_ok=True)

def render(args):
    name, letters = args
    face = ImageFont.truetype(str(root / (name+'.ttf')), 108)
    out = np.empty((len(letters),48,48), dtype=np.uint8)
    for i,ch in enumerate(letters):
        im = Image.new('L',(152,152))
        ImageDraw.Draw(im).text((76,76),ch,font=face,anchor='mm',fill=255)
        rect = im.getbbox()
        if not rect:
            raise ValueError((name,ch))
        glyph = im.crop(rect)
        ratio = 36 / max(glyph.size)
        glyph = glyph.resize(tuple(max(1,round(d*ratio)) for d in glyph.size),Image.Resampling.LANCZOS)
        tile = Image.new('L',(48,48))
        tile.paste(glyph,((48-glyph.width)//2,(48-glyph.height)//2))
        out[i] = np.asarray(tile)
    np.save(PATH / (name+'.npy'),out)
    return name,len(letters)

def main():
    tables = [set(TTFont(root/(name+'.ttf')).getBestCmap()) for name in FACES]
    letters = [chr(k) for k in sorted(set.intersection(*tables)) if 0x4e00<=k<0xa000]
    reserved = set(''.join(BENCH.read_text().splitlines()))
    letters = [c for c in letters if c not in reserved]
    letters = ''.join(np.random.default_rng(114).permutation(letters))
    (PATH/'chars.txt').write_text(letters)
    print('glyphs',len(letters),'fixed validation set',256,flush=True)
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        for result in pool.map(render,[(name,letters) for name in FACES]):
            print(result,flush=True)

if __name__=='__main__':
    main()
