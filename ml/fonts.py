"""Pinned open fonts. Only needed for training, data inspection or local demos."""
from pathlib import Path
import subprocess, concurrent.futures
root=Path(__file__).resolve().parents[1]/'.local/fonts'
root.mkdir(parents=True,exist_ok=True)
base='https://raw.githubusercontent.com/'
urls={
'wen':base+'lxgw/LxgwWenkaiGB/8b36fb73ccc1df2a7c21329bf62ca21cbe54e97a/fonts/TTF/LXGWWenKaiGB-Regular.ttf',
'marker':base+'lxgw/LxgwMarkerGothic/69a46ef680d7c44c07eb2deabe4088ff10204d0f/fonts/ttf/LXGWMarkerGothic-Regular.ttf',
'xiao':'https://github.com/lxgw/kose-font/releases/download/v3.126/Xiaolai-Regular.ttf',
'yo':'https://github.com/lxgw/yozai-font/releases/download/v0.868/Yozai-Regular.ttf',
**{f'j{i}':base+f'jasonhandwriting/JasonHandwriting/e488583c07077850aa4a2a6280baa20374cccde2/JasonHandwriting{i}.ttf' for i in range(1,10)}
}
def fetch(pair):
 name,url=pair
 p=root/(name+'.ttf')
 if p.exists(): return
 tmp=p.with_suffix('.part')
 subprocess.run(['curl','-fLsS','--retry','3','--max-time','180','-o',str(tmp),url],check=True)
 assert tmp.read_bytes()[:4] in [b'\0\1\0\0',b'OTTO'],name
 tmp.replace(p)
 print(name,p.stat().st_size,flush=True)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(4) as executor:
  list(executor.map(fetch,urls.items()))
