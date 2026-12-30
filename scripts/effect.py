from functools import lru_cache
import io
import json
from PIL import Image, ImageOps, ImageFont,ImageDraw

@lru_cache(maxsize=1)
def timing(assets):
    return json.loads((assets/'plan.json').read_text(encoding='utf8'))


@lru_cache(maxsize=36)
def label(assets,t,w,h,color,rotate):
    font=ImageFont.truetype(str(assets/'font.ttf'),130)
    l,b,r,u=font.getbbox(t)
    a=Image.new('L',(max(1,r-l),max(1,u-b)))
    ImageDraw.Draw(a).text((-l,-b),t,fill=255,font=font)
    a=a.resize((w,h),Image.Resampling.LANCZOS)
    if rotate:a=a.transpose(Image.Transpose.ROTATE_270)
    im=Image.new('RGBA',a.size,color);im.putalpha(a)
    return im
def caption(out,assets,s,x,y,w,h,color='white',rotate=False):
    if not s.strip():return
    ink=label(assets,s,w,h,color,rotate)
    out.paste(ink,(int(x-ink.width/2),int(y-ink.height/2)),ink)

@lru_cache(maxsize=8)
def decor(assets,n):
    return Image.open(assets/('type%d.png'%n)).convert('RGBA').resize((972, 540), Image.Resampling.LANCZOS)

def frame(ip,n):
    return ip.at(n) if hasattr(ip,'at') else ip
def cover(im,w,h,ax=.5,ay=.5,zoom=1):
    u,v=im.size;k=max(w/u,h/v)*zoom
    a,b=w/k,h/k
    x=max(0,min(u-a,u*ax-a/2));y=max(0,min(v-b,v*ay-b/2))
    return im.resize((w,h),Image.Resampling.BICUBIC,(x,y,min(u,x+a),min(v,y+b)))

import numpy as np
def render(f,images,cfg,assets):
    plan=timing(assets)
    out=Image.new('RGB',(972,540),tuple(plan['bg']))
    if cfg['words']==plan['title']:
        ink=decor(assets,0);out.paste(ink,(0,0),ink)
    else:
        for j,s in enumerate(cfg['words']):
            w=min(plan['widths'][j],max(1,len(s)*85))
            caption(out,assets,s,486,plan['centers'][j],w,min(84,max(30,round(1.28*w/max(1,len(s))))),'#bb1a22')
    for k,on in enumerate(plan['onsets']):
        if f<on:continue
        start,count=plan['rates'][k]
        n=round(30*start)+int(.5+(count-1)*(f-on)/(208-on))
        r,c=divmod(k,3)
        x,x1=plan['x'][c:c+2];y,y1=plan['y'][r:r+2]
        cell=cover(frame(images[k],n),x1-x,y1-y,.5,plan['fc'][k])
        a=np.asarray(cell,dtype='f')
        lum=a[:,:,0]*.299+a[:,:,1]*.587+a[:,:,2]*.114
        target=[120,127,94,76,72,123,106,140,129][k]
        gain=.95*max(.6,min(1.12,target/max(20,float(lum[2::8,2::8].mean()))))
        v=np.clip((a*.7+lum[:,:,None]*.3)*gain+5,0,255).astype('uint8')
        out.paste(Image.fromarray(v),(x,y))
    return out
