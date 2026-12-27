import numpy as np, sys
from scipy.ndimage import map_coordinates, gaussian_filter
from PIL import Image, ImageDraw
W,H,SS=900,360,2; PX=7.6*SS; INC=np.radians(80); ROLL=np.radians(-14); D=52.; RIN,ROUT=5.2,17.
w,h=W*SS,H*SS
# photon orbits around a Schwarzschild black hole: u'' = 3u^2 - u, for each impact parameter b
bs=np.concatenate([np.arange(.02,12,.008),np.geomspace(12,300,500)])
dp=.006; N=int(3.4*np.pi/dp); u=np.zeros(len(bs)); v=1/bs; U=np.zeros((len(bs),N),np.float32); cap=np.zeros(len(bs),bool); esc=np.full(len(bs),np.nan)
f=lambda u:3*u*u-u
for k in range(N):
    u0=u.copy()
    U[:,k]=np.where(cap,9,np.where(np.isnan(esc),u,-1))
    k1u,k1v=v,f(u);k2u,k2v=v+dp/2*k1v,f(u+dp/2*k1u);k3u,k3v=v+dp/2*k2v,f(u+dp/2*k2u);k4u,k4v=v+dp*k3v,f(u+dp*k3u)
    u=u+dp/6*(k1u+2*k2u+2*k3u+k4u);v=v+dp/6*(k1v+2*k2v+2*k3v+k4v)
    cap|=(u>.5)&np.isnan(esc); u=np.where(cap,.5,u);v=np.where(cap,0,v)
    esc=np.where(np.isnan(esc)&~cap&(u<=0),(k+np.clip(u0/np.maximum(u0-u,1e-12),0,1))*dp,esc)
alpha=np.where(np.isnan(esc),0,esc-np.pi)
# static maps, twice the canvas so that the hole can be anywhere
yy,xx=np.mgrid[-h:h,-w:w].astype(np.float32); X=xx/PX; Y=-yy/PX; B=np.hypot(X,Y)+1e-4
bi=np.interp(B,bs,np.arange(len(bs))); j=np.rint(bi).astype(int)
shadow=cap[j]; al=np.interp(B,bs,alpha)
s=B-D*np.tan(np.clip(al,0,1.35)); far=np.clip((1.2-al)/.5,0,1)*(~shadow)
SX=(X/B*s*PX).astype(np.float32); SY=(-Y/B*s*PX).astype(np.float32)
c_,s_=np.cos(ROLL),np.sin(ROLL); XR=X*c_-Y*s_; YR=X*s_+Y*c_; sp=YR/B; cp=XR/B
ph0=np.mod(np.arctan2(-np.cos(INC),sp*np.sin(INC)),np.pi)
layers=[]
for k in range(3):
    ph=ph0+k*np.pi; q=np.rint(ph/dp).astype(int); ok=q<N; uu=np.where(ok,U[j,np.minimum(q,N-1)],-1); r=np.where(uu>0,1/np.maximum(uu,1e-6),1e6)
    m=(r>RIN)&(r<ROUT)&(uu<5)
    idx=np.nonzero(m); r=r[idx]; p=ph[idx]
    px=r*np.sin(p)*cp[idx]; py=r*np.sin(p)*sp[idx]; pz=r*np.cos(p)
    e2=py*np.cos(INC)-pz*np.sin(INC)       # in-disc axis
    az=np.arctan2(e2,px)
    g=np.sqrt(np.maximum(1-3/np.maximum(r,3.3),.02))/(1+r**-1.5*B[idx]*cp[idx]*np.sin(INC))
    layers.append((idx,r.astype(np.float32),az.astype(np.float32),g.astype(np.float32)))
rng=np.random.default_rng(8)
def noise(nr,na,sr,sa):
    n=gaussian_filter(rng.standard_normal((nr,na)),(sr,sa),mode=('nearest','wrap')); return (n/n.std()).astype(np.float32)
NR,NA=256,2048; tex=noise(NR,NA,2.2,46)*.65+noise(NR,NA,1.1,16)*.5+noise(NR,NA,5,90)*.5
def samp(r,a): return map_coordinates(tex,[(r-RIN)/(ROUT-RIN)*(NR-1),np.mod(a/(2*np.pi),1)*NA],order=1,mode='grid-wrap')
# backdrop: phrase in hand-drawn 8-bit letters, and stars
WORDS,PIXEL=('PER ASPERA','AD ASTRA'),5
GLYPHS={k:v.split() for k,v in {
'S':'.####.. ##..##. ##..... .#####. .....## ##...## .#####.','H':'##...## ##...## ##...## ####### ##...## ##...## ##...##',
'I':'.###### ...##.. ...##.. ...##.. ...##.. ...##.. .######','P':'######. ##...## ##...## ##...## ######. ##..... ##.....',
'T':'######. ..##... ..##... ..##... ..##... ..##... ..##...','O':'.#####. ##...## ##...## ##...## ##...## ##...## .#####.',
'M':'##...## ###.### ####### ####### ##.#.## ##...## ##...##','A':'..###.. .##.##. ##...## ##...## ####### ##...## ##...##',
'E':'####### ##..... ##..... ######. ##..... ##..... #######','D':'#####.. ##..##. ##...## ##...## ##...## ##..##. #####..',
'R':'######. ##...## ##...## ##..### #####.. ##.###. ##..###'}.items()}
P=360*SS//2
def back():
    im=Image.new('L',(w+2*P,h+2*P)); d=ImageDraw.Draw(im); q=PIXEL*SS
    for n,line in enumerate(WORDS):
        x=P+46*SS; y=P+h//2-9*q+n*11*q
        for ch in line:
            for r,row in enumerate(GLYPHS.get(ch,())):
                for c,on in enumerate(row):
                    if on=='#': d.rectangle((x+c*q,y+r*q,x+(c+1)*q-1,y+(r+1)*q-1),fill=255)
            x+=(5 if ch==' ' else 7 if ch=='T' else 8)*q
    t=np.asarray(im,np.float32)/255; st=np.zeros(t.shape+(3,),np.float32)
    n=1500; ys=rng.integers(3,t.shape[0]-3,n); xs=rng.integers(3,t.shape[1]-3,n); mag=np.minimum(rng.pareto(1.5,n)*.22+.12,3.2); tc=rng.uniform(0,1,n)[:,None]
    st[ys,xs]=mag[:,None]*((1-tc)*np.array([1,.82,.62])+tc*np.array([.7,.84,1])); st=np.stack([gaussian_filter(st[...,i],.95)*6.5 for i in range(3)],-1)
    return t,st
TXT,ST=back()
def frame(t):
    th=2*np.pi*t; th=th-.62*np.sin(th)
    cx=int(round((W*(.475+.315*np.cos(th)))*SS)); cy=int(round((H*(.5+.13*np.sin(th)))*SS))
    sl=(slice(h-cy,2*h-cy),slice(w-cx,2*w-cx))
    c=[SY[sl]+cy+P,SX[sl]+cx+P]; fr=far[sl]
    img=np.stack([map_coordinates(ST[...,i],c,order=1) for i in range(3)],-1)
    tx=map_coordinates(TXT,c,order=1)[...,None]; img=img*(1-tx)+tx*np.array([.93,.95,1.])*1.7; img*=fr[...,None]
    glow=np.zeros_like(img)
    for (iy,ix),r,az,g in reversed(layers):
        y=iy-(h-cy); x=ix-(w-cx); ok=(y>=0)&(y<h)&(x>=0)&(x<w); y,x,r_,a_,g_=y[ok],x[ok],r[ok],az[ok],g[ok]
        om=2*np.pi*r_**-1.5*26
        w1=t; n=(samp(r_,a_-om*t)*(1-w1)+samp(r_,a_-om*(t-1))*w1)/np.sqrt(w1*w1+(1-w1)**2)
        q=(r_-RIN)/(ROUT-RIN); prof=np.clip(q/.06,0,1)*(1-q)**1.35*np.exp(-q*1.1)
        I=prof*np.exp(.52*n)*g_**3.2*2.3
        T=np.clip((1-q)*.75+.35*(g_-.75),0,1.15)[:,None]
        col=np.array([1,.33,.08])*(1-T)+np.array([1,.86,.66])*T
        a=np.clip(prof*2.6*np.exp(.3*n),0,.96)[:,None]
        img[y,x]=img[y,x]*(1-a)+col*I[:,None]; glow[y,x]+=col*I[:,None]
    im=img.reshape(H,SS,W,SS,3).mean((1,3)); gl=glow.reshape(H,SS,W,SS,3).mean((1,3))
    for s_,k_ in((4,.20),(14,.13),(40,.12)): im=im+k_*np.stack([gaussian_filter(gl[...,i],s_) for i in range(3)],-1)
    im=1-np.exp(-1.55*im); im=np.clip(im,0,1)**(1/1.25)
    bg=np.array([5,7,12])/255; im=bg+(1-bg)*im
    return (im*255+.5).astype(np.uint8)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='test':
        Image.fromarray(np.vstack([frame(t) for t in (0,.2,.36,.5)])).save('test.png')
    else:
        from multiprocessing import Pool
        n=int(sys.argv[2])
        def go(i): Image.fromarray(frame(i/n)).save(f'fr/{i:04d}.png')
        import os; os.makedirs('fr',exist_ok=True)
        with Pool(3) as p: p.map(go,range(n))
