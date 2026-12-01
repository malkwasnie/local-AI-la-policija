"""Porownanie modeli na tych samych danych.

Uzycie: python scripts/porownaj_modele.py DATASET ZWYKLE FILMY
  DATASET - katalog z images/test i labels/test (klasy 0-2 sluzby, 3 lightbar)
  ZWYKLE  - katalog ze zdjeciami bez pojazdow sluzb (falszywe alarmy)
  FILMY   - katalog z plikami .mp4 (co 6. klatka, prog 0.5)
"""
import sys, glob, os, time, numpy as np, cv2
from ultralytics import YOLO
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
D, ZW, FI = sys.argv[1:4]
# (nazwa, plik, imgsz, klasy "sluzby", klasy "lightbar")
M = [('Szymon 4kl 512/40ep', 'yolo26n-512px-40ep.pt', 512, {0,1,2}, {3}),
     ('Legion pojazdy 640', 'pojazdy-legion-n640-20261201.pt', 640, {0,1,2,3}, set()),
     ('Legion lightbar 640', 'lightbar-legion-n640-20261201.pt', 640, set(), {0,1})]
imgs = sorted(glob.glob(f'{D}/images/test/*.jpg'))
def gt(p):
    h, w = cv2.imread(p).shape[:2]; out = {'s': [], 'l': []}
    for l in open(p.replace('/images/', '/labels/')[:-4] + '.txt'):
        c, x, y, bw, bh = map(float, l.split())
        b = [(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]
        out['l' if c == 3 else 's'].append(b)
    return out
G = {p: gt(p) for p in imgs}
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix*iy; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
def ap50(preds, key):
    # preds: {img: [(conf, box)]}
    npos = sum(len(G[p][key]) for p in imgs); allp = []
    for p in imgs:
        for c, b in preds[p]: allp.append((c, p, b))
    allp.sort(key=lambda t: -t[0]); used = {p: [False]*len(G[p][key]) for p in imgs}; tp = []
    for c, p, b in allp:
        best, j = 0, -1
        for k, g in enumerate(G[p][key]):
            v = iou(b, g)
            if v > best and not used[p][k]: best, j = v, k
        if best >= 0.5: used[p][j] = True; tp.append(1)
        else: tp.append(0)
    tp = np.array(tp); ctp = np.cumsum(tp); rec = ctp/max(npos, 1); prec = ctp/np.arange(1, len(tp)+1)
    mrec = np.r_[0, rec, 1]; mpre = np.r_[1, prec, 0]
    for i in range(len(mpre)-2, -1, -1): mpre[i] = max(mpre[i], mpre[i+1])
    ap = np.sum((mrec[1:]-mrec[:-1]) * mpre[1:])
    sel = [i for i, (c, _, _) in enumerate(allp) if c >= 0.5]
    r50 = ctp[sel[-1]]/npos if sel else 0; p50 = ctp[sel[-1]]/len(sel) if sel else 0
    return ap, p50, r50
zw = sorted(glob.glob(f'{ZW}/**/*.jp*g', recursive=True))
films = sorted(glob.glob(f'{FI}/*.mp4'))
print(f'{"model":22s} | sluzby AP50  P@.5  R@.5 | lightbar AP50  P@.5  R@.5 | zwykle z FP sluzb@.5 | filmy: %klatek sluzby / lightbar | ms/klatke CPU M1')
for name, f, sz, S_, L_ in M:
    m = YOLO(os.path.join(MODELS, f)); ps = {}; pl = {}; t0 = time.time()
    for p in imgs:
        r = m.predict(p, imgsz=sz, conf=0.01, verbose=False, device='cpu')[0]
        bx = r.boxes.xyxy.tolist(); cl = [int(c) for c in r.boxes.cls]; cf = r.boxes.conf.tolist()
        ps[p] = [(c, b) for b, k, c in zip(bx, cl, cf) if k in S_]; pl[p] = [(c, b) for b, k, c in zip(bx, cl, cf) if k in L_]
    ms = (time.time()-t0)/len(imgs)*1000
    s = ap50(ps, 's') if S_ else None; l = ap50(pl, 'l') if L_ else None
    fp = '-'
    if S_:
        n = sum(any(int(k) in S_ for k, c in zip(r.boxes.cls, r.boxes.conf) if c >= 0.5) for r in (m.predict(p, imgsz=sz, conf=0.5, verbose=False, device='cpu')[0] for p in zw))
        fp = f'{n}/{len(zw)} ({n/len(zw):.0%})'
    fs = fl = tot = 0
    for fv in films:
        cap = cv2.VideoCapture(fv); i = 0
        while True:
            ok, fr = cap.read()
            if not ok: break
            i += 1
            if i % 6: continue
            r = m.predict(fr, imgsz=sz, conf=0.5, verbose=False, device='cpu')[0]; k = {int(c) for c in r.boxes.cls}
            tot += 1; fs += bool(k & S_); fl += bool(k & L_)
    fmt = lambda x: f'{x[0]:.3f} {x[1]:.2f} {x[2]:.2f}' if x else '   -            '
    print(f'{name:22s} | {fmt(s):20s} | {fmt(l):22s} | {fp:20s} | {fs/tot:.0%} / {fl/tot:.0%} | {ms:.0f}', flush=True)
