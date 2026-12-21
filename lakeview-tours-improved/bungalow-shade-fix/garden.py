# Put the bright outdoor garden back to the original photo; keep the brightened interior/porch.
import sys, numpy as np
from PIL import Image, ImageFilter
raw, enh, dst, lo, hi = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
R = Image.open(raw).convert("RGB"); E = Image.open(enh).convert("RGB")
if R.size != E.size: R = R.resize(E.size, Image.LANCZOS)
r = np.asarray(R, dtype=np.float32); e = np.asarray(E, dtype=np.float32)
Lr = R.convert("L").resize((512,256), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3)).resize(E.size, Image.BILINEAR)
Lr = np.asarray(Lr, dtype=np.float32)/255.0
hsv = np.asarray(R.resize((512,256)).filter(ImageFilter.GaussianBlur(3)).resize(E.size).convert("HSV"), dtype=np.float32)/255.0
hue = hsv[...,0]*360; sv = hsv[...,1]
plant = np.clip(1-np.abs(hue-100)/70,0,1)*np.clip((sv-0.15)/0.15,0,1)
t = np.clip((Lr-lo)/(hi-lo),0,1); w = t*t*(3-2*t)
w = np.maximum(w, plant*np.clip((Lr-0.3)/0.2,0,1))[...,None]
out = e*(1-w) + r*w
Image.fromarray(np.clip(out+0.5,0,255).astype(np.uint8)).save(dst,"JPEG",quality=86,optimize=True,progressive=True,subsampling="4:2:0")
