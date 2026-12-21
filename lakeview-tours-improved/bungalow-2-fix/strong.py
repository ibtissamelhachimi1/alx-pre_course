# Stronger version for dark outdoor shots: global lift + local shadow lift (shaded areas get extra light)
import sys, os, numpy as np
from PIL import Image, ImageFilter
src, dst, amt = sys.argv[1], sys.argv[2], float(sys.argv[3]); SATK = float(sys.argv[4]) if len(sys.argv)>4 else 0.0
im = Image.open(src).convert("RGB")
a = np.asarray(im, dtype=np.float32) / 255.0
lin = np.where(a <= 0.04045, a/12.92, ((a+0.055)/1.055)**2.4)
Y = 0.2126*lin[...,0]+0.7152*lin[...,1]+0.0722*lin[...,2]
L = np.where(Y <= 0.0031308, Y*12.92, 1.055*np.power(Y,1/2.4)-0.055)
# local illumination: heavily blurred lightness
Li = Image.fromarray(np.clip(L*255,0,255).astype(np.uint8))
small = Li.resize((512,256), Image.BILINEAR).filter(ImageFilter.GaussianBlur(6))
B = np.asarray(small.resize(Li.size, Image.BILINEAR), dtype=np.float32)/255.0
# gamma per pixel: darker surroundings -> stronger lift
g = 0.80 - amt*np.clip((0.80 - B)/0.80, 0, 1)**0.8
g = np.clip(g, 0.33, 1.0)
L2 = L + (np.power(np.clip(L,1e-4,1), g) - L) * np.clip(1.0-L,0,1)**0.5
L2 = np.where(L < 0.03, L + (L2-L)*(L/0.03), L2)
ratio = (L2/np.maximum(L,1e-4))[...,None]
out = a*ratio
lum = (0.2126*out[...,0]+0.7152*out[...,1]+0.0722*out[...,2])[...,None]
sat = 1.0 / (1.0 + np.clip(ratio-1.0,0,2.0)*SATK)
out = lum + (out-lum)*sat
out = np.where(out > 0.92, 0.92 + (1-np.exp(-(out-0.92)/0.08))*0.08, out)
img = Image.fromarray(np.clip(out*255+0.5,0,255).astype(np.uint8))
img = img.filter(ImageFilter.UnsharpMask(radius=40, percent=14, threshold=0))
img = img.filter(ImageFilter.UnsharpMask(radius=1.1, percent=45, threshold=3))
img.save(dst, "JPEG", quality=84, optimize=True, progressive=True, subsampling="4:2:0")
print(dst, os.path.getsize(src)//1024, "->", os.path.getsize(dst)//1024, "KB")
