# Darken an overexposed outdoor garden seen from inside (natural daylight look); interior untouched.
import sys, numpy as np
from PIL import Image, ImageFilter
src, dst, gam, satk = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
im = Image.open(src).convert("RGB"); W,H = im.size
a = np.asarray(im, dtype=np.float32)/255.0
Lb = np.asarray(im.convert("L").resize((512,256)).filter(ImageFilter.GaussianBlur(4)).resize((W,H), Image.BILINEAR), dtype=np.float32)/255.0
hsv = np.asarray(im.resize((512,256)).filter(ImageFilter.GaussianBlur(4)).resize((W,H)).convert("HSV"), dtype=np.float32)/255.0
hue, sv = hsv[...,0]*360, hsv[...,1]
plant = np.clip(1-np.abs(hue-100)/70,0,1)*np.clip((sv-0.12)/0.12,0,1)
t = np.clip((Lb-0.50)/0.20,0,1); bright = t*t*(3-2*t)
w = np.clip(np.maximum(plant*np.clip((Lb-0.35)/0.15,0,1), bright),0,1)
# exclude the top band (roof / ceiling) and bottom (floor)
yy = np.linspace(0,1,H)[:,None]
xx = np.linspace(0,1,W)[None,:]
side = np.clip((0.225-xx)/0.02,0,1) + np.clip((xx-0.765)/0.02,0,1)   # only the two outdoor views (left & right), not the room
w = w*np.clip((yy-0.27)/0.06,0,1)*np.clip((0.70-yy)/0.06,0,1)*side
w = np.asarray(Image.fromarray((w*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(6)), dtype=np.float32)/255.0
np.save("sel/w.npy", w[::8,::8]); print("w mean garden", w[600:1000,3200:4000].mean(), "Lb", Lb[600:1000,3200:4000].mean())
# darken: gamma > 1 on luminance (pulls washed-out mids down, keeps highlights)
L = 0.2126*a[...,0]+0.7152*a[...,1]+0.0722*a[...,2]
L2 = np.power(np.clip((L-0.18)/0.82,0,1), gam)
ratio = (L2/np.maximum(L,1e-4))[...,None]
out = a*ratio
lum = (0.2126*out[...,0]+0.7152*out[...,1]+0.0722*out[...,2])[...,None]
out = lum + (out-lum)*satk          # tame neon greens
out = a*(1-w[...,None]) + out*w[...,None]
Image.fromarray(np.clip(out*255+0.5,0,255).astype(np.uint8)).save(dst,"JPEG",quality=86,optimize=True,progressive=True,subsampling="4:2:0")
