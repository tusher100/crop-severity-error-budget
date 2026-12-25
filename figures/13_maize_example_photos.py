# %% [markdown]
# # Paper 6 - Notebook 13: example drone photos of the maize fields
# Reads single photos from flight archives (USDA Ag Data Commons, doi 10.15482/USDA.ADC/34890802, CC0). No analysis.
# %%
import json, urllib.request, tarfile, time, numpy as np, cv2
import os; OUT=os.environ.get('P6_OUT','/kaggle/working'); L=json.load(urllib.request.urlopen('https://api.figshare.com/v2/articles/34890802',timeout=60)); F={x['name']:x['download_url'] for x in L['files']}
S=[]
for d in ('20240718','20240802'):
    k=0; t0=time.time(); row=[]
    try:
        with urllib.request.urlopen(F[f'DJI_{d}_C6B-2024.tar.gz'],timeout=300) as r, tarfile.open(fileobj=r,mode='r|gz') as t:
            for m in t:
                if not m.name.lower().endswith(('.jpg','.jpeg')): continue
                k+=1
                if k%20: continue
                im=cv2.imdecode(np.frombuffer(t.extractfile(m).read(),np.uint8),1); h,w=im.shape[:2]; a=cv2.resize(im,(1200,int(1200*h/w)),interpolation=cv2.INTER_AREA); c=im[h//2-400:h//2+400,w//2-600:w//2+600]
                cv2.imwrite(f'{OUT}/z_{d}_{k}_full.jpg',a,[1,95]); cv2.imwrite(f'{OUT}/z_{d}_{k}_crop.jpg',c,[1,95]); q=np.vstack([cv2.resize(a,(300,200)),cv2.resize(c,(300,200))]); cv2.putText(q,str(k),(8,30),0,1,(0,255,255),2); row.append(q); print(d,k,m.name,round(time.time()-t0),flush=True)
                if len(row)==6 or time.time()-t0>2400: break
    except Exception as e: print(repr(e)[:200])
    while len(row)<6: row.append(np.zeros((400,300,3),np.uint8))
    S.append(np.hstack(row))
cv2.imwrite(f'{OUT}/a_sheet.png',np.vstack(S)); print('P6REPORT13 done')
