"""Crop actual primary-paper content; record PDF page, bounds and caption."""
from pathlib import Path
import fitz,json,re,argparse
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]; CACHE=ROOT.parent/'v2-paper-cache'
p=argparse.ArgumentParser();p.add_argument('--track');p.add_argument('--ids');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
items=sum([json.loads((ROOT/f'content/{t}/catalogue.json').read_text()) for t in ['cvv2','nlpv2']],[])
if a.ids:items=[i for i in items if i['id'] in a.ids.split(',')]
if a.track:items=[i for i in items if i['track']==a.track]
if a.limit:items=items[:a.limit]
OUT=ROOT/'docs/assets/papers-v2';OUT.mkdir(parents=True,exist_ok=True)
manifest=ROOT/'research/v2/figures.json';allfig=json.loads(manifest.read_text()) if manifest.exists() else {}
# Figure numbers reviewed for these papers. Others are selected by method-caption priority.
choices={'cvv2-001':1,'cvv2-002':2,'cvv2-003':1,'cvv2-004':1,'cvv2-005':3,'cvv2-006':3,'cvv2-007':3,'cvv2-008':1,'cvv2-009':1,'cvv2-010':1}
choices.update({'cvv2-093':5,'nlpv2-024':2,'cvv2-039':4,'cvv2-012':1,'cvv2-024':3,'cvv2-028':1,'cvv2-031':2,'cvv2-048':2,'cvv2-061':2,'cvv2-063':2,'cvv2-064':3,'cvv2-067':2,'cvv2-069':4,'cvv2-071':2,'cvv2-074':3,'cvv2-075':2,'cvv2-076':2,'cvv2-088':3,'cvv2-092':2,'cvv2-096':2,'cvv2-099':3,'cvv2-100':2,'nlpv2-001':2,'nlpv2-002':1,'nlpv2-003':2,'nlpv2-008':2,'nlpv2-010':3,'nlpv2-019':4,'nlpv2-021':3,'nlpv2-030':1,'nlpv2-031':3,'nlpv2-041':3,'nlpv2-047':2,'nlpv2-055':3,'nlpv2-070':2,'nlpv2-074':2,'nlpv2-091':2})

for item in items:
 path=CACHE/(item['id']+'.pdf')
 if not path.exists():continue
 doc=fitz.open(path);candidates=[]
 for pn,page in enumerate(doc):
  if pn>=min(len(doc),14):break
  for b in page.get_text('blocks'):
   text=b[4].strip();m=re.match(r'^(?:Figure|Fig\.)\s*(\d+)[.:]',text,re.I)
   if not m and item['id'] in ['cvv2-093','nlpv2-024']:m=re.match(r'^(?:Figure|Fig\.?)\s*(\d+)\s',text,re.I)
   if m:
    num=int(m[1]);score=1000*(num==choices.get(item['id'])) if item['id'] in choices else 0
    if item['id'] not in choices:
     score+=sum(3 for w in ['architecture','overview','framework','pipeline','schematic','illustration'] if w in text.lower())
     score+=max(0,4-num)
    candidates.append((score,-pn,-num,pn,b))
 if candidates:
  _,_,_,pn,caption=max(candidates,key=lambda x:x[:3]);page=doc[pn]
  cap=fitz.Rect(caption[:4]);text=caption[4].strip();mid=page.rect.width/2
  full=cap.width>page.rect.width*.58 or cap.x0<mid-30 and cap.x1>mid+30
  left,right=(45,page.rect.width-35) if full else (max(40,cap.x0-10),min(page.rect.width-35,cap.x1+10))
  lower=max(35,cap.y0-400)
  # End of preceding prose/caption establishes a safe lower bound for the figure.
  for b in page.get_text('blocks'):
   br=fitz.Rect(b[:4]);words=b[4].split()
   overlap=min(br.x1,right)-max(br.x0,left)
   if br.y1<cap.y0-15 and overlap>min(br.width,right-left)*.4:
    if (len(words)>55 and br.height>30) or re.match(r'^(Figure|Fig\.)\s*\d',b[4].strip()):lower=max(lower,br.y1+5)
  rects=[]
  for d in page.get_drawings():
   rr=d['rect']
   if rr.y0>=lower-8 and rr.y1<=cap.y0+8 and rr.x1>left and rr.x0<right and rr.height<page.rect.height*.8 and not (rr.height<1 and rr.width>page.rect.width*.6):rects.append(rr)
  for info in page.get_image_info():
   rr=fitz.Rect(info['bbox'])
   if rr.y0>=lower-8 and rr.y1<=cap.y0+10 and rr.x1>left and rr.x0<right:rects.append(rr)
  top=min((r.y0 for r in rects),default=max(lower,cap.y0-205))
  # Include short diagram labels that lie above the first vector primitive.
  for b in page.get_text('blocks'):
   br=fitz.Rect(b[:4])
   if br.y0>=lower and br.y1>=top-6 and br.y1<=cap.y0 and br.x1>left and br.x0<right and len(b[4].split())<55:top=min(top,br.y0)
  if cap.y0-top<35:top=max(35,cap.y0-220)
  clip=fitz.Rect(left,max(25,top-8),right,cap.y0-3)
  kind='paper-figure';label=re.match(r'^(?:Figure|Fig\.)\s*\d+',text,re.I)[0]
 else:
  # Not every paper contains a drawing; explicitly use a method/equation excerpt.
  pn=min(2,len(doc)-1);page=doc[pn];text='Trích đoạn phương pháp/toán học; paper không có caption Figure trong phần chính.'
  clip=fitz.Rect(30,65,page.rect.width-30,min(page.rect.height-45,435));kind='method-excerpt';label='Method excerpt'
 manual={
 'cvv2-093':(7,(45,50,550,300),'Fig. 5','paper-figure'),
 'nlpv2-092':(1,(70,60,530,216),'Table 1','paper-table'),
 'nlpv2-037':(2,(305,60,532,121),'Table 3','paper-table'),
 'cvv2-092':(1,(40,78,560,235),'Fig. 2','paper-figure'),
 'cvv2-063':(2,(306,574,548,681),'Figure 2','paper-figure'),
 'nlpv2-001':(2,(106,78,510,242),'Figure 2','paper-figure'),
 'nlpv2-022':(3,(316,79,565,249),'Table 2','paper-table'),
 'nlpv2-065':(1,(306,153,528,333),'Figure 1','paper-figure'),
 }
 if item['id'] in manual:
  pn,rect,label,kind=manual[item['id']];page=doc[pn];clip=fitz.Rect(rect)
 zoom=min(2.1,1500/max(clip.width,1))
 pix=page.get_pixmap(matrix=fitz.Matrix(zoom,zoom),clip=clip,alpha=False)
 im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
 # Tight white-space trim only; preserve every nonwhite component of the crop.
 from PIL import ImageChops
 box=ImageChops.difference(im,Image.new('RGB',im.size,'white')).convert('L').point(lambda x:255 if x>22 else 0).getbbox()
 if box:
  box=(max(0,box[0]-10),max(0,box[1]-10),min(im.width,box[2]+10),min(im.height,box[3]+10));im=im.crop(box)
 name=item['id']+'.webp';im.save(OUT/name,'WEBP',quality=91,method=6)
 allfig[item['id']]=dict(file='docs/assets/papers-v2/'+name,source_pdf=item['pdf'],page=pn+1,figure=label,kind=kind,crop_pdf_points=[round(v,2) for v in clip],width=im.width,height=im.height,attribution='Hình/đoạn trích của tác giả paper; nguồn và trang được ghi kèm. Vùng cắt để đọc và bình luận cơ chế; không vẽ lại thành kết quả mới.')
 print(item['id'],pn+1,label,im.size,flush=True)
manifest.write_text(json.dumps(allfig,ensure_ascii=False,indent=2)+'\n')
# Contact sheets are scratch review artifacts, never substitutes for inline figures.
for offset in range(0,len(items),20):
 subset=[i for i in items[offset:offset+20] if i['id'] in allfig]
 if not subset:continue
 sheet=Image.new('RGB',(1400,((len(subset)+3)//4)*225),'#e8edf4');draw=ImageDraw.Draw(sheet)
 for j,i in enumerate(subset):
  f=allfig[i['id']];im=Image.open(ROOT/f['file']);im.thumbnail((330,190))
  x=(j%4)*350+10;y=(j//4)*225+25;sheet.paste(im,(x,y));draw.text((x,y-19),i['id']+' '+f['figure']+' p'+str(f['page']),fill='black')
 sheet.save(CACHE/f'contact-{a.track or "all"}-{offset:03d}.jpg')
