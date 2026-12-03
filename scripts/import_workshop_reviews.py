"""Import an explicitly supplied review bundle; normal site builds are fully offline."""
from pathlib import Path
import argparse,json,shutil
from site_navigation import WORKSHOPS

def main():
 ap=argparse.ArgumentParser();ap.add_argument('bundle',type=Path);args=ap.parse_args()
 root=Path(__file__).resolve().parents[1];base=root/'content/workshops';base.mkdir(exist_ok=True)
 srcs=sorted((args.bundle/'content').glob('0*.json'))
 if len(srcs)!=len(WORKSHOPS):raise ValueError('Expected exactly eight workshop reviews')
 catalogue=[]
 for (slug,label,title),source in zip(WORKSHOPS,srcs):
  d=json.loads(source.read_text());dest=base/slug;dest.mkdir(exist_ok=True);(dest/'figures').mkdir(exist_ok=True)
  def asset(path):
   target=dest/'figures'/Path(path).name;shutil.copyfile(args.bundle/path,target);return 'figures/'+target.name
  for t in d['topics']:
   if t.get('figure'):t['figure']=asset(t['figure'])
  for pg in d['intro']+d.get('extra',[]):
   for item in pg['items']:
    if item[0]=='fig':item[1]=asset(item[1])
  shutil.copyfile(args.bundle/'output'/d['filename'],dest/d['filename'])
  (dest/'review.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
  catalogue.append({'slug':slug,'label':label,'title':title,'topics':len(d['topics']),'pdf':d['filename']})
 for name in ['Vision_8_Workshops_Complete_Review_VI.pdf','00_Vision_Workshops_Reading_Map_VI.pdf','Vision_8_Workshops_Sources.csv','Vision_8_Workshops_Topics.csv']:
  shutil.copyfile(args.bundle/'output'/name,base/name)
 (base/'catalogue.json').write_text(json.dumps(catalogue,ensure_ascii=False,indent=2)+'\n')
 print(f'Imported {len(catalogue)} workshops / {sum(x["topics"] for x in catalogue)} sections')
if __name__=='__main__':main()
