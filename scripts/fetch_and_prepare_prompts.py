#!/usr/bin/env python3
"""Download the three EXISTING public prompt JSON files, then produce a filename-indexed
train index required by the originally released GTDataset implementation. Standard library only.
This does not generate prompts or alter prompt text; it only indexes fixed prompts.
"""
import argparse, json, hashlib, urllib.request, shutil
from pathlib import Path

REPO='https://raw.githubusercontent.com/xinyu0833-bit/Visible-evidence-guided/main/'
SPECS={'DUNHUANG_train_prompts.json':500,'DUNHUANG_test_prompts.json':100,
       'MuralDH_test_prompts.json':201}

def sha(data):return hashlib.sha256(data).hexdigest()

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--local-dir',type=Path,default=None,
                    help='Use manually downloaded original JSONs instead of accessing the internet')
    args=ap.parse_args()
    repo=Path(__file__).resolve().parents[1]
    out=repo/'prompts';out.mkdir(parents=True,exist_ok=True)
    raw={}
    for filename,expected in SPECS.items():
        if args.local_dir:
            src=args.local_dir/filename
            if not src.is_file():raise SystemExit('Missing original prompt file: '+str(src))
            data=src.read_bytes()
        else:
            url=REPO+filename
            req=urllib.request.Request(url,headers={'User-Agent':'Visible-evidence-guided-repro/1.0'})
            try:
                with urllib.request.urlopen(req,timeout=45) as response:
                    data=response.read()
            except Exception as exc:
                raise SystemExit('Download unavailable for '+filename+': '+str(exc)+
                    '\nDownload this URL in your browser and rerun with --local-dir: '+url)
        parsed=json.loads(data.decode('utf-8-sig'))
        if not isinstance(parsed,dict) or len(parsed)!=expected:
            raise SystemExit(filename+' must have '+str(expected)+' records, got '+str(len(parsed)))
        for k,v in parsed.items():
            if not isinstance(v,dict) or not str(v.get('final_prompt','')).strip():
                raise SystemExit(filename+' missing final_prompt at '+str(k))
        (out/filename).write_bytes(data)
        raw[filename]=parsed
        print('OK',filename,len(parsed),'SHA256',sha(data))
    # Required because GT_dataset indexes by basename such as "001.jpg" rather than "001".
    flat={}
    for image_id,info in raw['DUNHUANG_train_prompts.json'].items():
        image_id=str(image_id).strip()
        text=str(info['final_prompt'])
        flat[image_id]=text
        for suffix in ('.jpg','.jpeg','.png','.bmp'):
            flat[image_id+suffix]=text
    prepared=out/'DUNHUANG_train_prompts_for_loader.json'
    prepared.write_text(json.dumps(flat,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('OK training loader index',len(flat),'entries; prompt text unchanged')
    print('Now edit local data/weight paths in options YAML and run train/test.')

if __name__=='__main__':run()
