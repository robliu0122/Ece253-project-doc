"""Shared local evaluation helpers; never overwrites the upstream repository.
The legacy score() uses Tesseract 5.5.4 for historical diagnostics only.
Final results use run_evaluation_534.py, which replaces score() with the 5.3.4 CLI.
ECE253_REPO and ECE253_TESSDATA optionally override the repository/model paths.
"""
from pathlib import Path
import os,sys,csv,json,hashlib,time,statistics,concurrent.futures,argparse
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPO=Path(os.environ.get('ECE253_REPO') or ROOT/'final-repo')
for p in [ROOT/'photo-edit-deps',ROOT/'rob-ocr-deps',ROOT/'review-report-core',HERE/'deps',REPO]:
    sys.path.insert(0,str(p))
os.environ['OMP_THREAD_LIMIT']='1'
import numpy as np,cv2,yaml
from PIL import Image
from harness.compute_cer import compute_cer,block_cers,normalize
from modules import deblur
import illumination_local as illumination
MODEL=Path(os.environ.get('ECE253_TESSDATA') or ROOT/'rob-ocr-retest/tessdata')
OUT=HERE/'evaluation'
OUT.mkdir(exist_ok=True)
cv2.setNumThreads(1)
SHA='7730d5280db0046fe9294310a0a707872cec5d94'
ALL=list(csv.DictReader((REPO/'data/capture_log.csv').open(encoding='utf-8')))
B_CFG=yaml.safe_load((REPO/'configs/deblur_frozen.yaml').read_text())
B={k:v for k,v in B_CFG['wiener'].items() if not k.startswith('dev_')}
B.update(gate_threshold=B_CFG['gate']['threshold'],gate_crop_fraction=B_CFG['gate']['crop_fraction'])
L_CFG=json.loads((HERE/'illumination_params.json').read_text())

def load(row):
    path=REPO/row['expected_filename']
    g=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if g is None: raise RuntimeError(str(path))
    h,w=g.shape;scale=2000/max(h,w)
    g=cv2.resize(g,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    return g.astype(np.float32)/255.

def score(im,ref):
    """Historical 5.5.4 diagnostic; the final 5.3.4 wrapper replaces this function."""
    import tesserocr
    u8=np.round(np.clip(im,0,1)*255).astype(np.uint8)
    with tesserocr.PyTessBaseAPI(path=str(MODEL),lang='eng',oem=1,psm=6) as api:
        api.SetVariable('preserve_interword_spaces','1')
        api.SetVariable('user_defined_dpi','300')
        api.SetImage(Image.fromarray(u8));api.SetSourceResolution(300)
        hyp=api.GetUTF8Text()
    vals={'cer':compute_cer(ref,hyp)}
    vals.update({'cer_'+k:v for k,v in block_cers(ref,hyp).items()})
    return vals,hyp

def write_record(row,name,im,settings,failed,phase,start):
    path=OUT/phase/row['photo_id']
    path.mkdir(parents=True,exist_ok=True)
    ref=(REPO/'data/page_text'/f"{row['doc_id']}.txt").read_text(encoding='utf-8')
    vals,hyp=score(im,ref)
    (path/(name+'.txt')).write_text(hyp,encoding='utf-8',newline='')
    # All measured outputs are kept; these are processed real camera images.
    cv2.imwrite(str(path/(name+'.png')),np.round(np.clip(im,0,1)*255).astype(np.uint8))
    rec={k:row[k] for k in ['photo_id','doc_id','split','angle_deg','light','focus','expected_filename']}
    rec.update(method=name,**vals,failed=bool(failed),settings=settings,seconds=time.perf_counter()-start,
               ocr_text=hyp,reference_characters=len(normalize(ref)))
    (path/(name+'.json')).write_text(json.dumps(rec,indent=2),encoding='utf-8')
    return rec

def cached(row,name,phase):
    p=OUT/phase/row['photo_id']/(name+'.json')
    return json.loads(p.read_text()) if p.exists() else None

def eval_one(row,methods,phase):
    g=load(row);r=[]
    for name,kind,params in methods:
        old=cached(row,name,phase)
        if old is not None:r.append(old);continue
        start=time.perf_counter()
        if kind=='raw':im,used,failed=g,{},False
        elif kind=='L':im,used,failed=illumination.apply(g,params)
        elif kind=='G':
            import geometry_local as geometry
            im,used,failed=geometry.apply(g,params)
        elif kind=='B':im,used,failed=deblur.apply(g,params)
        else:raise ValueError(kind)
        r.append(write_record(row,name,im,used,failed,phase,start))
    return r

def run_jobs(jobs,worker=eval_one,workers=4):
    records=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(worker,*j) for j in jobs]
        for i,f in enumerate(concurrent.futures.as_completed(fs),1):
            rr=f.result();records.extend(rr)
            print(json.dumps({'completed':i,'jobs':len(jobs),'photo':rr[0]['photo_id'],'rows':len(rr)}),flush=True)
    return records

def save_records(records,name):
    records.sort(key=lambda r:(r['photo_id'],r['method']))
    (OUT/(name+'.json')).write_text(json.dumps(records,indent=2),encoding='utf-8')
    fields=['photo_id','doc_id','split','angle_deg','light','focus','method','cer','cer_pt16','cer_pt12','cer_pt10','failed','seconds']
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(records)
    return records

def aggregate(records):
    result={}
    for name in sorted({r['method'] for r in records}):
        rows=[r for r in records if r['method']==name];docs=sorted({r['doc_id'] for r in rows})
        out={'n_docs':len(docs),'n_images':len(rows),'failures':sum(r['failed'] for r in rows)}
        for metric in ['cer','cer_pt16','cer_pt12','cer_pt10']:
            out[metric]=statistics.mean(statistics.median(r[metric] for r in rows if r['doc_id']==d) for d in docs)
        result[name]=out
    return result

def run_dev_L():
    rows=[r for r in ALL if r['split']=='dev' and r['angle_deg']=='0' and r['light']=='shadow' and r['focus']=='sharp']
    methods=[('raw','raw',{}),('Otsu','L',L_CFG['baseline_otsu']),('Sauvola','L',L_CFG['baseline_sauvola']),('Normalized_Sauvola','L',L_CFG['adapted'])]
    rec=save_records(run_jobs([(r,methods,'dev_L') for r in rows]),'dev_L')
    (OUT/'dev_L_summary.json').write_text(json.dumps(aggregate(rec),indent=2))
    return aggregate(rec)

def get_G():
    # Root writes exact predeclared candidates from geometry agent's API after review.
    return json.loads((HERE/'geometry_candidates.json').read_text())

def run_dev_G():
    rows=[r for r in ALL if r['split']=='dev' and r['angle_deg'] in ('20','40') and r['light']=='uniform' and r['focus']=='sharp']
    methods=[('raw','raw',{})]+[(k,'G',v) for k,v in get_G().items()]
    rec=save_records(run_jobs([(r,methods,'dev_G') for r in rows]),'dev_G')
    (OUT/'dev_G_summary.json').write_text(json.dumps(aggregate(rec),indent=2))
    return aggregate(rec)

def pipeline_photo(row,selection):
    import geometry_local as geometry
    g=load(row);r=[];b=None;gimages={}
    for use_b,use_g,use_l in [(0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1)]:
        name=''.join(k for flag,k in [(use_b,'B'),(use_g,'G'),(use_l,'L')] if flag) or 'raw'
        old=cached(row,name,'test_pipeline')
        if old is not None:r.append(old);continue
        start=time.perf_counter();im=g;meta={};failed=False
        if use_b:
            if b is None:b=deblur.apply(g,B)
            im,used,f=b;meta['B']=used;failed|=f
        if use_g:
            if use_b not in gimages:gimages[use_b]=geometry.apply(im,selection['G'])
            im,used,f=gimages[use_b];meta['G']=used;failed|=f
        if use_l:
            im,used,f=illumination.apply(im,selection['L']);meta['L']=used;failed|=f
        r.append(write_record(row,name,im,meta,failed,'test_pipeline',start))
    return r

def run_tests():
    selection=json.loads((HERE/'evaluation_selection.json').read_text())
    rows=[r for r in ALL if r['split']=='test']
    rec=save_records(run_jobs([(r,selection) for r in rows],pipeline_photo),'test_pipeline')
    subsets={
        'all_test':rec,
        'all_three':[r for r in rec if r['angle_deg'] in ('20','40') and r['light']=='shadow' and r['focus']=='defocus'],
        'G_isolated':[r for r in rec if r['angle_deg'] in ('20','40') and r['light']=='uniform' and r['focus']=='sharp'],
        'L_isolated':[r for r in rec if r['angle_deg']=='0' and r['light']=='shadow' and r['focus']=='sharp'],
        'B_isolated':[r for r in rec if r['angle_deg']=='0' and r['light']=='uniform' and r['focus']=='defocus'],
    }
    summary={k:aggregate(v) for k,v in subsets.items()}
    (OUT/'test_pipeline_summary.json').write_text(json.dumps(summary,indent=2))
    return summary

def run_comparisons():
    gs=get_G()
    jobs=[]
    for row in ALL:
        if row['split']!='test':continue
        methods=[]
        if row['angle_deg'] in ('20','40') and row['light']=='uniform' and row['focus']=='sharp':
            methods += [('raw','raw',{})]+[(k,'G',v) for k,v in gs.items()]
        if row['angle_deg']=='0' and row['light']=='shadow' and row['focus']=='sharp':
            methods += [('raw','raw',{}),('Otsu','L',L_CFG['baseline_otsu']),('Sauvola','L',L_CFG['baseline_sauvola']),('Normalized_Sauvola','L',L_CFG['adapted'])]
        if row['angle_deg']=='0' and row['light']=='uniform' and row['focus']=='defocus':
            base={k:v for k,v in B_CFG['wiener'].items() if not k.startswith('dev_')}
            plain=dict(base,boundary='periodic');plain.pop('pad_width',None);plain.pop('taper_width',None)
            disk={k:v for k,v in B_CFG['wiener_disk'].items() if not k.startswith('dev_')}
            rl={k:v for k,v in B_CFG['richardson_lucy'].items() if not k.startswith('dev_')}
            methods += [('raw','raw',{}),('Wiener_disk','B',disk),('Wiener_Gaussian_plain','B',plain),('Wiener_Gaussian_adapted','B',base),('Richardson_Lucy','B',rl)]
        if methods:jobs.append((row,methods,'test_comparisons'))
    rec=save_records(run_jobs(jobs),'test_comparisons')
    summary={}
    for kind,cond in [('G',lambda r:r['angle_deg'] in ('20','40')),('L',lambda r:r['light']=='shadow'),('B',lambda r:r['focus']=='defocus')]:
        summary[kind]=aggregate([r for r in rec if cond(r)])
    (OUT/'test_comparisons_summary.json').write_text(json.dumps(summary,indent=2))
    return summary

def metadata():
    import tesserocr
    obj={'repository_sha':SHA,'engine':tesserocr.tesseract_version(),'ocr_oem':1,'ocr_psm':6,'dpi':300,'preserve_interword_spaces':1,'long_edge':2000,'model_sha256':hashlib.sha256((MODEL/'eng.traineddata').read_bytes()).hexdigest(),
         'reference':'Repository full-page text with block_cers alignment; full page also reported.',
         'aggregation':'median within document, then unweighted mean across documents',
         'scope':'Fresh local integration check. Not upstream repository saved numbers. No team approval or GitHub merge claimed.',
         'data':'Cropped upright real captures from repository. No synthetic degradation used.'}
    (OUT/'metadata.json').write_text(json.dumps(obj,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['dev_L','dev_G','test','comparisons']);args=a.parse_args()
    metadata()
    val={'dev_L':run_dev_L,'dev_G':run_dev_G,'test':run_tests,'comparisons':run_comparisons}[args.phase]()
    print(json.dumps(val),flush=True)

