"""Final evaluation wrapper using the frozen Tesseract 5.3.4 CLI settings.
ECE253_TESSERACT optionally overrides the CLI executable; ECE253_REPO and
ECE253_TESSDATA override the paths provided by the shared evaluation helpers.
The historical 5.5.4 Python scoring dependency is not loaded by this wrapper.
Startup metadata validates ocr_frozen_534.yaml, the CLI version and model hash.
"""
from pathlib import Path
import os,json,subprocess,hashlib,argparse
import run_evaluation as base
HERE=Path(__file__).resolve().parent
base.OUT=HERE/'evaluation_534'
base.OUT.mkdir(exist_ok=True)
EXE=Path(os.environ.get('ECE253_TESSERACT') or HERE/'ocr534/Library/bin/tesseract.exe')
ENV=dict(os.environ)
ENV['PATH']=str(EXE.parent)+os.pathsep+str(HERE/'ocr534')+os.pathsep+ENV.get('PATH','')
ENV['OMP_THREAD_LIMIT']='1'
FLAGS=['--tessdata-dir',str(base.MODEL),'-l','eng','--oem','1','--psm','6','--dpi','300','-c','preserve_interword_spaces=1']

def engine_version():
    p=subprocess.run([str(EXE),'--version'],env=ENV,capture_output=True,check=True)
    text=(p.stdout+p.stderr).decode('utf-8',errors='replace')
    if text.splitlines()[0].strip()!='tesseract 5.3.4':
        raise RuntimeError('Unexpected OCR engine: '+text)
    return text

def validate_frozen_protocol():
    """Fail before evaluation if the frozen protocol or installed model differs."""
    config_path=HERE/'ocr_frozen_534.yaml'
    try:
        config=base.yaml.safe_load(config_path.read_text(encoding='utf-8'))
    except (OSError,base.yaml.YAMLError) as exc:
        raise RuntimeError(f'Cannot read frozen OCR configuration {config_path}: {exc}') from exc
    expected={
        'status':'FROZEN_FOR_LOCAL_FINAL_EVALUATION',
        'frozen':True,
        'tesseract.required_version':'5.3.4',
        'tesseract.lang':'eng',
        'tesseract.model_family':'tessdata_fast',
        'tesseract.model_bytes':4113088,
        'tesseract.model_sha256':'7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2',
        'tesseract.oem':1,
        'tesseract.psm':6,
        'tesseract.dpi':300,
        'tesseract.preserve_interword_spaces':1,
        'tesseract.cli_flags':'-l eng --oem 1 --psm 6 --dpi 300 -c preserve_interword_spaces=1',
        'preprocessing.color_mode':'grayscale',
        'preprocessing.long_edge_px':2000,
        'preprocessing.resize_policy':'preserve_aspect_ratio',
        'preprocessing.downsampling':'OpenCV INTER_AREA',
        'preprocessing.upsampling':'OpenCV INTER_CUBIC on uint8',
        'preprocessing.dtype':'float32',
        'preprocessing.intensity_range':[0.0,1.0],
        'cer_metric.formula':'(S + D + I) / N',
        'cer_metric.distance':'character_levenshtein',
        'cer_metric.preserve_case':True,
        'cer_metric.preserve_punctuation':True,
        'cer_metric.whitespace_normalization':'collapse runs and strip ends',
        'cer_metric.empty_output_policy':'CER_1.0',
        'cer_metric.aggregation':'median within document, then unweighted mean across documents',
        'cer_metric.headline':'16 pt block CER from one full-page alignment',
        'cer_metric.also_report':'full_page_CER',
    }
    for key,wanted in expected.items():
        actual=config
        for part in key.split('.'):
            actual=actual.get(part) if isinstance(actual,dict) else None
        matches=(actual is wanted) if isinstance(wanted,bool) else (actual==wanted)
        if not matches:
            raise RuntimeError(f'Frozen OCR protocol mismatch at {key}: expected {wanted!r}, found {actual!r}')
    wanted_flags=['--tessdata-dir',str(base.MODEL),'-l','eng','--oem','1','--psm','6','--dpi','300','-c','preserve_interword_spaces=1']
    if FLAGS!=wanted_flags:
        raise RuntimeError(f'OCR CLI flags differ from the frozen protocol: {FLAGS!r}')
    if base.normalize(' \tA,\n b! ')!='A, b!' or base.compute_cer('A','a')!=1.0 or base.compute_cer('A.','A')!=0.5 or base.compute_cer('sample','')!=1.0:
        raise RuntimeError('Loaded CER implementation differs from frozen case/punctuation/whitespace/empty-output rules')
    engine=engine_version()
    model_path=base.MODEL/'eng.traineddata'
    try:
        model_bytes=model_path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f'Cannot read frozen English OCR model {model_path}: {exc}') from exc
    model_sha256=hashlib.sha256(model_bytes).hexdigest()
    if len(model_bytes)!=expected['tesseract.model_bytes'] or model_sha256!=expected['tesseract.model_sha256']:
        raise RuntimeError(f'OCR model differs from the frozen protocol: {model_path}; bytes={len(model_bytes)}, sha256={model_sha256}')
    return {'engine':engine,'model_sha256':model_sha256,'model_bytes':len(model_bytes)}

def score534(im,ref):
    u8=base.np.round(base.np.clip(im,0,1)*255).astype(base.np.uint8)
    ok,b=base.cv2.imencode('.png',u8)
    if not ok:raise RuntimeError('Cannot encode OCR input')
    p=subprocess.run([str(EXE),'stdin','stdout',*FLAGS],input=b.tobytes(),env=ENV,capture_output=True,check=True)
    hyp=p.stdout.decode('utf-8',errors='replace')
    vals={'cer':base.compute_cer(ref,hyp)}
    vals.update({'cer_'+k:v for k,v in base.block_cers(ref,hyp).items()})
    return vals,hyp
base.score=score534

def metadata():
    validated=validate_frozen_protocol()
    obj={'repository_sha':base.SHA,'engine':validated['engine'],'ocr_oem':1,'ocr_psm':6,'dpi':300,'preserve_interword_spaces':1,'long_edge':2000,
         'language':'eng','model_family':'tessdata_fast','model_sha256':validated['model_sha256'],
         'model_bytes':validated['model_bytes'],
         'reference':'Repository full-page text with block_cers alignment; full page also reported.',
         'aggregation':'median within document, then unweighted mean across documents',
         'normalization':'Collapse whitespace/newlines; strip; preserve case and punctuation; empty hypothesis CER=1.',
         'scope':'Fresh local integration run using the exact OCR engine version and flags requested by user. Repository files unchanged.',
         'data':'Cropped upright real captures. No synthetic degradation used.',
         'diagnostic_5554_excluded':True,
         'cli_flags':'-l eng --oem 1 --psm 6 --dpi 300 -c preserve_interword_spaces=1'}
    (base.OUT/'metadata.json').write_text(json.dumps(obj,indent=2),encoding='utf-8')
    return obj

def run_tests():
    selection=json.loads((HERE/'evaluation_selection_534.json').read_text())
    rows=[r for r in base.ALL if r['split']=='test']
    rec=base.save_records(base.run_jobs([(r,selection) for r in rows],base.pipeline_photo),'test_pipeline')
    subsets={'all_test':rec,
      'all_three':[r for r in rec if r['angle_deg'] in ('20','40') and r['light']=='shadow' and r['focus']=='defocus'],
      'G_isolated':[r for r in rec if r['angle_deg'] in ('20','40') and r['light']=='uniform' and r['focus']=='sharp'],
      'L_isolated':[r for r in rec if r['angle_deg']=='0' and r['light']=='shadow' and r['focus']=='sharp'],
      'B_isolated':[r for r in rec if r['angle_deg']=='0' and r['light']=='uniform' and r['focus']=='defocus']}
    summary={k:base.aggregate(v) for k,v in subsets.items()}
    (base.OUT/'test_pipeline_summary.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['version','sample','dev_L','dev_G','test','comparisons'])
    a=p.parse_args();m=metadata()
    if a.phase=='version':print(json.dumps(m))
    elif a.phase=='sample':
        row=next(r for r in base.ALL if r['photo_id']=='D03_a0_uniform_blur')
        ref=(base.REPO/'data/page_text/D03.txt').read_text()
        vals,hyp=score534(base.load(row),ref)
        print(json.dumps({'photo':row['photo_id'],'scores':vals,'text_start':hyp[:120]}))
    else:
        value={'dev_L':base.run_dev_L,'dev_G':base.run_dev_G,'test':run_tests,'comparisons':base.run_comparisons}[a.phase]()
        print(json.dumps(value),flush=True)

