import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
ART = ROOT/'artifacts'
OUT = ROOT/'evidence'
OUT.mkdir(exist_ok=True)

# Request a prediction from the running Flask application.
def predict(base, path):
    with path.open('rb') as f:
        r = requests.post(base+'/api/predict', files={'file':(path.name,f)},timeout=120)
    r.raise_for_status()
    return r.json()

# Save tabular evidence.
def save_csv(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

# Run the three notebook comparisons, external uploads and invalid inputs.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:5000')
    parser.add_argument('--inputs',type=Path,default=ROOT/'unseen_inputs')
    parser.add_argument('--no-screenshots',action='store_true')
    args = parser.parse_args()
    base = args.url.rstrip('/')
    genres = json.loads((ART/'labels.json').read_text())
    with (ART/'notebook_parity.csv').open(newline='',encoding='utf-8') as f:
        references = list(csv.DictReader(f))
    assert len(references)==3
    parity, detail = [], []
    for ref in references:
        path = ART/'parity_inputs'/ref['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['input_sha256']
        result = predict(base,path)
        errors = [abs(float(ref[g])-result['probabilities'][g]) for g in genres]
        passed = max(errors)<=0.0005 and ref['notebook_prediction']==result['genre']
        parity.append({'file':path.name,'actual_genre':ref['actual_genre'],'notebook_prediction':ref['notebook_prediction'],
                       'app_prediction':result['genre'],'notebook_confidence':ref['notebook_confidence'],
                       'app_confidence':result['confidence'],'max_absolute_probability_difference':max(errors),
                       'three_decimal_values_identical':all(f"{float(ref[g]):.3f}"==f"{result['probabilities'][g]:.3f}" for g in genres),
                       'status':'PASS' if passed else 'FAIL'})
        for genre,error in zip(genres,errors):
            detail.append({'file':path.name,'genre':genre,'notebook_probability':ref[genre],
                           'app_probability':result['probabilities'][genre],'absolute_difference':error})
    save_csv('parity_check.csv',parity); save_csv('parity_probabilities.csv',detail)
    unseen = sorted(p for p in args.inputs.iterdir() if p.suffix.lower() in ('.wav','.mp3','.flac','.ogg'))
    if len(unseen)<3:
        raise ValueError('At least three unseen audio files are required.')
    rows=[]
    for path in unseen:
        r=predict(base,path)
        rows.append({'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'predicted_genre':r['genre'],
                     'confidence':r['confidence'],'windows':r['windows'],'cpu_ms':r['cpu_ms'],**r['probabilities']})
    save_csv('unseen_predictions.csv',rows)
    invalid=[]
    for name, data in [('invalid.txt',b'not audio'),('empty.wav',b''),('corrupt.wav',b'invalid audio')]:
        r=requests.post(base+'/api/predict',files={'file':(name,data)},timeout=30)
        invalid.append({'file':name,'status_code':r.status_code,'message':r.json().get('error',''),
                        'status':'PASS' if r.status_code==400 and r.json().get('error') else 'FAIL'})
    save_csv('invalid_inputs.csv',invalid)
    # Warm up once, then measure five complete CPU predictions.
    predict(base,unseen[0])
    times=[predict(base,unseen[0])['cpu_ms'] for _ in range(5)]
    timing={'file':unseen[0].name,'device':'CPU','client_platform':platform.platform(),'client_processor':platform.processor(),
            'scope':'server decoding, resampling, log-mel, pooling, normalisation, CNN and aggregation; excludes HTTP and model loading',
            'runs_ms':times,'first_measured_ms':times[0],'median_ms':float(np.median(times))}
    (OUT/'cpu_timing.json').write_text(json.dumps(timing,indent=2))
    # Capture the actual browser interface and results.
    if not args.no_screenshots:
        with sync_playwright() as p:
            browser=p.chromium.launch(headless=True)
            page=browser.new_page(viewport={'width':1100,'height':950})
            page.goto(base); page.screenshot(path=str(OUT/'01_input_interface.png'),full_page=True)
            for i,ref in enumerate(references,1):
                page.goto(base); page.locator('#file').set_input_files(str(ART/'parity_inputs'/ref['file']))
                page.get_by_role('button',name='Predict genre').click(); page.locator('#result').wait_for()
                page.screenshot(path=str(OUT/f'01_parity_{i:02d}.png'),full_page=True)
            for i,path in enumerate(unseen,1):
                page.goto(base); page.locator('#file').set_input_files(str(path)); page.get_by_role('button',name='Predict genre').click()
                page.locator('#result').wait_for(); page.screenshot(path=str(OUT/f'02_unseen_{i:02d}.png'),full_page=True)
            page.goto(base); page.locator('#file').set_input_files({'name':'invalid.txt','mimeType':'text/plain','buffer':b'not audio'})
            page.get_by_role('button',name='Predict genre').click(); page.get_by_role('alert').wait_for()
            page.screenshot(path=str(OUT/'03_invalid_input.png'),full_page=True)
            browser.close()
    summary={'parity_passed':sum(r['status']=='PASS' for r in parity),'parity_total':len(parity),
             'invalid_passed':sum(r['status']=='PASS' for r in invalid),'invalid_total':len(invalid),
             'unseen_count':len(rows),'median_cpu_ms':timing['median_ms']}
    (OUT/'test_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    if summary['parity_passed']!=3 or summary['invalid_passed']!=3:
        raise SystemExit(1)

if __name__=='__main__':
    main()
