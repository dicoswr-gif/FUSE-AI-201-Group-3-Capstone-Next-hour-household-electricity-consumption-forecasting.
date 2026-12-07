
from pathlib import Path
from contextlib import contextmanager
import json, sqlite3, time, hashlib, os, math
from datetime import datetime, timezone
import pandas as pd, numpy as np, joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict
from threadpoolctl import threadpool_limits
from features import create_features

P=Path(__file__).resolve().parent
RUN=json.loads((P/'evidence/run.json').read_text())
FEATURES=RUN['features']; COLS=FEATURES[:7]; VERSION=RUN['model_version']
MODEL=joblib.load(P/'models/demo_v2.joblib')  # only load trusted bundled artifact
SCENARIOS=json.loads((P/'data/scenarios.json').read_text())
DB=Path(os.environ.get('ENERGY_LOG_DB','/tmp/group3_energy_requests.sqlite'))
app=FastAPI(title='Group 3 | Household electricity forecast',version='2.0')
@contextmanager
def db():
    c=sqlite3.connect(DB, timeout=10)
    try:
        c.execute('CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, utc TEXT, version TEXT, input_hash TEXT, origin TEXT, forecast REAL, latency_ms REAL, status INTEGER)')
        yield c
        c.commit()
    finally:
        c.close()
def log(status,start,origin=None,pred=None,digest=None):
    with db() as c:
        c.execute('INSERT INTO requests (utc,version,input_hash,origin,forecast,latency_ms,status) VALUES (?,?,?,?,?,?,?)',
        (datetime.now(timezone.utc).isoformat(),VERSION,digest,origin,pred,(time.perf_counter()-start)*1000,status))
class Payload(BaseModel):
    model_config=ConfigDict(extra='forbid')
    history:list[dict]
@app.middleware('http')
async def measure_errors(request,call_next):
    start=time.perf_counter()
    if request.url.path=='/predict':
        length=request.headers.get('content-length')
        if length is not None and (not length.isdigit() or int(length)>262144):
            log(413,start)
            return JSONResponse(status_code=413,content={'detail':'Request too large for educational demo.'})
    response=await call_next(request)
    if request.url.path=='/predict' and response.status_code>=400:
        log(response.status_code,start)
    return response

def validate(rows):
    if len(rows)!=169: raise ValueError('Provide exactly 169 consecutive completed hourly records.')
    required=set(COLS+['timestamp'])
    for row in rows:
        if set(row)!=required: raise ValueError('Each record must contain timestamp and exactly seven electrical fields.')
        for c in COLS:
            v=row[c]
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0:
                raise ValueError(f'{c} must be a finite non-negative number.')
        if not isinstance(row['timestamp'],str): raise ValueError('Timestamp must be a string.')
    frame=pd.DataFrame(rows)
    idx=pd.to_datetime(frame.pop('timestamp'),format='%Y-%m-%d %H:%M:%S',errors='raise')
    frame.index=pd.DatetimeIndex(idx)
    if not frame.index.equals(pd.date_range(frame.index[0],periods=169,freq='h')) or any(frame.index.minute) or any(frame.index.second):
        raise ValueError('Timestamps must be ordered, unique, consecutive and on the hour.')
    return frame[COLS].astype(float)
@app.get('/health')
def health():
    return {'status':'ok','model_version':VERSION,'run_id':RUN['run_id'],'features':len(FEATURES),'mode':'public educational historical replay'}
@app.get('/scenarios')
def scenarios():
    return {k:{'history':v['history'],'origin':v['origin']} for k,v in SCENARIOS.items()}
@app.post('/predict')
def predict(payload:Payload):
    start=time.perf_counter()
    try:
        frame=validate(payload.history)
        row=create_features(frame).iloc[[-1]][FEATURES]
        if not np.isfinite(row.to_numpy()).all(): raise ValueError('Derived features are incomplete.')
    except (ValueError,TypeError,OverflowError) as e:
        raise HTTPException(422,detail=str(e))
    # Public demo accepts only the three bundled UCI histories.
    # Validation still rejects malformed inputs; do not submit private meter data.
    if not any(payload.history == s['history'] for s in SCENARIOS.values()):
        raise HTTPException(422,detail='Public demo accepts only the bundled historical scenarios. No custom household data.')
    with threadpool_limits(limits=2):
        value=max(0.,float(MODEL.predict(row)[0]))
    if not math.isfinite(value): raise HTTPException(503,detail='Non-finite forecast; contact maintainer.')
    lo,hi=RUN['thresholds_kw']
    category='Borderline near high threshold' if abs(value-hi)<=.05 else ('Low' if value<lo else 'High' if value>=hi else 'Typical')
    outside=[c for c in COLS if ((frame[c]<RUN['training_ranges'][c][0])|(frame[c]>RUN['training_ranges'][c][1])).any()]
    warning='Outside observed training range: '+', '.join(outside) if outside else None
    origin=str(frame.index[-1]); digest=hashlib.sha256(json.dumps(payload.history,sort_keys=True).encode()).hexdigest()
    log(200,start,origin,value,digest)
    return {'origin_hour':origin,'target_hour':str(frame.index[-1]+pd.Timedelta(hours=1)), 'forecast_kw':value,'interpretation':category,'warning':warning,'model_version':VERSION,'input_sha256':digest,'latency_ms':(time.perf_counter()-start)*1000}
@app.get('/monitor')
def monitor():
    with db() as c:
        rows=c.execute('SELECT forecast,latency_ms,status FROM requests ORDER BY id').fetchall()
    good=[r for r in rows if r[2]==200]
    return {'mode':'educational demo traffic only; logs reset on restart','requests':len(rows),'successes':len(good),'errors':len(rows)-len(good),'error_rate':(len(rows)-len(good))/len(rows) if rows else 0,'p95_success_ms':float(np.percentile([r[1] for r in good],95)) if good else None,'mean_forecast_kw':float(np.mean([r[0] for r in good])) if good else None,'forecasts_kw':[r[0] for r in good],'historical_replay_metrics':RUN['test'],'drift':json.loads((P/'evidence/drift.json').read_text())}
@app.get('/',response_class=HTMLResponse)
def home():
    return (P/'index.html').read_text()
