import os, tempfile, copy
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    os.environ['ENERGY_LOG_DB']=str(Path(tmp)/'test.sqlite')
    from fastapi.testclient import TestClient
    from app import app, SCENARIOS
    with TestClient(app) as client:
        assert client.get('/').status_code==200
        assert client.get('/health').json()['status']=='ok'
        for name,case in SCENARIOS.items():
            r=client.post('/predict',json={'history':case['history']})
            assert r.status_code==200, r.text
            assert abs(r.json()['forecast_kw']-case['expected'])<1e-8
            print(name, r.json()['forecast_kw'])
        h=copy.deepcopy(SCENARIOS['Low demand']['history'])
        h[-1]['Global_active_power']=None
        assert client.post('/predict',json={'history':h}).status_code==422
        h=copy.deepcopy(SCENARIOS['Low demand']['history'])
        h[-1]['Global_active_power']=100
        assert client.post('/predict',json={'history':h}).status_code==422
        m=client.get('/monitor').json()
        assert (m['requests'],m['successes'],m['errors'])==(5,3,2),m
        print('8 checks passed (home, health, 3 forecasts, 2 rejected inputs, monitoring).')
