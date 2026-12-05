"""Self-contained offline HTML results dashboard; no web server required."""
import html
from pathlib import Path

import pandas as pd

from src.core import load_json


def report(artifact, output):
    artifact,output=Path(artifact),Path(output)
    m=load_json(artifact/'manifest.json')
    esc=lambda x:html.escape(str(x))  # noqa: E731
    def table(headers,rows):
        return '<table><thead><tr>'+''.join(f'<th>{esc(x)}</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{esc(x)}</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
    def optional(name):
        p=output/name
        return load_json(p) if p.exists() else {'status':'NOT RUN'}
    test=pd.read_csv(artifact/'test_predictions.csv')
    lo=min(test.actual.min(),test.prediction.min()); hi=max(test.actual.max(),test.prediction.max()); span=max(hi-lo,1)
    def line(col):
        return ' '.join(f'{45+i*820/max(1,len(test)-1):.1f},{220-(v-lo)*180/span:.1f}' for i,v in enumerate(test[col]))
    chart=f'<svg viewBox="0 0 900 265" role="img" aria-label="Actual versus predicted test counts"><path d="M45 30 V220 H865" stroke="#9ca3af" fill="none"/><text x="45" y="23">{hi:,.0f}</text><text x="45" y="239">{lo:,.0f}</text><polyline points="{line("actual")}" fill="none" stroke="#1d4ed8" stroke-width="1.5"/><polyline points="{line("prediction")}" fill="none" stroke="#0f766e" stroke-width="1.5"/><text x="45" y="260">{esc(test.date.iloc[0])}</text><text x="865" y="260" text-anchor="end">{esc(test.date.iloc[-1])}</text></svg>'
    runs=table(['Experiment','Train MAE','Validation MAE','Selected'],[(r['name'],f'{r["training"]["mae"]:,.1f}',f'{r["validation"]["mae"]:,.1f}',r['name']==m['selected']) for r in m['runs']])
    splits=table(['Split','From','To','Rows'],[(k,v['start'],v['end'],v['rows']) for k,v in m['splits'].items()])
    slices=table(['Slice','Rows','MAE'],[(k,v['rows'],f'{v["mae"]:,.1f}') for k,v in m['slices'].items()])
    leak=optional('leakage.json')
    monitors=[('Unmodified input',optional('monitor_normal.json')),('Injected drift',optional('monitor_drift.json')),('Invalid input',optional('monitor_invalid.json')),('Delayed labels',optional('monitor_labels.json'))]
    monitor_html=''.join(f'<h3>{esc(title)} — {esc(d.get("status"))}</h3><pre>{esc(d)}</pre>' for title,d in monitors)
    forecasts=''
    if (output/'predictions.csv').exists():
        pred=pd.read_csv(output/'predictions.csv').head(8)
        forecasts=table(['Forecast date','Last available source date','Predicted count','Version'],[(r.forecast_date,r.latest_feature_date,f'{r.predicted_trips:,.0f}',r.model_version) for r in pred.itertuples()])
    title='SYNTHETIC SOFTWARE VERIFICATION — NOT TORONTO RESULTS' if m['data_kind']=='synthetic' else 'Official dataset run — provenance declared by operator'
    doc=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Toronto Ride-Hailing MLOps</title><style>body{{font:16px system-ui;background:#f1f5f9;color:#142539;margin:0}}main{{max-width:1050px;margin:auto;padding:32px}}header{{background:#17324d;color:white;padding:26px;border-radius:12px}}section{{background:white;border-radius:12px;padding:22px;margin:20px 0}}h1,h2,h3{{margin-top:0}}h2{{color:#0f766e}}table{{border-collapse:collapse;width:100%}}th,td{{padding:10px;border-bottom:1px solid #dbe4eb;text-align:left}}th{{background:#edf4f7}}.stats{{display:flex;gap:18px;flex-wrap:wrap}}.stats div{{background:#e8f3f2;padding:16px;border-radius:8px;flex:1}}.stats strong{{display:block;font-size:27px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:14px;border-radius:8px}}svg{{width:100%;font-size:12px}}.warn{{color:#fcd34d;font-weight:bold}}</style><main><header><div>DTI 6302 · END-TO-END MLOPS</div><h1>Toronto ride-hailing forecasting</h1><p class="warn">{esc(title)}</p><p>Version {esc(m['version'])} | Backend {esc(m['backend'])} | Simulated reporting delay: {m['delay_days']} days</p></header><section><h2>1. Data and chronological split</h2>{splits}<pre>{esc(m.get('data_quality', 'Not recorded in older run'))}</pre><p>Model selection information available as of {esc(m['model_ready_date'])} under the assumed release delay. The latest revised data snapshot is not archived publication history.</p></section><section><h2>2. Leakage verification</h2><pre>{esc(leak)}</pre><p>Future information is deliberately changed; a frozen model prediction must not change. The unsafe rolling feature serves as a positive control.</p></section><section><h2>3. Experiments and final test</h2>{runs}<div class="stats"><div>Selected<strong>{esc(m['selected'])}</strong></div><div>Test MAE<strong>{m['test']['mae']:,.0f}</strong>trips/day</div><div>Test RMSE<strong>{m['test']['rmse']:,.0f}</strong>trips/day</div></div><p><span style="color:#1d4ed8">● Actual</span> &nbsp; <span style="color:#0f766e">● Forecast</span></p>{chart}{slices}</section><section><h2>4. Independent batch inference</h2>{forecasts or 'Not run'}</section><section><h2>5. Monitoring and incident response</h2>{monitor_html}</section><section><h2>6. Traceability and limitations</h2><p>Dataset SHA-256: {esc(m['data_sha256'])}</p><p>Three tracked experiment records, model files, scaler parameters, selection record, and test prediction CSV are in the run directory. Test metrics are reported for the validation-selected model only. Public reporting delay is simulated; data drift thresholds are heuristic, and trip counts do not capture unfulfilled demand. Synthetic results cannot be used as real-world evidence.</p></section></main></html>'''
    (output/'dashboard.html').write_text(doc,encoding='utf-8')
    print('Dashboard:',output/'dashboard.html')
