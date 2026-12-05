"""Local, browser-based live demo of the existing forecasting pipeline."""
import argparse
import contextlib
import io
import json
import sys
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd

from src.core import daily, gap_summary, load_json, sha
from src.demo import run
from src.predict import predict


class Demo:
    def __init__(self, data, historical, delayed, output):
        self.data = Path(data)
        self.artifacts = {'historical': Path(historical), 'delayed': Path(delayed)}
        self.output = Path(output) / uuid.uuid4().hex[:10]
        self.output.mkdir(parents=True, exist_ok=True)

    def artifact(self, scenario):
        if scenario not in self.artifacts:
            raise ValueError('Unknown scenario')
        return self.artifacts[scenario]

    def state(self, scenario):
        artifact = self.artifact(scenario)
        m = load_json(artifact / 'manifest.json')
        if sha(self.data) != m['data_sha256']:
            raise ValueError('CSV hash differs from training data. Use the original training snapshot.')
        for name, digest in load_json(artifact / 'artifact_hashes.json').items():
            if sha(artifact / name) != digest:
                raise ValueError(f'Artifact integrity mismatch: {name}')
        test = pd.read_csv(artifact / 'test_predictions.csv')
        return {'manifest': m, 'test': test[['date', 'actual', 'prediction']].to_dict('records'),
                'dates': test.date.tolist(), 'output': str(self.output / scenario)}

    def execute(self, scenario, action, date=None):
        artifact = self.artifact(scenario)
        output = self.output / scenario
        output.mkdir(parents=True, exist_ok=True)
        m = self.state(scenario)['manifest']
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            if action == 'validate':
                run('validate', self.data, artifact, output)
                result = {'quality': gap_summary(daily(self.data, allow_missing=True)), 'splits': m['splits']}
            elif action == 'forecast':
                if date not in self.state(scenario)['dates']:
                    raise ValueError('Select an eligible held-out date')
                result = predict(self.data, artifact, [date], output / 'single_prediction.csv').iloc[0].to_dict()
                print('Loaded saved artifact:', m['selected'], m['version'])
                print('Prediction saved:', output / 'single_prediction.csv')
            elif action == 'leakage':
                run('leakage', self.data, artifact, output)
                result = load_json(output / 'leakage.json')
            elif action == 'batch':
                run('predict', self.data, artifact, output)
                result = {'rows': pd.read_csv(output / 'predictions.csv').to_dict('records')}
            elif action == 'monitor':
                # Existing demo runs actual shifted-data inference, invalid-input rejection, and delayed labels.
                run('monitor', self.data, artifact, output)
                result = {k: load_json(output / f'monitor_{k}.json') for k in ('normal', 'drift', 'invalid', 'labels')}
            else:
                raise ValueError('Unknown action')
        return {'result': result, 'log': captured.getvalue(), 'output': str(output)}


def serve(demo, port):
    html = Path(__file__).with_name('live_demo.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type='application/json; charset=utf-8'):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def reply(self, obj, status=200):
            self.send(status, json.dumps(obj, allow_nan=False, default=str).encode())

        def do_GET(self):
            if self.path == '/':
                self.send(200, html, 'text/html; charset=utf-8')
            else:
                self.reply({'error': 'Not found'}, 404)

        def do_POST(self):
            if self.path != '/api':
                self.reply({'error': 'Not found'}, 404)
                return
            if self.headers.get('Origin') not in (None, f'http://127.0.0.1:{port}', f'http://localhost:{port}'):
                self.reply({'error': 'Local origin required'}, 403)
                return
            try:
                n = int(self.headers.get('Content-Length', 0))
                if not 0 < n <= 4096 or self.headers.get_content_type() != 'application/json':
                    raise ValueError('Expected small JSON request')
                req = json.loads(self.rfile.read(n))
                if req['action'] == 'state':
                    result = demo.state(req['scenario'])
                else:
                    result = demo.execute(req['scenario'], req['action'], req.get('date'))
                self.reply(result)
            except Exception as exc:
                traceback.print_exc()
                self.reply({'error': str(exc) or type(exc).__name__}, 400)

    server = HTTPServer(('127.0.0.1', port), Handler)
    print(f'Live demo: http://127.0.0.1:{port}', flush=True)
    print(f'New evidence directory: {demo.output}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.', flush=True)
    finally:
        server.server_close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/summary_stats.csv')
    p.add_argument('--historical', default='artifacts/historical')
    p.add_argument('--delayed', default='artifacts/delayed')
    p.add_argument('--output', default='outputs/live_demo')
    p.add_argument('--port', type=int, default=8765)
    a = p.parse_args()
    demo = Demo(a.data, a.historical, a.delayed, a.output)
    try:
        for scenario in demo.artifacts:
            demo.state(scenario)
    except (ValueError, OSError) as exc:
        sys.exit(f'Preflight failed: {exc}')
    serve(demo, a.port)


if __name__ == '__main__':
    main()
