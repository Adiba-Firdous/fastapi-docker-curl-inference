"""Verify a running container using only Python's standard library."""
import json
import urllib.request
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://localhost:8000')
args = parser.parse_args()
base = args.url.rstrip('/')
with urllib.request.urlopen(base + '/health', timeout=10) as response:
    health = json.load(response)
    assert health['model_loaded'] and health['status'] == 'ok'
    print('Health:', health)
for values in [{'feature1': 2, 'feature2': 2}, {'feature1': -2, 'feature2': -2}]:
    request = urllib.request.Request(base + '/predict', data=json.dumps(values).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=10) as response:
        print('Input:', values, 'Prediction:', json.load(response))
