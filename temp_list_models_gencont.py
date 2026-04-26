import requests
from pathlib import Path

env = Path('.env')
key = None
if env.exists():
    for line in env.read_text().splitlines():
        if line.strip().startswith('GEMINI_API_KEY='):
            key = line.split('=', 1)[1].strip()
            break
if not key:
    raise SystemExit('no key')
url = 'https://generativelanguage.googleapis.com/v1beta/models'
r = requests.get(url, params={'key': key})
print('status', r.status_code)
for m in r.json().get('models', []):
    methods = m.get('supportedGenerationMethods', [])
    if 'generateContent' in methods:
        print(m['name'], m.get('displayName'), methods, m.get('description', '')[:150])
