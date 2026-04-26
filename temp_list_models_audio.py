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
for version in ['v1beta', 'v1']:
    url = f'https://generativelanguage.googleapis.com/{version}/models'
    r = requests.get(url, params={'key': key})
    print('==', version, r.status_code)
    models = r.json().get('models', [])
    for m in models:
        if 'audio' in (m.get('description') or '').lower() or any('audio' in str(x).lower() for x in m.get('supportedGenerationMethods', [])):
            print(m['name'], m.get('displayName'), m.get('supportedGenerationMethods'))
    print('--- total models', len(models))
