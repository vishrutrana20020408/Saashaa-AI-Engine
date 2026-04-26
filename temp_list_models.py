import os
from pathlib import Path
from urllib.parse import urlparse

env_path = Path('.') / '.env'
key = None
if env_path.exists():
    for line in env_path.read_text().splitlines():
        if line.strip().startswith('GEMINI_API_KEY='):
            key = line.split('=',1)[1].strip()
            break
print('key', bool(key))
import requests
for version in ['v1beta', 'v1']:
    url = f'https://generativelanguage.googleapis.com/{version}/models'
    params = {'key': key} if key else {}
    try:
        r = requests.get(url, params=params, timeout=30)
        print(version, r.status_code)
        print(r.text[:1000])
    except Exception as e:
        import traceback
        traceback.print_exc()
