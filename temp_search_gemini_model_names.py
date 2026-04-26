import os, site
paths = site.getsitepackages() + [site.getusersitepackages()]
seen = set()
for p in paths:
    if os.path.isdir(p):
        for root, dirs, files in os.walk(p):
            for fname in files:
                if fname.endswith('.py'):
                    path = os.path.join(root, fname)
                    try:
                        with open(path, 'r', encoding='utf-8') as f:
                            data = f.read()
                    except Exception:
                        continue
                    if 'models/gemini-1.5' in data or 'models/gemini-1.5-flash' in data or 'models/gemini-1.5-pro' in data:
                        if path not in seen:
                            seen.add(path)
                            print('===', path)
                            for line in data.splitlines():
                                if 'models/gemini-1.5' in line or 'models/gemini-1.5-flash' in line or 'models/gemini-1.5-pro' in line:
                                    print(line)
