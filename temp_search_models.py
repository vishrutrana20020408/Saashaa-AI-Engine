import os, site
paths = site.getsitepackages() + [site.getusersitepackages()]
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
                    if 'gemini-1.5-flash' in data or 'gemini-1.5' in data or 'models/' in data:
                        if 'gemini-1.5' in data:
                            print(path)
                            idx = data.find('gemini-1.5')
                            print(data[max(0, idx-100):idx+200])
                            raise SystemExit
