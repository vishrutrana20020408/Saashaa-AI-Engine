import os, site
paths = site.getsitepackages() + [site.getusersitepackages()]
terms = ['text-bison', 'audio-bison', 'gemini-1.5', 'gemini-1.5-flash', 'gemini-1.5-pro']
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
                    for term in terms:
                        if term in data:
                            print(path, term)
                            break
