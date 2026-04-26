import pkgutil
import google.ai.generativelanguage_v1beta as gal
import sys
import os
base=os.path.dirname(gal.__file__)
print(base)
for root, dirs, files in os.walk(base):
    for filename in files:
        if filename.endswith('.py'):
            path=os.path.join(root, filename)
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                text=f.read()
            if 'SpeechConfig' in text or 'response_modalities' in text or 'GenerateContentRequest' in text:
                print('MATCH', path)
