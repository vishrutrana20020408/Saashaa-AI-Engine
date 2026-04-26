import inspect
import google.ai.generativelanguage as gal
print('module', gal)
print('attrs', [a for a in dir(gal) if 'audio' in a.lower() or 'speech' in a.lower() or 'text' in a.lower()][:200])
print('classes', [a for a in dir(gal) if a[0].isupper()][:200])
print('source available', inspect.ismodule(gal))
try:
    print('signature', inspect.signature(gal))
except Exception as e:
    print('sigerr', e)
