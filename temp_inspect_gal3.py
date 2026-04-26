import inspect
from google.ai import generativelanguage_v1beta as gal
print('type', type(gal.GenerateContentRequest))
print('repr', repr(gal.GenerateContentRequest))
try:
    print(inspect.getsource(gal.GenerateContentRequest))
except Exception as e:
    print('source error', e)
print('---')
print('generate_content', gal.GenerativeServiceClient.generate_content)
print('callable', callable(gal.GenerativeServiceClient.generate_content))
