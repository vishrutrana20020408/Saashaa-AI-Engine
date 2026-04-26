from google.ai import generativelanguage_v1 as gal
print('imported v1', gal)
print('types:', hasattr(gal, 'GenerateContentRequest'), hasattr(gal, 'SpeechConfig'))
print('client methods:', [name for name in dir(gal.GenerativeServiceClient) if not name.startswith('_')])
