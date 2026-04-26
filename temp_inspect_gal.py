import inspect
from google.ai import generativelanguage_v1beta as gal

print('GenerateContentRequest attrs:')
print([a for a in dir(gal.GenerateContentRequest) if not a.startswith('_')][:200])
print('\nGenerateContentRequest signature:')
print(inspect.signature(gal.GenerateContentRequest))
print('\nSpeechConfig attrs:')
print([a for a in dir(gal.SpeechConfig) if not a.startswith('_')][:200])
print('\nVoiceConfig attrs:')
print([a for a in dir(gal.VoiceConfig) if not a.startswith('_')][:200])
print('\nPrebuiltVoiceConfig attrs:')
print([a for a in dir(gal.PrebuiltVoiceConfig) if not a.startswith('_')][:200])
print('\nContent attrs:')
print([a for a in dir(gal.Content) if not a.startswith('_')][:200])
print('\nPart attrs:')
print([a for a in dir(gal.Part) if not a.startswith('_')][:200])
