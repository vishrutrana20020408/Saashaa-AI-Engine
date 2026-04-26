from google.ai import generativelanguage_v1 as gal
print('has speech config in module', hasattr(gal, 'SpeechConfig'))
print('has types attr', hasattr(gal, 'types'))
print('type names', [name for name in dir(gal.types) if 'Speech' in name or 'Audio' in name or 'GenerationConfig' in name][:50])
