from google.ai import generativelanguage_v1 as gal
print([name for name in dir(gal.types.GenerationConfig) if 'speech' in name.lower() or 'Voice' in name or 'audio' in name.lower()])
print('has speech_config attr', hasattr(gal.types.GenerationConfig, 'speech_config'))
