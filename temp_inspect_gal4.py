import inspect
from google.ai import generativelanguage_v1beta as gal
print('GenerationConfig signature and docs')
print(inspect.signature(gal.GenerationConfig))
print(gal.GenerationConfig.__doc__)
print('fields:', [f.name for f in gal.GenerationConfig.pb.DESCRIPTOR.fields])
print('\nContent signature and docs')
print(inspect.signature(gal.Content))
print(gal.Content.__doc__)
print('Content fields:', [f.name for f in gal.Content.pb.DESCRIPTOR.fields])
print('\nPart fields:', [f.name for f in gal.Part.pb.DESCRIPTOR.fields])
