from google.ai import generativelanguage_v1beta as gal

print('GenerateContentRequest descriptor')
print(gal.GenerateContentRequest.pb.DESCRIPTOR)
print('fields:', [f.name for f in gal.GenerateContentRequest.pb.DESCRIPTOR.fields])

print('\nSpeechConfig descriptor')
print(gal.SpeechConfig.pb.DESCRIPTOR)
print('fields:', [f.name for f in gal.SpeechConfig.pb.DESCRIPTOR.fields])

print('\nVoiceConfig descriptor')
print(gal.VoiceConfig.pb.DESCRIPTOR)
print('fields:', [f.name for f in gal.VoiceConfig.pb.DESCRIPTOR.fields])

print('\nPrebuiltVoiceConfig descriptor')
print(gal.PrebuiltVoiceConfig.pb.DESCRIPTOR)
print('fields:', [f.name for f in gal.PrebuiltVoiceConfig.pb.DESCRIPTOR.fields])

print('\nContent descriptor')
print(gal.Content.pb.DESCRIPTOR)
print('fields:', [f.name for f in gal.Content.pb.DESCRIPTOR.fields])

print('\nPart descriptor')
print(gal.Part.pb.DESCRIPTOR)
print('fields:', [f.name for f in gal.Part.pb.DESCRIPTOR.fields])
