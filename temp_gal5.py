from google.ai import generativelanguage_v1beta as gal
req=gal.GenerateContentRequest(
    model='models/gemini-1.5',
    contents=[gal.Content(parts=[gal.Part(text='hello')])],
    generation_config=gal.GenerationConfig(
        response_modalities=[gal.GenerationConfig.Modality.AUDIO],
        temperature=0.3,
        speech_config=gal.SpeechConfig(
            voice_config=gal.VoiceConfig(
                prebuilt_voice_config=gal.PrebuiltVoiceConfig(
                    voice_name='alloy',
                )
            )
        )
    )
)
print('req gen conf type', type(req.generation_config))
print('gen conf attrs', [a for a in dir(req.generation_config) if not a.startswith('_')])
try:
    print('gen conf pb desc fields', [f.name for f in req.generation_config.pb.DESCRIPTOR.fields])
except Exception as e:
    print('error pb desc', e)
print('req to string:\n', req)
