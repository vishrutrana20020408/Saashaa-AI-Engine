from google.ai import generativelanguage_v1beta as gal
voice_name='alloy'
req=gal.GenerateContentRequest(
    model='models/gemini-1.5',
    contents=[gal.Content(parts=[gal.Part(text='hello')])],
    generation_config=gal.GenerationConfig(
        response_modalities=[gal.GenerationConfig.Modality.AUDIO],
        temperature=0.3,
        speech_config=gal.SpeechConfig(
            voice_config=gal.VoiceConfig(
                prebuilt_voice_config=gal.PrebuiltVoiceConfig(
                    voice_name=voice_name,
                )
            )
        )
    )
)
print(req)
print(req.to_dict())
print('has speech_config in req', hasattr(req, 'speech_config'))
print('has generation_config in req', hasattr(req, 'generation_config'))
print(req.generation_config)
print(req.generation_config.to_dict())
