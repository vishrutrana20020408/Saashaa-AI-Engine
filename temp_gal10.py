from google.ai import generativelanguage_v1beta as gal
from google.protobuf.json_format import MessageToDict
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
print(MessageToDict(req._pb))
