import traceback
from google.ai import generativelanguage_v1beta as gal
from google.api_core.client_options import ClientOptions

api_key = None
with open('.env', 'r', encoding='utf-8') as f:
    for line in f:
        if line.startswith('GEMINI_API_KEY='):
            api_key = line.split('=', 1)[1].strip()
            break
if not api_key:
    raise SystemExit('no key')

client_options = {'api_key': api_key}
client = gal.GenerativeServiceClient(client_options=client_options)

request = gal.GenerateContentRequest(
    model='models/gemini-2.5-flash-preview-tts',
    contents=[gal.Content(parts=[gal.Part(text='Hello world')])],
    generation_config=gal.GenerationConfig(
        response_modalities=[gal.GenerationConfig.Modality.AUDIO],
        temperature=0.3,
        speech_config=gal.SpeechConfig(
            voice_config=gal.VoiceConfig(
                prebuilt_voice_config=gal.PrebuiltVoiceConfig(voice_name='alloy')
            )
        ),
    ),
)
try:
    resp = client.generate_content(request=request)
    print('returned candidates', len(resp.candidates))
    if resp.candidates:
        c = resp.candidates[0]
        print('content parts', len(c.content.parts))
        for p in c.content.parts:
            print('part attrs', [a for a in dir(p) if not a.startswith('_')])
            print('has inline_data', hasattr(p, 'inline_data'))
            if hasattr(p, 'inline_data'):
                print('inline_data type', type(p.inline_data))
except Exception:
    traceback.print_exc()
