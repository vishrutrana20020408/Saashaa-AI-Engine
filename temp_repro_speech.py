from app.clients.speech_client import SpeechClient
import traceback

try:
    client = SpeechClient(provider='gemini')
    print('provider', client.provider)
    print('model', client.model)
    print('base_url', client.base_url)
    resp = client.synthesize_speech(text='hello', voice='female', language='en-IN', output_format='mp3')
    print('success', resp.get('success'))
    print('len', len(resp.get('audio_bytes', b'')))
except Exception:
    traceback.print_exc()
