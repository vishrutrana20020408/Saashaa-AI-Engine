from app.clients.speech_client import SpeechClient
import traceback
try:
    client = SpeechClient(provider='gemini')
    print('provider', client.provider)
    print('model', client.model)
    resp = client.synthesize_speech(text='hello', voice='female', language='en-IN', output_format='mp3')
    print('OK', resp)
except Exception:
    traceback.print_exc()
