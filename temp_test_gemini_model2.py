from app.clients.speech_client import SpeechClient

client = SpeechClient(provider='gemini')
client.model = 'models/text-bison-001'
print('testing model', client.model)
try:
    resp = client.synthesize_speech(text='hello', voice='female', language='en-IN', output_format='mp3')
    print('OK', type(resp), resp.keys())
except Exception as e:
    import traceback
    traceback.print_exc()
