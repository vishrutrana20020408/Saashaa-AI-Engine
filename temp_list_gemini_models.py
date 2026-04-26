from app.clients.speech_client import SpeechClient
try:
    client = SpeechClient(provider='gemini')
    print('provider', client.provider)
    list_client = client.client
    models = list_client.list_models()
    print('model count', len(models.models))
    for m in models.models[:20]:
        print(m.name, m.supported_generation_methods if hasattr(m, 'supported_generation_methods') else '')
except Exception as e:
    import traceback
    traceback.print_exc()
