from app.clients.speech_client import SpeechClient
from google.ai import generativelanguage_v1beta as gal

print('client class', gal.GenerativeServiceClient)
print('methods:', [name for name in dir(gal.GenerativeServiceClient) if not name.startswith('_')])
