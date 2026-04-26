import requests

resp = requests.post(
    'http://127.0.0.1:8000/api/speech/synthesize',
    data={
        'text': 'hello',
        'voice': 'female',
        'language': 'en-IN',
        'output_format': 'mp3',
    },
)
print(resp.status_code)
print(resp.headers.get('Content-Type'))
print(len(resp.content))
if resp.status_code != 200:
    print(resp.text)
