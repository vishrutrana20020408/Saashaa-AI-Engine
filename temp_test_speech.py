import requests
r = requests.post('http://127.0.0.1:8000/api/speech/synthesize', data={'text':'hello','voice':'female','language':'en-IN','output_format':'mp3'})
print('speech', r.status_code)
print(r.headers.get('Content-Type'))
print(r.text[:1000])
