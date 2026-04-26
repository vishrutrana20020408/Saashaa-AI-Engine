import requests

r = requests.post('http://127.0.0.1:8000/api/speech/synthesize', data={'text':'hello','voice':'female','language':'en-IN','output_format':'mp3'})
print('speech', r.status_code, r.headers.get('Content-Type'))
print(r.text[:1000])
r2 = requests.post('http://127.0.0.1:8080/api/interview/session/98/next-question')
print('backend', r2.status_code)
print(r2.text[:1500])
