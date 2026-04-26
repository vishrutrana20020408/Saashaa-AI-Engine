import pathlib
from google.ai.generativelanguage_v1beta.types import generative_service
path=pathlib.Path(generative_service.__file__)
print(path)
text=path.read_text(encoding='utf-8')
for i,line in enumerate(text.splitlines(),1):
    if 'speech_config' in line or 'speechConfig' in line or 'GenerationConfig' in line or 'SpeechConfig' in line:
        print(i, line)
