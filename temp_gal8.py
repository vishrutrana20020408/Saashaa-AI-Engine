from google.ai import generativelanguage_v1beta as gal
req=gal.GenerateContentRequest(model='models/gemini-1.5', contents=[gal.Content(parts=[gal.Part(text='hello')])])
print([a for a in dir(req) if 'pb' in a.lower() or 'json' in a.lower() or 'dict' in a.lower() or 'serialize' in a.lower()])
print('\nall methods count', len([a for a in dir(req) if callable(getattr(req,a)) and not a.startswith('_')]))
