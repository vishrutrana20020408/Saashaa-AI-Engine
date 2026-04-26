from google.ai import generativelanguage_v1 as gal
print('imported v1')
print(gal.GenerativeServiceClient)
print([name for name in dir(gal.GenerativeServiceClient) if 'generate' in name.lower()])
print('request type', gal.GenerateContentRequest)
