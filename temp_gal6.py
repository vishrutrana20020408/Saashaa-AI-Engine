import inspect
from google.ai import generativelanguage_v1beta as gal
print(inspect.signature(gal.GenerativeServiceClient.generate_content))
print(gal.GenerativeServiceClient.generate_content.__doc__)
