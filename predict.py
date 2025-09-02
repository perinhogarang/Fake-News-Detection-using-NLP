from serpapi import GoogleSearch

params = {
    "engine": "google",
    "q": "OpenAI ChatGPT",
    "api_key": "74adccea0f6beac5bcfbf6ba7d28848507933d8694039fe4c73ce85560dbbcad"
}

search = GoogleSearch(params)
results = search.get_dict()
print(results.keys())
