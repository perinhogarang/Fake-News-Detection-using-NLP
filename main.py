import os
import requests
from dotenv import load_dotenv
from serpapi import GoogleSearch
from sentence_transformers import SentenceTransformer, util

load_dotenv()  # Load environment variables

# Load the Sentence-BERT model once
model = SentenceTransformer('all-MiniLM-L6-v2')

def get_news_articles(query, serpapi_api_key):
    params = {
        "engine": "google",
        "q": query,
        "tbm": "nws",  # Google News
        "num": 15,
        "api_key": serpapi_api_key
    }

    search = GoogleSearch(params)
    results = search.get_dict()
    articles = results.get("news_results", [])

    return [
        f"{article['title']} {article.get('snippet', '')}"
        for article in articles
    ] if articles else []


def get_similarity(user_news, news_articles):
    input_embed = model.encode(user_news, convert_to_tensor=True)
    scores = []

    for article in news_articles:
        article_embed = model.encode(article, convert_to_tensor=True)
        similarity = util.pytorch_cos_sim(input_embed, article_embed)
        scores.append(similarity.item())

    return max(scores) if scores else 0.0


def check_with_google_fact_check(user_news, google_api_key):
    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    params = {
        "query": user_news,
        "languageCode": "en-US",
        "key": google_api_key
    }

    response = requests.get(url, params=params)
    data = response.json()

    if "claims" in data:
        for claim in data["claims"]:
            claim_text = claim.get("text", "")
            if user_news.lower() in claim_text.lower():
                if "claimReview" in claim and claim["claimReview"]:
                    review = claim["claimReview"][0]
                    rating = review.get("textualRating", "").lower()
                    url = review.get("url", "No URL provided")

                    print(f"🧾 Matched Claim: {claim_text}")
                    print(f"⭐ Rating: {rating.title()}")
                    print(f"🔗 Source: {url}")

                    if "false" in rating or "fake" in rating:
                        return "FAKE"
                    elif "true" in rating or "accurate" in rating:
                        return "REAL"
    return "UNVERIFIED"



def detect_news_truth(user_news, serpapi_key, google_factcheck_key, threshold=0.8):
    print(f"🔍 Checking: {user_news}")

    # Step 1: Google Fact Check
    fact_check_verdict = check_with_google_fact_check(user_news, google_factcheck_key)
    if fact_check_verdict != "UNVERIFIED":
        print(f"✅ Google Fact Check Verdict: {fact_check_verdict}")
        return fact_check_verdict

    # Step 2: Use similarity model if not verified
    retrieved_articles = get_news_articles(user_news, serpapi_key)

    if not retrieved_articles:
        print("⚠️ No trusted articles found.")
        return "UNVERIFIED"

    similarity = get_similarity(user_news, retrieved_articles)
    print(f"📊 Similarity Score: {similarity:.2f}")

    return "REAL" if similarity >= threshold else "FAKE"


if __name__ == "__main__":
    serpapi_key = os.getenv("SERPAPI_KEY")
    google_factcheck_key = os.getenv("GOOGLE_FACTCHECK_KEY")

    input_news = input("Enter the news article you want to detect: ")
    result = detect_news_truth(input_news, serpapi_key, google_factcheck_key)
    print(f"📰 Verdict: {result}")
