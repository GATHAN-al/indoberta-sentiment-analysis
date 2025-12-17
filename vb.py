import googleapiclient.discovery
import time
import csv
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# === Konfigurasi ===
API_KEY = ""
VIDEO_ID = "Y3QAdcBMHKA"  # Ganti dengan ID video YouTube live
MAX_COMMENTS = 100  # Jumlah maksimal komentar yang mau diambil

# === Load Model Sentimen Bahasa Indonesia ===
model_name = "w11wo/indonesian-roberta-base-sentiment-classifier"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
sentiment_analysis = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

# === Setup YouTube API ===
youtube = googleapiclient.discovery.build("youtube", "v3", developerKey=API_KEY)

def get_live_chat_id(video_id):
    request = youtube.videos().list(
        part="liveStreamingDetails",
        id=video_id
    )
    response = request.execute()

    if "items" in response and len(response["items"]) > 0:
        return response["items"][0]["liveStreamingDetails"].get("activeLiveChatId")
    return None

def get_live_chat_replay(live_chat_id, max_count=MAX_COMMENTS):
    comments = []
    next_page_token = None
    count = 0

    while count < max_count:
        request = youtube.liveChatMessages().list(
            liveChatId=live_chat_id,
            part="snippet,authorDetails",
            maxResults=200,
            pageToken=next_page_token
        )
        try:
            response = request.execute()
            for item in response["items"]:
                message = item["snippet"]["displayMessage"]
                author = item["authorDetails"]["displayName"]

                # Klasifikasi sentimen
                result = sentiment_analysis(message)[0]
                label = result["label"].capitalize()  # Positif, Netral, Negatif
                score = float(result["score"])

                comments.append({
                    "author": author,
                    "message": message,
                    "label": label,
                    "confidence": f"{score:.2f}"
                })

                count += 1
                if count >= max_count:
                    break

            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break
            time.sleep(1)
        except Exception as e:
            print(f"Error: {e}")
            break

    return comments

# === Eksekusi ===
if __name__ == "__main__":
    live_chat_id = get_live_chat_id(VIDEO_ID)
    if live_chat_id:
        print("🔍 Mengambil komentar...")
        comments = get_live_chat_replay(live_chat_id)

        # Simpan ke CSV
        with open("livechat_dataset_deankt17.csv", mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["author", "message", "label", "confidence"])
            writer.writeheader()
            for comment in comments:
                writer.writerow(comment)

        print(f"✅ Disimpan ke livechat_dataset_deankt17.csv sebanyak {len(comments)} komentar.")
    else:
        print("⚠️ Live chat tidak ditemukan. Pastikan video adalah live atau replay dari livestream.")
