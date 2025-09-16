import os
import csv
import re
from flask import Flask, request, render_template_string
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)

# Flask app
app = Flask(__name__)

# HTML template with improved styling and sample transcript button
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Customer Call Transcript Analyzer</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; max-width: 900px; }
        textarea { width: 100%; padding: 10px; margin-bottom: 10px; border-radius: 4px; border: 1px solid #ccc; }
        button { padding: 10px 15px; margin: 5px; cursor: pointer; border: none; border-radius: 4px; }
        .analyze-btn { background-color: #4CAF50; color: white; }
        .sample-btn { background-color: #2196F3; color: white; }
        .result { margin-top: 20px; padding: 15px; border: 1px solid #ccc; border-radius: 5px; background-color: #f9f9f9; }
        .positive { color: green; font-weight: bold; }
        .neutral { color: orange; font-weight: bold; }
        .negative { color: red; font-weight: bold; }
        .transcript-display { white-space: pre-line; background-color: #f5f5f5; padding: 10px; border-radius: 4px; margin: 10px 0; }
    </style>
</head>
<body>
    <h2>Customer Call Transcript Analyzer</h2>
    <form method="POST">
        <textarea name="transcript" rows="8" placeholder="Paste transcript here...">{{ transcript or '' }}</textarea><br>
        <button type="button" class="sample-btn" onclick="loadSample()">Load Sample Transcript</button>
        <button type="submit" class="analyze-btn">Analyze</button>
    </form>

    {% if transcript %}
        <div class="result">
            <h3>Analysis Results</h3>
            <p><b>Original Transcript:</b></p>
            <div class="transcript-display">{{ transcript }}</div>
            <p><b>Summary:</b> {{ summary }}</p>
            <p><b>Sentiment:</b> 
               <span class="{{ sentiment|lower }}">{{ sentiment }}</span>
            </p>
        </div>
    {% endif %}

    <script>
        function loadSample() {
            const sample = `Customer: Hi, I just wanted to say thank you! The installation was super smooth and your team was very helpful.  
Agent: That's wonderful to hear. We're glad you're satisfied with our service.  
Customer: Yes, everything is working perfectly now.`;
            document.querySelector('textarea').value = sample;
        }
    </script>
</body>
</html>
"""

def analyze_with_groq(transcript):
    # --- Summarization Prompt ---
    summary_prompt = f"""
Summarize the following customer service transcript in 2–3 sentences. 
Your summary should clearly state:
1. The customer's main issue, concern, or feedback.
2. The agent's response or attempt to resolve it.

Transcript:
{transcript}
"""
    summary_resp = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": summary_prompt}]
    )
    summary = summary_resp.choices[0].message.content.strip()

    # --- Sentiment Prompt with More Explicit Instructions ---
    sentiment_prompt = f"""
You are analyzing a customer support transcript. Your task is to determine the customer's sentiment.

Classify the customer's sentiment as exactly one of: Positive, Neutral, Negative.

Guidelines:
- Positive → Customer expresses happiness, gratitude, satisfaction, or praise.
- Neutral → Customer asks a question, provides information, or interacts politely without strong emotion.
- Negative → Customer expresses frustration, anger, disappointment, complaints, or urgency.

Examples:
Transcript: "Thank you so much! The delivery was faster than expected." 
Sentiment: Positive

Transcript: "Can you tell me when my order will ship?" 
Sentiment: Neutral

Transcript: "This is frustrating, I've been waiting for two weeks and nothing has arrived!" 
Sentiment: Negative

Now analyze the following transcript and respond with exactly one word: Positive, Neutral, or Negative.

Transcript:
{transcript}
"""
    sentiment_resp = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": sentiment_prompt}],
        temperature=0.1  # Lower temperature for more consistent results
    )
    sentiment = sentiment_resp.choices[0].message.content.strip().capitalize()

    # Ensure sentiment is one of the expected values
    if sentiment not in ["Positive", "Neutral", "Negative"]:
        sentiment = "Neutral"
    
    # Apply keyword-based adjustment if needed
    sentiment = adjust_sentiment_with_keywords(transcript, sentiment)

    return summary, sentiment

def adjust_sentiment_with_keywords(transcript, model_sentiment):
    """Adjust sentiment based on explicit positive/negative keywords in the transcript"""
    # Define strong positive and negative keywords
    strong_positive = ["thank you", "thanks", "great", "wonderful", "excellent", "perfect", "amazing", 
                      "appreciate", "love", "fantastic", "super smooth", "helpful", "satisfied", "good", 
                      "happy", "pleased", "delighted", "impressed", "outstanding", "brilliant"]
    
    strong_negative = ["frustrated", "angry", "disappointed", "upset", "terrible", "horrible", "awful", 
                      "hate", "failed", "error", "problem", "issue", "complaint", "urgent", "not working", 
                      "waste", "ridiculous", "bad", "worst", "unhappy", "annoyed", "furious"]
    
    # Convert transcript to lowercase for case-insensitive matching
    transcript_lower = transcript.lower()
    
    # Count positive and negative keywords
    positive_count = sum(1 for keyword in strong_positive if keyword in transcript_lower)
    negative_count = sum(1 for keyword in strong_negative if keyword in transcript_lower)
    
    # Adjust sentiment based on keyword counts
    if positive_count > 0 and negative_count == 0:
        return "Positive"
    elif negative_count > 0 and positive_count == 0:
        return "Negative"
    elif positive_count > negative_count:
        return "Positive"
    elif negative_count > positive_count:
        return "Negative"
    else:
        return model_sentiment

def save_to_csv(transcript, summary, sentiment):
    filename = "call_analysis.csv"
    file_exists = os.path.isfile(filename)

    with open(filename, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["Transcript", "Summary", "Sentiment"])
        writer.writerow([transcript, summary, sentiment])

@app.route("/", methods=["GET", "POST"])
def index():
    transcript, summary, sentiment = None, None, None
    if request.method == "POST":
        transcript = request.form["transcript"]
        if transcript.strip():
            summary, sentiment = analyze_with_groq(transcript)
            save_to_csv(transcript, summary, sentiment)
    return render_template_string(HTML_TEMPLATE,
                                  transcript=transcript,
                                  summary=summary,
                                  sentiment=sentiment)

if __name__ == "__main__":
    app.run(debug=True)