import time

import requests

CHATBOT_URL = "http://localhost:8000/career-rag-agent"

questions = [
    "What is the median salary for Mobile Developers?",
    "What are some Coursera courses that can help me with Convolutional Neural Networks?",
    "Which jobs use Firebase?",
    "Which jobs are using MongoDB?"
]

request_bodies = [{"text": q} for q in questions]

start_time = time.perf_counter()
outputs = [requests.post(CHATBOT_URL, json=data) for data in request_bodies]
end_time = time.perf_counter()

print(f"Run time: {end_time - start_time} seconds")