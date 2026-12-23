import requests
import json
import os

API_SECRET_KEY = os.environ.get("JUDGE_API_KEY", "")
BASE_URL = os.environ.get("JUDGE_API_BASE_URL", "https://api.openai.com/v1/chat/completions")
MODEL_NAME = os.environ.get("JUDGE_MODEL", "gpt-4o-mini")


def chat(user_prompt):
    if not API_SECRET_KEY:
        raise RuntimeError("JUDGE_API_KEY is not set")
    messages = [
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "max_tokens": 2048,
        #"top_k": 0,
        #"repetition_penalty": 1.05,
        #"num_beams": 1,
        "user": "andy",
        "content_filter": False
    }

    headers = {
        "Authorization": f"Bearer {API_SECRET_KEY}",
        "Content-Type": "application/json"
    }

    response = requests.post(
        BASE_URL,
        headers=headers,
        json=payload,
        timeout=120
    )

    if response.status_code == 200:
        result = response.json()
        return result["choices"][0]["message"]["content"]
    else:
        raise Exception(
            f"API 调用失败，状态码: {response.status_code}, 信息: {response.text}"
        )


if __name__ == "__main__":
    question = "who are you"
    print(chat(question))
