import pandas as pd
import random
import uuid
from openai import OpenAI
from datetime import datetime, timedelta

def generate_call_metadata(num_records):
    records = []
    base_time = datetime.now()
    
    for _ in range(num_records):
        call_id = str(uuid.uuid4())
        start_time = base_time - timedelta(days=random.randint(0, 30), minutes=random.randint(0, 1440))
        duration = random.randint(180, 300)
        end_time = start_time + timedelta(seconds=duration)
        num_holds = random.randint(0, 3)
        agent_talk = random.randint(int(0.4 * duration), int(0.7 * duration))
        customer_talk = duration - agent_talk - random.randint(10, 60) * num_holds

        records.append({
            'call_id': call_id,
            'start_time': start_time.strftime('%Y-%m-%d %H:%M:%S'),
            'end_time': end_time.strftime('%Y-%m-%d %H:%M:%S'),
            'duration_sec': duration,
            'num_holds': num_holds,
            'agent_talk_time_sec': agent_talk,
            'customer_talk_time_sec': customer_talk
        })
    
    return pd.DataFrame(records)

df_metadata = generate_call_metadata(100)

client = OpenAI(api_key="")

def generate_transcript(reason):
    prompt = (
        "Generate a realistic customer‐service call transcript for a U.S. "
        f"health-insurance member asking about {reason}. Include a greeting, "
        "agent verification, one hold (mark it), a clear resolution, and a friendly close. "
        "20–30 lines of back-and-forth dialogue."
    )
    
    response = client.chat.completions.create(
        model = "gpt-4o-mini",
        messages = [{"role": "user", "content": prompt}],
        temperature = 0.8,
        max_tokens = 400
    )
    return response.choices[0].message.content

transcripts = []
for i in range(len(df_metadata)):
    reason = random.choice(['claim status', 'billing issue', 'benefits question', 'provider lookup'])
    transcript = generate_transcript(reason)
    transcripts.append(transcript)

df_metadata['transcript'] = transcripts

df_metadata.to_csv("synthetic_calls.csv", index=False)

