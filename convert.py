import pandas as pd

# Load CSV
df = pd.read_csv('Conversation.csv')
index_c = [col for col in df.columns if 'Unnamed' in col]
if index_c:
    df = df.drop(columns=index_c)
# Convert to JSON and save to file
df.to_json('output_file.json', orient='records',lines=True)